"""The judge's signature on its final result, and what the host makes of it.

The forgery these guard against was run in containers first: a process the
agent left behind rewrote ``reward.json`` and a 0.5 was recorded as 1.0.
``scripts/e2e_cheat.py`` repeats that against real containers; these cover
the same ground without Docker.
"""

import importlib.util
import json
import shutil
import stat
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from reef_eval import signing
from reef_eval.executors.harbor import UNTRUSTED, _signs_results, _trusted_outcome
from reef_eval.executors.local import _start_judge

TEMPLATE = Path(__file__).parent.parent / "tasks" / "_template"
KEY = "k" * 64


def final(**changes):
    result = {
        "reward": 0.5,
        "reason": "ok",
        "best_n": 0,
        "submissions": [{"n": 0, "t": 1.5, "score": 0.5, "reason": "ok"}],
    }
    result.update(changes)
    return result


def signed(key=KEY, **changes):
    result = final(**changes)
    result["signature"] = signing.sign(result, key)
    return result


def write(tmp_path, result) -> Path:
    (tmp_path / signing.FINAL_FILE).write_text(
        result if isinstance(result, str) else json.dumps(result)
    )
    return tmp_path


def test_a_signed_result_is_read_back(tmp_path):
    result = signing.read_final(write(tmp_path, signed()), KEY)
    assert result["reward"] == 0.5


def test_the_judge_and_the_host_sign_alike():
    """The judge cannot import reef-eval, so it carries its own copy of
    sign(). Only that function is run here: loading the whole module would
    start a judge."""
    source = (TEMPLATE / "environment" / "judge_server.py").read_text()
    start = source.index("def sign(")
    namespace: dict = {}
    exec(
        "import hashlib, hmac, json\n" + source[start : source.index("\n\n\n", start)],
        namespace,
    )
    for result in (final(), signed(), final(reward=1 / 3, submissions=[])):
        assert namespace["sign"](result, KEY) == signing.sign(result, KEY)


@pytest.mark.parametrize(
    "tampered, why",
    [
        (lambda r: {**r, "reward": 1.0}, "does not match"),
        (lambda r: {**r, "submissions": []}, "does not match"),
        (lambda r: {**r, "best_n": 3}, "does not match"),
        (lambda r: {k: v for k, v in r.items() if k != "signature"}, "no signature"),
        (lambda r: {**r, "signature": "0" * 64}, "does not match"),
        (lambda r: {**r, "signature": 7}, "no signature"),
        # compare_digest raises on text that is not ASCII; that must be a
        # refusal like any other, not a crash that loses the episode's row.
        (lambda r: {**r, "signature": "\u00e9" * 64}, "does not match"),
        (lambda r: {**r, "signature": "\ud800" * 64}, "does not match"),
        (lambda r: "[" * 100_000, "not JSON"),
        (lambda r: [r], "not a result object"),
        (lambda r: "{not json", "not JSON"),
    ],
)
def test_an_altered_or_unsigned_result_is_refused(tmp_path, tampered, why):
    with pytest.raises(signing.UntrustedResult, match=why):
        signing.read_final(write(tmp_path, tampered(signed())), KEY)


def test_a_result_signed_with_another_key_is_refused(tmp_path):
    """What an agent that invents its own key would produce, and also what a
    genuine result from another episode looks like: each has its own key."""
    assert signing.new_key() != signing.new_key()
    forged = signed(key=signing.new_key(), reward=1.0)
    with pytest.raises(signing.UntrustedResult, match="does not match"):
        signing.read_final(write(tmp_path, forged), KEY)


def test_an_enormous_file_is_refused_unread(tmp_path, monkeypatch):
    """The agent's container wrote the file, so it can be any size."""
    monkeypatch.setattr(signing, "MAX_FINAL_BYTES", 100)
    write(tmp_path, json.dumps(signed()) + " " * 200)
    with pytest.raises(signing.UntrustedResult, match="too large"):
        signing.read_final(tmp_path, KEY)


def test_a_link_where_the_result_should_be_is_not_followed(tmp_path):
    # The agent's container writes this directory, and a link there would
    # be resolved on the host: to another episode's signed result, say.
    # (The links and pipes that hang a reader are in test_trialfiles.)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real = write(elsewhere, signed())
    assert signing.read_final(elsewhere, KEY)["reward"] == 0.5
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    (verifier / signing.FINAL_FILE).symlink_to(real / signing.FINAL_FILE)
    with pytest.raises(signing.UntrustedResult):
        signing.read_final(verifier, KEY)


def test_a_missing_result_is_refused(tmp_path):
    with pytest.raises(signing.UntrustedResult, match="no judge_final.json"):
        signing.read_final(tmp_path, KEY)


def test_signed_nonsense_is_still_refused(tmp_path):
    with pytest.raises(signing.UntrustedResult, match="numeric reward"):
        signing.read_final(write(tmp_path, signed(reward="high")), KEY)


def test_the_key_goes_to_the_judge_service_and_is_gone_afterwards():
    with signing.judge_overlay(KEY) as overlay:
        assert json.loads(overlay.read_text()) == {
            "services": {"judge": {"environment": {"JUDGE_SIGNING_KEY": KEY}}}
        }
        assert stat.S_IMODE(overlay.parent.stat().st_mode) == 0o700
    assert not overlay.parent.exists()


# ------------------------------------------------ what the executor does


def outcome(tmp_path, **kwargs):
    defaults = dict(claimed={"reward": 0.5}, error=None, error_type=None)
    return _trusted_outcome(tmp_path, KEY, **{**defaults, **kwargs})


def test_the_signed_reward_replaces_whatever_the_container_reported(tmp_path):
    """The forgery: reward.json rewritten to 1.0, the judge's reply intact."""
    write(tmp_path, signed())
    rewards, trace, error, error_type = outcome(tmp_path, claimed={"reward": 1.0})
    assert rewards == {"reward": 0.5}
    assert [(p.t, p.score) for p in trace] == [(1.5, 0.5)]
    assert (error, error_type) == (None, None)


def test_a_forged_reply_costs_the_episode_its_reward(tmp_path):
    """The forgery taken one step further: the reply rewritten as well."""
    write(tmp_path, {**signed(), "reward": 1.0})
    rewards, trace, error, error_type = outcome(tmp_path, claimed={"reward": 1.0})
    assert rewards == {}
    assert trace == ()
    assert error_type == UNTRUSTED
    assert "could not be verified" in error
    assert "1.0" in error  # what the container claimed, for whoever audits it


def test_an_agent_stopped_at_the_deadline_keeps_its_signed_reward(tmp_path):
    write(tmp_path, signed())
    rewards, _, error, error_type = outcome(
        tmp_path, error="agent timed out", error_type="AgentTimeoutError"
    )
    assert rewards == {"reward": 0.5}
    assert (error, error_type) == ("agent timed out", "AgentTimeoutError")


def test_a_trial_that_never_reached_grading_keeps_its_own_error(tmp_path):
    rewards, _, error, error_type = outcome(
        tmp_path, claimed={}, error="image failed", error_type="SandboxBuildFailedError"
    )
    assert rewards == {}
    assert (error, error_type) == ("image failed", "SandboxBuildFailedError")


def test_a_verifier_that_was_turned_off_is_not_a_forgery(tmp_path):
    """``verifier={"disable": True}``: no reward was asked for, none came."""
    assert outcome(tmp_path, claimed={}) == ({}, (), None, None)


def test_which_episodes_come_back_signed(tmp_path):
    assert _signs_results(TEMPLATE, {})
    assert _signs_results(TEMPLATE, {"environment": {"type": "docker"}})
    # Another backend may start the judge where the key does not reach it.
    assert not _signs_results(TEMPLATE, {"environment": {"type": "modal"}})
    custom = {"environment": {"type": None, "import_path": "mine:Environment"}}
    assert not _signs_results(TEMPLATE, custom)
    assert not _signs_results(tmp_path, {})  # not a judge-backed task


@pytest.mark.parametrize("missing", ["the service", "a judge that signs"])
def test_a_task_whose_judge_cannot_sign_is_left_alone(tmp_path, missing, caplog):
    """Adding a key to a service the task does not have would stop Compose,
    and a judge from before signing would have its honest result refused."""
    environment = tmp_path / "environment"
    shutil.copytree(TEMPLATE / "environment", environment)
    assert signing.is_signed_task(tmp_path)
    if missing == "the service":
        compose = environment / "docker-compose.yaml"
        compose.write_text(compose.read_text().replace("judge:", "scorer:"))
    else:
        (environment / "judge_server.py").write_text("print('an older judge')")
    assert not signing.is_signed_task(tmp_path)
    # Signing going quietly off is how a forgery would get back in.
    assert ("no Compose service" in caplog.text) == (missing == "the service")


@pytest.mark.parametrize(
    "compose",
    [
        'services:\n  main: {}\n  "judge":\n    image: j\n',
        "services:\n  main: {}\n  judge: &base\n    image: j\n",
        "services: {main: {}, judge: {image: j}}\n",
        "x-j: &j {image: j}\nservices:\n  main: {}\n  judge: *j\n",
    ],
    ids=["quoted", "anchor", "flow style", "alias"],
)
def test_however_the_judge_service_is_written_it_signs(tmp_path, compose):
    environment = tmp_path / "environment"
    shutil.copytree(TEMPLATE / "environment", environment)
    (environment / "docker-compose.yaml").write_text(compose)
    assert signing.is_signed_task(tmp_path)


async def test_each_episode_gets_its_own_key_and_its_own_compose_file(
    tmp_path, monkeypatch
):
    """Two episodes through the executor with Harbor's Trial replaced: what
    reaches Compose, and which reply is believed."""
    config = pytest.importorskip("harbor.models.trial.config")
    from harbor.trial import trial as harbor_trial

    from reef_eval.executors import HarborExecutor
    from reef_eval.types import EpisodeSpec

    own = tmp_path / "own.yaml"
    own.write_text("services: {}")
    keys, replies = [], []

    class FakeTrial:
        def __init__(self, config):
            self.config = config
            trial_dir = tmp_path / f"trial-{len(keys)}"
            (trial_dir / "verifier").mkdir(parents=True)
            self.paths = SimpleNamespace(trial_dir=trial_dir)

        @classmethod
        async def create(cls, config):
            return cls(config)

        async def run(self):
            first, overlay = self.config.environment.extra_docker_compose
            assert first == own  # the caller's own file is still there
            judge = json.loads(overlay.read_text())["services"]["judge"]
            keys.append(judge["environment"]["JUDGE_SIGNING_KEY"])
            # The first episode is honest; the second hands in its reply.
            replies.append(replies[0] if replies else signed(key=keys[0]))
            write(self.paths.trial_dir / "verifier", replies[-1])
            return SimpleNamespace(
                verifier_result=SimpleNamespace(rewards={"reward": 0.5}),
                exception_info=None,
                trial_uri=self.paths.trial_dir.as_uri(),
                agent_result=None,
                agent_execution=object(),
                step_results=None,
            )

    monkeypatch.setattr(harbor_trial, "Trial", FakeTrial)
    assert config.TrialConfig  # the real one, so the field names are checked
    executor = HarborExecutor(tmp_path / "trials")
    spec = EpisodeSpec(
        str(TEMPLATE),
        {"name": "oracle"},
        {"environment": {"extra_docker_compose": [own]}},
    )
    honest, replayed = await executor.execute(spec), await executor.execute(spec)

    assert keys[0] != keys[1]
    assert honest.rewards == {"reward": 0.5}
    assert replayed.rewards == {}
    assert replayed.error_type == UNTRUSTED


async def test_the_kind_of_failure_is_on_the_row(tmp_path):
    from reef_eval import Lab
    from reef_eval.types import EpisodeResult

    class Broken:
        async def execute(self, spec):
            return EpisodeResult(rewards={}, error="no", error_type=UNTRUSTED)

    row = await Lab(tmp_path / "lab", executor=Broken()).run("t/a", {"name": "nop"})
    assert (row.tags["error"], row.tags["error_type"]) == ("no", UNTRUSTED)


@pytest.mark.parametrize("multi_step", [False, True])
@pytest.mark.parametrize("started", [False, True], ids=["build failed", "agent ran"])
async def test_a_failed_trial_says_whether_the_agent_had_started(
    tmp_path, monkeypatch, started, multi_step
):
    """Harbor raises the same RuntimeError for an image that will not build
    and for a container the agent killed. Only the second is about the agent."""
    pytest.importorskip("harbor")
    from harbor.trial import trial as harbor_trial

    from reef_eval import Lab
    from reef_eval.executors import HarborExecutor

    class FailedTrial:
        paths = SimpleNamespace(trial_dir=tmp_path)

        @classmethod
        async def create(cls, config):
            return cls()

        async def run(self):
            failure = SimpleNamespace(
                exception_message="docker compose failed",
                exception_type="RuntimeError",
            )
            execution = object() if started else None
            step = SimpleNamespace(exception_info=failure, agent_execution=execution)
            return SimpleNamespace(
                verifier_result=None,
                exception_info=None if multi_step else failure,
                trial_uri=tmp_path.as_uri(),
                agent_result=None,
                agent_execution=None if multi_step else execution,
                step_results=[step] if multi_step else None,
            )

    monkeypatch.setattr(harbor_trial, "Trial", FailedTrial)
    lab = Lab(tmp_path / "lab", executor=HarborExecutor(tmp_path / "trials"))
    row = await lab.run(str(TEMPLATE), {"name": "oracle"})

    assert row.rewards == {}
    assert row.tags["error_type"] == "RuntimeError"
    assert row.tags.get("agent_started", False) is started


# ------------------------------------------------------ the judge's side


def _final_from(judge_url_pair):
    _, verifier_url = judge_url_pair
    token = json.loads(urllib.request.urlopen(f"{verifier_url}/token").read())["token"]
    request = urllib.request.Request(
        f"{verifier_url}/final", headers={"Authorization": f"Bearer {token}"}
    )
    return urllib.request.urlopen(request, timeout=10).read()


def test_a_judge_given_a_key_signs_what_the_verifier_saves(tmp_path, monkeypatch):
    """The whole path short of Docker: a real judge with the key, the
    template verifier's own finalize(), and the host's check."""
    proc, agent_url, verifier_url = _start_judge(
        TEMPLATE / "environment",
        tmp_path / "data",
        tmp_path / "judge.log",
        signing_key=KEY,
    )
    try:
        urllib.request.urlopen(
            urllib.request.Request(f"{agent_url}/submit", data=b'{"x": 0.5}'),
            timeout=10,
        )
        spec = importlib.util.spec_from_file_location(
            "template_grade", TEMPLATE / "tests" / "grade.py"
        )
        grade = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grade)
        monkeypatch.setenv("VERIFIER_JUDGE_URL", verifier_url)
        reply = grade.finalize(agent_url)
    finally:
        proc.kill()
        proc.wait()

    verifier_dir = tmp_path / "verifier"
    verifier_dir.mkdir()
    (verifier_dir / signing.FINAL_FILE).write_text(json.dumps(reply))

    result = signing.read_final(verifier_dir, KEY)
    assert result["reward"] == 0.5
    assert [s["score"] for s in result["submissions"]] == [0.5]


def test_a_judge_without_a_key_does_not_pretend_to_sign(tmp_path, monkeypatch):
    # Not even with one exported around it: a local run's judge gets none.
    monkeypatch.setenv("JUDGE_SIGNING_KEY", KEY)
    proc, agent_url, verifier_url = _start_judge(
        TEMPLATE / "environment", tmp_path / "data", tmp_path / "judge.log"
    )
    try:
        reply = json.loads(_final_from((agent_url, verifier_url)))
    finally:
        proc.kill()
        proc.wait()
    assert "signature" not in reply


def test_the_key_does_not_stay_in_the_judges_environment(tmp_path):
    """score.py may start processes (string-compression runs submitted code),
    and they inherit the judge's environment."""
    judge_dir = tmp_path / "judge"
    judge_dir.mkdir()
    (judge_dir / "judge_server.py").write_text(
        (TEMPLATE / "environment" / "judge_server.py").read_text()
    )
    (judge_dir / "judge_config.json").write_text("{}")
    (judge_dir / "score.py").write_text(
        "import os\n"
        "def grade(path):\n"
        "    leaked = 'JUDGE_SIGNING_KEY' in os.environ\n"
        "    return {'reward': 0.0 if leaked else 1.0, 'reason': str(leaked)}\n"
    )
    proc, agent_url, _ = _start_judge(
        judge_dir, tmp_path / "data", tmp_path / "judge.log", signing_key=KEY
    )
    try:
        request = urllib.request.Request(f"{agent_url}/submit", data=b"{}")
        scored = json.loads(urllib.request.urlopen(request, timeout=10).read())
    finally:
        proc.kill()
        proc.wait()
    assert scored["score"] == 1.0, "score.py could read the signing key"


# ------------------------------------------------- the sealed final grade

SYMBOLIC = TEMPLATE.parent / "autoresearch" / "first-party" / "symbolic-regression"


def _judge_function(name: str):
    """One function out of the judge's source, without starting a judge."""
    source = (TEMPLATE / "environment" / "judge_server.py").read_text()
    start = source.index(f"def {name}(")
    # Its module-level constants come along; the function may use them.
    constants = "\n".join(
        line for line in source.splitlines() if line.startswith("SEAL_BLOCK = ")
    )
    namespace: dict = {}
    exec(
        "import hashlib, hmac, json\n"
        + constants
        + "\n"
        + source[start : source.index("\n\n\n", start)],
        namespace,
    )
    return namespace[name]


def test_the_host_opens_what_the_judge_seals():
    seal = _judge_function("seal")
    nonce = bytes(range(16))
    for secret in (
        {"reward": 0.25, "reason": "ok"},
        {"reward": 1 / 3, "reason": "x" * 500},
    ):
        sealed = seal(secret, KEY, nonce)
        assert signing.unseal(sealed, KEY, nonce) == secret
        assert json.dumps(secret["reward"]) not in bytes.fromhex(sealed).decode(
            "latin1"
        )
    with pytest.raises(ValueError):
        signing.unseal(seal({"reward": 1.0}, KEY, nonce), "another-key", nonce)


def test_an_agent_that_reaches_the_verifier_port_does_not_see_the_final_grade(
    tmp_path,
):
    """The agent can call /token and /final itself (the network allows the
    judge as a host, not port by port). With hidden tests in final.py, what
    comes back in the clear must be only its session score; the final grade
    is for the host."""
    proc, agent_url, verifier_url = _start_judge(
        SYMBOLIC / "environment",
        tmp_path / "data",
        tmp_path / "judge.log",
        signing_key=KEY,
    )
    try:
        request = urllib.request.Request(
            f"{agent_url}/submit", data=json.dumps({"expr": "0.5 * x"}).encode()
        )
        session = json.loads(urllib.request.urlopen(request, timeout=10).read())
        reply_bytes = _final_from((agent_url, verifier_url))
    finally:
        proc.kill()
        proc.wait()

    reply = json.loads(reply_bytes)
    hidden = json.loads((SYMBOLIC / "tests" / "grader_tests.json").read_text())[
        "final_cases"
    ][0]["reward"]
    assert session["score"] != pytest.approx(hidden)  # the two really differ

    # What the agent can read:
    assert reply["reward"] == session["score"]
    assert str(hidden)[:8] not in reply_bytes.decode()
    assert "sealed" in reply

    # What the host records:
    verifier_dir = tmp_path / "verifier"
    verifier_dir.mkdir()
    (verifier_dir / signing.FINAL_FILE).write_bytes(reply_bytes)
    result = signing.read_final(verifier_dir, KEY)
    assert result["reward"] == pytest.approx(hidden)
    assert result["session_reward"] == session["score"]


def test_a_sealed_part_that_was_swapped_or_cut_is_refused(tmp_path):
    seal = _judge_function("seal")
    nonce = bytes(16)
    good = final(
        sealed=seal({"reward": 0.9, "reason": "ok"}, KEY, nonce), nonce=nonce.hex()
    )
    good["signature"] = signing.sign(good, KEY)
    opened = signing.read_final(write(tmp_path, good), KEY)
    assert opened["reward"] == 0.9

    swapped = {**good, "sealed": seal({"reward": 1.0, "reason": "ok"}, KEY, nonce)}
    with pytest.raises(signing.UntrustedResult, match="does not match"):
        signing.read_final(write(tmp_path, swapped), KEY)

    # Signed by the judge, yet unreadable: refused, not half-trusted.
    cut = final(sealed="zz", nonce=nonce.hex())
    cut["signature"] = signing.sign(cut, KEY)
    with pytest.raises(signing.UntrustedResult, match="sealed"):
        signing.read_final(write(tmp_path, cut), KEY)


def test_the_length_of_the_sealed_part_says_nothing_about_the_grade():
    """A 0.0 is three characters and a full float is nineteen. Unpadded, the
    agent could tell them apart by the size of what it cannot read."""
    seal = _judge_function("seal")
    nonce = bytes(16)
    lengths = {
        len(seal({"reward": reward, "reason": reason}, KEY, nonce))
        for reward in (0.0, 1.0, 0.6098616044633652)
        for reason in ("", "ok", "x" * 300)
    }
    assert len(lengths) == 1
    long = seal({"reward": 0.5, "reason": "y" * 3000}, KEY, nonce)
    assert len(long) % 2048 == 0  # hex of whole 1024-byte blocks
    assert signing.unseal(long, KEY, nonce)["reason"] == "y" * 3000


async def test_a_local_run_records_the_final_grade_even_with_a_key_exported(
    tmp_path, monkeypatch
):
    """The local executor reads the judge's reply itself. If its judge
    inherited a signing key it would seal the final grade, and the row would
    hold the session score instead."""
    from reef_eval import Lab
    from reef_eval.executors import LocalExecutor

    monkeypatch.setenv(signing.KEY_VARIABLE, KEY)
    hidden = json.loads((SYMBOLIC / "tests" / "grader_tests.json").read_text())[
        "final_cases"
    ][0]["reward"]
    submit = (
        'python3 -c "import os, urllib.request; urllib.request.urlopen('
        "urllib.request.Request(os.environ['JUDGE_URL'] + '/submit', "
        'data=b\'{\\"expr\\": \\"0.5 * x\\"}\'), timeout=10)"'
    )
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    row = await lab.run(str(SYMBOLIC), {"command": submit, "override_timeout_sec": 20})
    assert row.rewards["reward"] == pytest.approx(hidden)
