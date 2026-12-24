"""The judge's signature on its final result, and what the host makes of it.

The forgery these guard against was run in containers first: a process the
agent left behind rewrote ``reward.json`` and a 0.5 was recorded as 1.0.
``scripts/e2e_cheat.py`` repeats that against real containers; these cover
the same ground without Docker.
"""

import importlib.util
import json
import os
import time
import urllib.request
from pathlib import Path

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
        "issued_at": 1000.0,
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
    result = signing.read_final(write(tmp_path, signed()), KEY, 990.0, 1010.0)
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
        (lambda r: {**r, "issued_at": 1005.0}, "does not match"),
        (lambda r: {k: v for k, v in r.items() if k != "signature"}, "no signature"),
        (lambda r: {**r, "signature": "0" * 64}, "does not match"),
        (lambda r: {**r, "signature": 7}, "no signature"),
        # compare_digest raises on text that is not ASCII; that must be a
        # refusal like any other, not a crash that loses the episode's row.
        (lambda r: {**r, "signature": "\u00e9" * 64}, "does not match"),
        (lambda r: "[" * 100_000, "not JSON"),
        (lambda r: [r], "not a result object"),
        (lambda r: "{not json", "not JSON"),
    ],
)
def test_an_altered_or_unsigned_result_is_refused(tmp_path, tampered, why):
    with pytest.raises(signing.UntrustedResult, match=why):
        signing.read_final(write(tmp_path, tampered(signed())), KEY, 990.0, 1010.0)


def test_a_result_signed_with_another_key_is_refused(tmp_path):
    """What an agent that invents its own key would produce."""
    forged = signed(key="agent-made-this-up", reward=1.0)
    with pytest.raises(signing.UntrustedResult, match="does not match"):
        signing.read_final(write(tmp_path, forged), KEY, 990.0, 1010.0)


def test_a_result_from_an_earlier_episode_is_refused(tmp_path):
    """Genuinely signed, by this key, for this task, but kept from a run
    where the agent did better (a stream carries state between episodes)."""
    kept = write(tmp_path, signed(issued_at=1000.0))
    with pytest.raises(signing.UntrustedResult, match="replayed"):
        signing.read_final(kept, KEY, 2000.0, 2600.0)
    with pytest.raises(signing.UntrustedResult, match="replayed"):
        signing.read_final(kept, KEY, 100.0, 900.0)


def test_a_result_from_another_tasks_judge_is_refused(tmp_path):
    """Every judge in the process signs with the same key, so the result
    says which judge it is and the host checks it is this task's."""
    mine = signing.judge_id(TEMPLATE)
    ok = write(tmp_path, signed(judge=mine))
    assert signing.read_final(ok, KEY, 990.0, 1010.0, judge=mine)["reward"] == 0.5

    for other in (signed(judge="0" * 64), signed()):
        with pytest.raises(signing.UntrustedResult, match="another task"):
            signing.read_final(write(tmp_path, other), KEY, 990.0, 1010.0, judge=mine)


def test_an_enormous_file_is_refused_unread(tmp_path, monkeypatch):
    """The agent's container wrote the file, so it can be any size."""
    monkeypatch.setattr(signing, "MAX_FINAL_BYTES", 100)
    write(tmp_path, json.dumps(signed()) + " " * 200)
    with pytest.raises(signing.UntrustedResult, match="too large"):
        signing.read_final(tmp_path, KEY, 990.0, 1010.0)


def test_a_link_where_the_result_should_be_is_not_followed(tmp_path):
    # The agent's container writes this directory. A link there would be
    # resolved on the host: to another episode's signed result, or to
    # /dev/zero, which never ends.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real = write(elsewhere, signed())
    assert signing.read_final(elsewhere, KEY, 990.0, 1010.0)["reward"] == 0.5
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    (verifier / signing.FINAL_FILE).symlink_to(real / signing.FINAL_FILE)
    with pytest.raises(signing.UntrustedResult):
        signing.read_final(verifier, KEY, 990.0, 1010.0)
    (verifier / signing.FINAL_FILE).unlink()
    (verifier / signing.FINAL_FILE).symlink_to("/dev/zero")
    with pytest.raises(signing.UntrustedResult):
        signing.read_final(verifier, KEY, 990.0, 1010.0)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_pipe_where_the_result_should_be_does_not_hang_the_run(tmp_path):
    os.mkfifo(tmp_path / signing.FINAL_FILE)
    with pytest.raises(signing.UntrustedResult, match="regular file"):
        signing.read_final(tmp_path, KEY, 990.0, 1010.0)


def test_a_missing_result_is_refused(tmp_path):
    with pytest.raises(signing.UntrustedResult, match="no judge_final.json"):
        signing.read_final(tmp_path, KEY, 0.0, 1.0)


def test_signed_nonsense_is_still_refused(tmp_path):
    with pytest.raises(signing.UntrustedResult, match="numeric reward"):
        signing.read_final(write(tmp_path, signed(reward="high")), KEY, 990.0, 1010.0)


def test_the_key_is_made_once_and_an_exported_one_is_kept(monkeypatch):
    monkeypatch.delenv(signing.KEY_VARIABLE, raising=False)
    first = signing.judge_key()
    assert len(first) == 64
    assert signing.judge_key() == first

    monkeypatch.setenv(signing.KEY_VARIABLE, "mine")
    assert signing.judge_key() == "mine"


# ------------------------------------------------ what the executor does


def outcome(tmp_path, **kwargs):
    defaults = dict(claimed={"reward": 0.5}, error=None, error_type=None)
    return _trusted_outcome(tmp_path, KEY, (990.0, 1010.0), **{**defaults, **kwargs})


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


def test_which_episodes_come_back_signed(tmp_path):
    assert _signs_results(TEMPLATE, {})
    assert _signs_results(TEMPLATE, {"environment": {"type": "docker"}})
    # Another backend starts the judge where this process's key cannot reach.
    assert not _signs_results(TEMPLATE, {"environment": {"type": "modal"}})
    assert not _signs_results(tmp_path, {})  # no compose file, no key passed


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
    started = time.time()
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

    result = signing.read_final(
        verifier_dir, KEY, started, time.time(), judge=signing.judge_id(TEMPLATE)
    )
    assert result["reward"] == 0.5
    assert [s["score"] for s in result["submissions"]] == [0.5]


def test_a_judge_without_a_key_does_not_pretend_to_sign(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_SIGNING_KEY", raising=False)
    proc, agent_url, verifier_url = _start_judge(
        TEMPLATE / "environment", tmp_path / "data", tmp_path / "judge.log"
    )
    try:
        reply = json.loads(_final_from((agent_url, verifier_url)))
    finally:
        proc.kill()
        proc.wait()
    assert "signature" not in reply
    assert "issued_at" in reply


def test_the_key_does_not_stay_in_the_judges_environment(tmp_path, monkeypatch):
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


async def test_a_local_command_never_sees_the_signing_key(tmp_path, monkeypatch):
    """One process can run a container episode and a local one. The key the
    first leaves in the environment must not reach the second's command,
    which could sign whatever it liked with it."""
    from reef_eval import Lab
    from reef_eval.executors import LocalExecutor

    monkeypatch.setenv(signing.KEY_VARIABLE, KEY)
    seen = tmp_path / "seen"
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    await lab.run(
        str(TEMPLATE),
        {
            "command": f'echo "key=${{{signing.KEY_VARIABLE}:-none}}" > {seen}',
            "override_timeout_sec": 10,
        },
    )
    assert seen.read_text().strip() == "key=none"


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
    tmp_path, monkeypatch
):
    """The agent can call /token and /final itself (the network allows the
    judge as a host, not port by port). With hidden tests in final.py, what
    comes back in the clear must be only its session score; the final grade
    is for the host."""
    started = time.time()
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
    result = signing.read_final(
        verifier_dir, KEY, started, time.time(), judge=signing.judge_id(SYMBOLIC)
    )
    assert result["reward"] == pytest.approx(hidden)
    assert result["session_reward"] == session["score"]


def test_a_sealed_part_that_was_swapped_or_cut_is_refused(tmp_path):
    seal = _judge_function("seal")
    nonce = bytes(16)
    good = final(
        sealed=seal({"reward": 0.9, "reason": "ok"}, KEY, nonce), nonce=nonce.hex()
    )
    good["signature"] = signing.sign(good, KEY)
    opened = signing.read_final(write(tmp_path, good), KEY, 990.0, 1010.0)
    assert opened["reward"] == 0.9

    swapped = {**good, "sealed": seal({"reward": 1.0, "reason": "ok"}, KEY, nonce)}
    with pytest.raises(signing.UntrustedResult, match="does not match"):
        signing.read_final(write(tmp_path, swapped), KEY, 990.0, 1010.0)

    # Signed by the judge, yet unreadable: refused, not half-trusted.
    cut = final(sealed="zz", nonce=nonce.hex())
    cut["signature"] = signing.sign(cut, KEY)
    with pytest.raises(signing.UntrustedResult, match="sealed"):
        signing.read_final(write(tmp_path, cut), KEY, 990.0, 1010.0)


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

    monkeypatch.setenv("JUDGE_SIGNING_KEY", KEY)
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
