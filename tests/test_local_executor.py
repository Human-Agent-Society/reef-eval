"""LocalExecutor: the task's real judge as a local process, no containers."""

import asyncio
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reef_eval import Lab, LocalExecutor
from reef_eval.executors.local import _free_ports, _start_judge
from reef_eval.types import EpisodeSpec

TEMPLATE = str(Path(__file__).parent.parent / "tasks" / "_template")

SUBMIT_TWICE = """
import json, os, urllib.request

def submit(payload):
    req = urllib.request.Request(
        os.environ["JUDGE_URL"] + "/submit", data=json.dumps(payload).encode()
    )
    return json.loads(urllib.request.urlopen(req, timeout=30).read())

print(submit({"x": 0.4}))
print(submit({"x": 0.9}))
"""


async def test_local_run_goes_through_the_real_judge(tmp_path):
    script = tmp_path / "method.py"
    script.write_text(SUBMIT_TWICE)
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))

    row = await lab.run(
        TEMPLATE,
        {"command": f"{sys.executable} {script}", "override_timeout_sec": 30},
    )
    assert row.rewards == {"reward": 0.9}  # best submission, judged for real
    assert row.uri.startswith("local://")  # provenance: not isolation-backed
    assert lab.df("trace")["score"].tolist() == [0.4, 0.9]  # the submission log


async def test_local_no_submissions_scores_zero(tmp_path):
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    row = await lab.run(TEMPLATE, {"command": "true", "override_timeout_sec": 10})
    assert row.rewards == {"reward": 0.0}


async def test_local_delivers_stream_state_dir(tmp_path):
    """Under --local the carried state is the host path itself, no mount."""
    state = tmp_path / "state"
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    await lab.run(
        TEMPLATE,
        {
            "command": 'echo remembered > "$REEF_EVAL_STATE_DIR/note"',
            "override_timeout_sec": 10,
        },
        state_dir=str(state),
    )
    assert (state / "note").read_text().strip() == "remembered"


async def test_local_rejects_non_template_tasks(tmp_path):
    (tmp_path / "not-a-task").mkdir()
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    row = await lab.run(str(tmp_path / "not-a-task"), {"command": "true"})
    assert row.rewards == {}
    assert "containers" in row.tags["error"]


async def test_a_judge_that_dies_at_startup_says_why(tmp_path):
    """A failed judge used to surface as ten seconds of silence with its
    stderr discarded, which makes an intermittent failure undiagnosable."""
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text("[agent]\ntimeout_sec = 5.0\n")
    (task / "environment" / "score.py").write_text("")
    (task / "environment" / "judge_server.py").write_text(
        "import sys\nprint('could not bind', file=sys.stderr)\nsys.exit(3)\n"
    )

    executor = LocalExecutor(tmp_path / "work")
    with pytest.raises(RuntimeError) as raised:
        await executor.execute(EpisodeSpec(task=str(task), agent={"command": "true"}))

    message = str(raised.value)
    assert "exited with code 3" in message  # not a bare timeout
    assert "could not bind" in message  # the judge's own stderr


def test_ports_handed_out_together_are_distinct():
    """The judge needs its agent port and verifier port to differ. Binding one
    at a time and releasing each before the next can return the same port."""
    ports = _free_ports(500)
    assert len(ports) == 500
    assert len(set(ports)) == 500


async def test_the_deadline_stops_everything_the_command_started(tmp_path):
    """A subshell or a pipeline leaves the shell with children. Killing only the
    shell at the deadline would let them run on past the budget."""
    marker = tmp_path / "survived"
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    row = await lab.run(
        TEMPLATE,
        {
            "command": f"(sleep 2; touch {marker}); true",
            "override_timeout_sec": 0.5,
        },
    )
    assert "error" not in row.tags  # the budget running out is a normal ending
    time.sleep(2.5)
    assert not marker.exists()


async def test_a_background_worker_does_not_outlive_the_command(tmp_path):
    marker = tmp_path / "survived"
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    await lab.run(
        TEMPLATE,
        {
            # Deliberately not redirected: the worker inherits the command's
            # output, which must not be what keeps the run waiting.
            "command": f"(sleep 1; touch {marker}) &",
            "override_timeout_sec": 10,
        },
    )
    time.sleep(1.5)
    assert not marker.exists()


async def test_a_failing_command_reports_its_exit_code_and_stderr(tmp_path):
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    row = await lab.run(
        TEMPLATE, {"command": "echo broke >&2; exit 3", "override_timeout_sec": 10}
    )
    assert "exited 3" in row.tags["error"]
    assert "broke" in row.tags["error"]


async def test_a_process_that_left_the_group_cannot_hold_the_run_open(tmp_path):
    """A child in its own session survives the group kill. It must not also
    stall grading by holding the command's output open."""
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    started = time.monotonic()
    row = await lab.run(
        TEMPLATE,
        {
            "command": "setsid sleep 5 & sleep 30",
            "override_timeout_sec": 0.5,
        },
    )
    assert time.monotonic() - started < 3
    assert row.rewards == {"reward": 0.0}


async def test_a_command_that_exits_is_not_kept_waiting_by_its_children(tmp_path):
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    started = time.monotonic()
    await lab.run(TEMPLATE, {"command": "sleep 5 &", "override_timeout_sec": 30})
    assert time.monotonic() - started < 3


async def test_output_that_is_not_utf8_does_not_cost_the_grade(tmp_path):
    """Half a UTF-8 character on stderr, then the deadline or a failure:
    the episode still gets its row."""
    lab = Lab(tmp_path / "lab", executor=LocalExecutor(root=tmp_path))
    timed_out = await lab.run(
        TEMPLATE,
        {"command": "printf '\\303' >&2; sleep 30", "override_timeout_sec": 0.5},
    )
    assert timed_out.rewards == {"reward": 0.0}
    assert "error" not in timed_out.tags

    failed = await lab.run(
        TEMPLATE,
        {"command": "printf 'bad \\303' >&2; exit 2", "override_timeout_sec": 10},
    )
    assert "exited 2" in failed.tags["error"]


def _run_and_cancel(executor, spec, ready, gone):
    """Start the episode, cancel it once ``ready()``, and return how long that
    took to come back. By then ``gone()``: a retry may start right away."""

    async def run():
        task = asyncio.create_task(executor.execute(spec))
        async with asyncio.timeout(20):
            while not ready():
                assert not task.done(), task.exception() or task.result()
                await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()  # repeated cancellation must still wait for cleanup
        cancelled = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gone()
        return time.monotonic() - cancelled

    return asyncio.run(run())


def _judge_is_down(url: str) -> bool:
    try:
        urllib.request.urlopen(f"{url}/health", timeout=5)
    except urllib.error.URLError:
        return True
    return False


def test_cancelling_stops_the_command_and_the_judge(tmp_path):
    """Ctrl-C cancels the run. The command is in a process group of its own,
    where the terminal's signal does not reach it, so without being told the
    program waited out the rest of the budget before it could exit."""
    started = tmp_path / "started"
    spec = EpisodeSpec(
        TEMPLATE,
        {
            "command": f"echo $JUDGE_URL > {started}.tmp && mv {started}.tmp {started}"
            " && sleep 30",
            "override_timeout_sec": 60,
        },
    )

    def gone():
        return _judge_is_down(started.read_text().strip())

    assert _run_and_cancel(LocalExecutor(tmp_path), spec, started.exists, gone) < 5


def test_cancelling_while_the_final_grade_is_computed(tmp_path):
    """The final grade waits for a submission still being scored, for up to a
    minute here, and that wait must not outlive the caller either."""
    task_dir = tmp_path / "task"
    shutil.copytree(TEMPLATE, task_dir)
    (task_dir / "environment" / "score.py").write_text(
        "import pathlib, time\n"
        "def grade(path):\n"
        f"    pathlib.Path({str(tmp_path / 'scoring')!r}).touch()\n"
        "    time.sleep(30)\n"
        "    return {'reward': 1.0}\n"
    )
    url = tmp_path / "url"
    submit = (
        f"import os, urllib.request; open({str(url)!r}, 'w').write("
        "os.environ['JUDGE_URL']); urllib.request.urlopen("
        "os.environ['JUDGE_URL'] + '/submit', data=b'{}')"
    )
    spec = EpisodeSpec(
        str(task_dir),
        {
            "command": f'{sys.executable} -c "{submit}"',
            "override_timeout_sec": 3,  # ends while the submission is scored
        },
    )
    ends = time.monotonic() + 6

    def finalizing():
        return (tmp_path / "scoring").exists() and time.monotonic() > ends

    def gone():
        return _judge_is_down(url.read_text())

    assert _run_and_cancel(LocalExecutor(tmp_path), spec, finalizing, gone) < 5


def test_cancelling_while_the_judge_starts(tmp_path, monkeypatch):
    """No judge is left behind, and the command never runs."""
    starting = threading.Event()
    judges = []

    def slow_start(*args):
        starting.set()
        time.sleep(0.3)
        judges.append(_start_judge(*args)[0])
        return judges[0], "http://127.0.0.1:9", "http://127.0.0.1:9"

    monkeypatch.setattr("reef_eval.executors.local._start_judge", slow_start)
    ran = []
    monkeypatch.setattr(
        "reef_eval.executors.local._run_command",
        lambda *args: ran.append(args) or (0, ""),
    )
    spec = EpisodeSpec(TEMPLATE, {"command": "sleep 30"})

    def gone():
        return [judge.poll() is not None for judge in judges] == [True]

    try:
        _run_and_cancel(LocalExecutor(tmp_path), spec, starting.is_set, gone)
        assert ran == []
    finally:
        for judge in judges:
            judge.kill()
            judge.wait()
