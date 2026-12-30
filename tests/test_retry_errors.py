"""Running failed episodes again, and only those."""

import pytest

from reef_eval import Lab
from reef_eval.types import EpisodeResult, Row, TracePoint


class Flaky:
    """Fails each task's first attempt the way a broken build would: an
    error, no reward. Later attempts score."""

    def __init__(self):
        self.calls: list[str] = []

    async def execute(self, spec):
        self.calls.append(spec.task)
        if self.calls.count(spec.task) == 1:
            return EpisodeResult(
                rewards={},
                error="image failed to build",
                error_type="SandboxBuildFailedError",
            )
        return EpisodeResult(
            rewards={"reward": 1.0}, trace=(TracePoint(t=0.0, score=1.0),)
        )


async def test_a_recorded_failure_is_skipped_by_default(tmp_path):
    executor = Flaky()
    lab = Lab(tmp_path / "lab", executor=executor)
    first = await lab.run("t/a", {"name": "nop"})
    again = await lab.run("t/a", {"name": "nop"})

    assert executor.calls == ["t/a"]
    assert again.tags["error"] == first.tags["error"] == "image failed to build"
    assert again.tags["error_type"] == "SandboxBuildFailedError"


async def test_retry_errors_runs_the_unscored_failure_again(tmp_path):
    executor = Flaky()
    await Lab(tmp_path / "lab", executor=executor).run("t/a", {"name": "nop"})

    lab = Lab(tmp_path / "lab", executor=executor, retry_errors=True)
    row = await lab.run("t/a", {"name": "nop"})

    assert executor.calls == ["t/a", "t/a"]
    assert row.rewards == {"reward": 1.0}
    assert "error" not in row.tags
    # One episode row and its trace: the failed attempt's row was replaced.
    assert sorted(lab.df()["key"]) == [row.key, f"{row.key}#t0"]

    await lab.run("t/a", {"name": "nop"})
    assert len(executor.calls) == 2  # it scored, so it is not retried again


async def test_an_episode_with_a_reward_is_never_retried(tmp_path):
    """Being stopped at the deadline records an error and still gets graded.
    That is a result, and retrying it would re-run every such episode."""
    calls = []

    class TimedOut:
        async def execute(self, spec):
            calls.append(spec.task)
            return EpisodeResult(
                rewards={"reward": 0.4},
                error="agent timed out",
                error_type="AgentTimeoutError",
            )

    lab = Lab(tmp_path / "lab", executor=TimedOut(), retry_errors=True)
    await lab.run("t/a", {"name": "nop"})
    row = await lab.run("t/a", {"name": "nop"})

    assert calls == ["t/a"]
    assert row.rewards == {"reward": 0.4}


async def test_retry_errors_leaves_the_rest_of_a_sweep_alone(tmp_path):
    class OneBroken:
        def __init__(self):
            self.calls: list[str] = []
            self.fixed = False

        async def execute(self, spec):
            self.calls.append(spec.task)
            if spec.task == "t/b" and not self.fixed:
                return EpisodeResult(rewards={}, error="judge never started")
            return EpisodeResult(rewards={"reward": 1.0})

    executor = OneBroken()
    calls = [{"task": t, "agent": {"name": "nop"}} for t in ("t/a", "t/b", "t/c")]
    await Lab(tmp_path / "lab", executor=executor).run_many(calls)

    executor.fixed = True
    retrying = Lab(tmp_path / "lab", executor=executor, retry_errors=True)
    rows = await retrying.run_many(calls)

    assert executor.calls == ["t/a", "t/b", "t/c", "t/b"]
    assert [r.rewards for r in rows] == [{"reward": 1.0}] * 3


def test_cli_retries_only_on_request(tmp_path, monkeypatch, capsys):
    from reef_eval import cli

    executor = Flaky()
    monkeypatch.setattr("reef_eval.FakeExecutor", lambda: executor)
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('name = "t"\n')

    args = [
        "run",
        str(task),
        "--agent",
        "oracle",
        "--fake",
        "--lab",
        str(tmp_path / "lab"),
    ]
    assert cli.main(args) == 1
    assert cli.main(args) == 1
    capsys.readouterr()
    assert cli.main([*args, "--retry-errors"]) == 0
    assert capsys.readouterr().err.count("retry ") == 1

    with pytest.raises(SystemExit):  # a stream's positions build on each other
        cli.main(["stream", str(task), "--agent", "oracle", "--fake", "--retry-errors"])


async def test_a_failure_with_a_type_and_no_message_is_still_a_failure(tmp_path):
    class Silent:
        def __init__(self):
            self.calls = 0

        async def execute(self, spec):
            self.calls += 1
            if self.calls == 1:
                return EpisodeResult(rewards={}, error="", error_type="TimeoutError")
            return EpisodeResult(rewards={"reward": 1.0})

    executor = Silent()
    first = await Lab(tmp_path / "lab", executor=executor).run("t/a", {"name": "nop"})
    assert first.tags["error_type"] == "TimeoutError"

    lab = Lab(tmp_path / "lab", executor=executor, retry_errors=True)
    row = await lab.run("t/a", {"name": "nop"})

    assert executor.calls == 2
    assert row.rewards == {"reward": 1.0}


async def test_stored_error_type_is_retryable(tmp_path):
    row = await _run_after(tmp_path, {"error_type": "TimeoutError"})
    assert row.rewards == {"reward": 1.0}


async def test_an_agent_cannot_earn_a_retry_by_spoiling_its_result(tmp_path):
    """Once the agent has started, it may be why there is no score: a deleted
    reward file, a rewritten reply, a container it killed. Running that again
    would give a bad run another chance, and drop the row that shows it."""
    tags = {"error": "no reward file", "agent_started": True}
    row = await _run_after(tmp_path, tags)
    assert row.rewards == {}
    assert row.tags == tags


async def _run_after(tmp_path, tags) -> Row:
    """The episode, asked for again with *tags* stored from its first run."""
    lab = Lab(tmp_path / "lab", executor=Flaky(), retry_errors=True)
    lab.store.put(Row(key="ep", kind="episode", task="t/a", tags=tags, rewards={}))
    lab.executor.calls.append("t/a")  # that was the first attempt
    return await lab.run("t/a", {"name": "nop"}, key="ep")


async def test_interrupted_retry_preserves_failure_and_trace(tmp_path):
    class Interrupted:
        async def execute(self, spec):
            raise RuntimeError("interrupted")

    lab = Lab(tmp_path, executor=Interrupted(), retry_errors=True)
    old = Row("ep", "episode", "t", {"error": "build"}, {})
    trace = Row("ep#t0", "trace", "t", {}, {"score": 0.2})
    lab.store.put_many([old, trace])
    with pytest.raises(RuntimeError, match="interrupted"):
        await lab.run("t", {}, key="ep")
    assert lab.store.get("ep") == old
    assert lab.store.get("ep#t0") == trace


async def test_stale_retry_cannot_overwrite_a_completed_episode(tmp_path):
    import sqlite3

    winner = Row("ep", "episode", "t", {}, {"reward": 1.0})

    class Racing:
        async def execute(self, spec):
            other = Lab(tmp_path).store
            other.delete_episode("ep")
            other.put(winner)
            return EpisodeResult(rewards={"reward": 0.2})

    lab = Lab(tmp_path, executor=Racing(), retry_errors=True)
    lab.store.put(Row("ep", "episode", "t", {"error": "build"}, {}))
    with pytest.raises(sqlite3.IntegrityError, match="changed during retry"):
        await lab.run("t", {}, key="ep")
    assert lab.store.get("ep") == winner


def test_cli_counts_type_only_errors_even_with_a_reward():
    from reef_eval.cli import _report_rows

    row = Row("ep", "episode", "t", {"error_type": "TimeoutError"}, {"reward": 0.2})
    assert _report_rows([row], "lab") == 1
