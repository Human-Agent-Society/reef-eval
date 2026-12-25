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
            return EpisodeResult(rewards={}, error="image failed to build")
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
            return EpisodeResult(rewards={"reward": 0.4}, error="agent timed out")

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


def test_the_cli_flag_reaches_the_lab(tmp_path, monkeypatch):
    from reef_eval import cli

    seen = {}
    real_lab = Lab

    def spy(root, **kwargs):
        seen.update(kwargs)
        return real_lab(root, **kwargs)

    monkeypatch.setattr("reef_eval.Lab", spy)
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('name = "t"\n')

    base = ["run", str(task), "--agent", "oracle", "--fake", "--lab"]
    cli.main([*base, str(tmp_path / "lab1")])
    assert seen["retry_errors"] is False
    cli.main([*base, str(tmp_path / "lab2"), "--retry-errors"])
    assert seen["retry_errors"] is True

    with pytest.raises(SystemExit):  # a stream's positions build on each other
        cli.main(["stream", str(task), "--agent", "oracle", "--fake", "--retry-errors"])


async def test_a_failure_with_a_type_and_no_message_is_still_a_failure(tmp_path):
    row = await _run_after(tmp_path, {"error_type": "TimeoutError"})
    assert row.rewards == {"reward": 1.0}


@pytest.mark.parametrize(
    "kind", ["UntrustedResultError", "RewardFileNotFoundError", "VerifierTimeoutError"]
)
async def test_an_agent_cannot_earn_a_retry_by_spoiling_its_result(tmp_path, kind):
    """The agent ran, and something it left behind may be why there is no
    score: a rewritten reply, a deleted reward file. Running that again would
    give a bad run another chance, and drop the row that shows it."""
    tags = {"error": "no usable result", "error_type": kind}
    row = await _run_after(tmp_path, tags)
    assert row.rewards == {}
    assert row.tags == tags


async def _run_after(tmp_path, tags) -> Row:
    """The episode, asked for again with *tags* stored from its first run."""
    lab = Lab(tmp_path / "lab", executor=Flaky(), retry_errors=True)
    lab.store.put(Row(key="ep", kind="episode", task="t/a", tags=tags, rewards={}))
    lab.executor.calls.append("t/a")  # that was the first attempt
    return await lab.run("t/a", {"name": "nop"}, key="ep")
