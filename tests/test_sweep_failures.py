"""A failure in one episode, and what it costs the rest of the run."""

import asyncio

import pytest

from reef_eval import Lab
from reef_eval.types import EpisodeResult


async def test_run_many_finishes_the_sweep_before_raising(tmp_path):
    """One episode that raises must not cost the episodes running beside it:
    they finish and are stored, so the re-run repeats only the failure."""

    class OneBad:
        async def execute(self, spec):
            if spec.task == "bad":
                raise RuntimeError("infrastructure fell over")
            await asyncio.sleep(0.05)  # still running when "bad" raises
            return EpisodeResult(rewards={"reward": 1.0})

    lab = Lab(tmp_path / "lab", executor=OneBad())
    calls = [{"task": t, "agent": {"name": "nop"}} for t in ("bad", "a", "b")]

    with pytest.raises(RuntimeError, match="infrastructure fell over"):
        await lab.run_many(calls)

    assert sorted(lab.df("episode")["task"]) == ["a", "b"]


async def test_a_failure_nobody_waited_on_is_not_logged_as_unretrieved(tmp_path):
    """The caller receives the exception, so asyncio's "Future exception was
    never retrieved" for the in-flight future would be noise."""
    import gc

    class Boom:
        async def execute(self, spec):
            raise RuntimeError("boom")

    unretrieved = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda loop, context: unretrieved.append(context))
    lab = Lab(tmp_path / "lab", executor=Boom())

    with pytest.raises(RuntimeError, match="boom"):
        await lab.run("tasks/demo", {"name": "nop"})
    gc.collect()
    await asyncio.sleep(0)

    assert unretrieved == []


def test_a_setup_error_ends_the_run_with_its_message(tmp_path, monkeypatch):
    """A machine that is not set up for a task is not a traceback and not a
    recorded result: the command says what to fix and stores nothing."""
    from reef_eval import Lab, cli
    from reef_eval.executors import SetupError

    class NotSetUp:
        async def execute(self, spec):
            raise SetupError("set DATA_PATH first")

    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('name = "t"\n')
    lab_dir = tmp_path / "lab"
    monkeypatch.setattr(
        cli, "_make_lab", lambda args: Lab(lab_dir, executor=NotSetUp())
    )

    with pytest.raises(SystemExit, match="set DATA_PATH first"):
        cli.main(["run", str(task), "--agent", "oracle", "--lab", str(lab_dir)])
    assert Lab(lab_dir).df().empty


class Slow:
    """Counts its runs; each one takes a moment."""

    def __init__(self):
        self.runs = 0

    async def execute(self, spec):
        self.runs += 1
        await asyncio.sleep(0.1)
        return EpisodeResult(rewards={"reward": 1.0})


async def _three_callers(lab):
    """The same episode wanted three times at once; the first is the leader."""
    callers = [
        asyncio.create_task(lab.run("tasks/demo", {"name": "nop"})) for _ in range(3)
    ]
    await asyncio.sleep(0.02)
    return callers


async def test_cancelling_a_waiting_caller_leaves_the_others_alone(tmp_path):
    """The callers of one episode share a future. Cancelling one of them used
    to cancel it: the rest were cancelled too, and the one doing the work
    raised InvalidStateError with its row already stored."""
    executor = Slow()
    lab = Lab(tmp_path / "lab", executor=executor)
    leader, cancelled, waiter = await _three_callers(lab)
    cancelled.cancel()

    results = await asyncio.gather(leader, cancelled, waiter, return_exceptions=True)

    assert isinstance(results[1], asyncio.CancelledError)
    assert results[0] is results[2]
    assert results[0].rewards == {"reward": 1.0}
    assert executor.runs == 1


async def test_cancelling_the_caller_doing_the_work_hands_it_on(tmp_path):
    executor = Slow()
    lab = Lab(tmp_path / "lab", executor=executor)
    leader, *waiters = await _three_callers(lab)
    leader.cancel()

    results = await asyncio.gather(leader, *waiters, return_exceptions=True)

    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1] is results[2]
    assert results[1].rewards == {"reward": 1.0}
    assert executor.runs == 2  # the cancelled one, and one more for both
    assert lab._inflight == {}


async def test_cancelling_every_caller_runs_nothing_more(tmp_path):
    """What Ctrl-C does: no waiter may take the work over on its way out."""
    executor = Slow()
    lab = Lab(tmp_path / "lab", executor=executor)
    callers = await _three_callers(lab)
    for caller in callers:
        caller.cancel()

    results = await asyncio.gather(*callers, return_exceptions=True)

    assert all(isinstance(r, asyncio.CancelledError) for r in results)
    assert executor.runs == 1
    assert lab._inflight == {}


async def test_a_failure_is_logged_when_it_happens(tmp_path, caplog):
    """A sweep can take hours, and raises only when the last episode ends."""
    logged_during_the_sweep = []

    class OneBad:
        async def execute(self, spec):
            if spec.task == "bad":
                raise RuntimeError("infrastructure fell over")
            await asyncio.sleep(0.05)
            logged_during_the_sweep.append("fell over" in caplog.text)
            return EpisodeResult(rewards={"reward": 1.0})

    lab = Lab(tmp_path / "lab", executor=OneBad())
    calls = [{"task": t, "agent": {"name": "nop"}} for t in ("bad", "good")]
    with pytest.raises(RuntimeError):
        await lab.run_many(calls)
    assert logged_during_the_sweep == [True]
