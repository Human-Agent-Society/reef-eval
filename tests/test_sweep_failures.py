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
