"""An episode lands in the store whole, under its own key and no other."""

import pytest

from reef_eval import FakeExecutor, Lab
from reef_eval.types import TracePoint


async def test_a_key_with_glob_characters_retries_and_spares_its_neighbours(tmp_path):
    """Trace rows a crashed run left behind are cleared for that key only,
    whatever characters the key holds."""
    from reef_eval.types import Row

    executor = FakeExecutor(
        score=lambda spec: {"reward": 1.0},
        trace=lambda spec: [TracePoint(t=0.0, score=1.0)],
    )
    lab = Lab(tmp_path / "lab", executor=executor)
    await lab.run("tasks/demo", {"name": "nop"}, key="a1")
    stale = Row(key="a[1]#t0", kind="trace", task="t", tags={}, rewards={"score": 0.0})
    lab.store.put(stale)

    await lab.run("tasks/demo", {"name": "nop"}, key="a[1]")

    keys = sorted(lab.df()["key"])
    assert keys == ["a1", "a1#t0", "a[1]", "a[1]#t0"]
    assert lab.store.get("a[1]#t0").rewards == {"score": 1.0}


async def test_an_episode_is_stored_whole_or_not_at_all(tmp_path):
    """The trace and the episode row are one transaction, so a failed write
    leaves nothing for the next run to trip over."""

    executor = FakeExecutor(
        score=lambda spec: {"reward": 1.0},
        trace=lambda spec: [TracePoint(t=0.0, score=1.0)],
    )
    lab = Lab(tmp_path / "lab", executor=executor)
    original = lab.store.put_many

    def failing(rows, **kwargs):
        rows = list(rows)
        return original([*rows, rows[-1]], **kwargs)  # a duplicate key

    lab.store.put_many = failing
    with pytest.raises(Exception, match="UNIQUE"):
        await lab.run("tasks/demo", {"name": "nop"}, key="k")
    assert lab.df().empty


async def test_a_deleted_episode_runs_again(tmp_path):
    executor = FakeExecutor(
        score=lambda spec: {"reward": 1.0},
        trace=lambda spec: [TracePoint(t=0.0, score=1.0)],
    )
    lab = Lab(tmp_path / "lab", executor=executor)
    first = await lab.run("tasks/demo", {"name": "nop"})
    await lab.run("tasks/demo", {"name": "nop"})
    assert len(executor.calls) == 1

    lab.store.delete_episode(first.key)
    await lab.run("tasks/demo", {"name": "nop"})

    assert len(executor.calls) == 2
    assert sorted(lab.df()["key"]) == [first.key, f"{first.key}#t0"]


async def test_running_one_key_leaves_an_episode_named_after_it_alone(tmp_path):
    """``run1`` and ``run1#retry`` can both be explicit keys. Storing either
    must not clear the other."""
    executor = FakeExecutor(
        score=lambda spec: {"reward": 1.0},
        trace=lambda spec: [TracePoint(t=0.0, score=1.0)],
    )
    lab = Lab(tmp_path / "lab", executor=executor)
    await lab.run("tasks/demo", {"name": "nop"}, key="run1#retry")
    await lab.run("tasks/demo", {"name": "nop"}, key="run1")

    assert sorted(lab.df()["key"]) == ["run1", "run1#retry", "run1#retry#t0", "run1#t0"]

    lab.store.delete_episode("run1")
    assert sorted(lab.df()["key"]) == ["run1#retry", "run1#retry#t0"]


async def test_trace_key_is_not_a_cached_episode(tmp_path):
    lab = Lab(
        tmp_path,
        executor=FakeExecutor(
            score=lambda spec: {"reward": 1.0},
            trace=lambda spec: [TracePoint(t=0.0, score=0.5)],
        ),
    )
    await lab.run("tasks/demo", {}, key="run")
    with pytest.raises(ValueError, match="trace"):
        await lab.run("tasks/demo", {}, key="run#t0")
