import sqlite3

import pytest

from reef_eval.store import Store
from reef_eval.types import Row


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "results.sqlite")


def row(key="k1", **kw):
    defaults = dict(
        key=key,
        kind="episode",
        task="t/x",
        tags={"phase": 1},
        rewards={"reward": 0.5},
        uri="fake://x",
    )
    defaults.update(kw)
    return Row(**defaults)


def test_put_get_roundtrip(store):
    store.put(row())
    got = store.get("k1")
    assert got.task == "t/x"
    assert got.tags == {"phase": 1}
    assert got.rewards == {"reward": 0.5}


def test_duplicate_key_is_loud(store):

    store.put(row())
    assert store.get("k1") is not None
    assert store.get("k2") is None
    with pytest.raises(sqlite3.IntegrityError):
        store.put(row())


def test_df_expands_tags_and_rewards(store):
    store.put(row(key="a", tags={"phase": 1, "arm": "fresh"}))
    store.put(
        row(
            key="b",
            tags={"phase": 2, "arm": "stateful"},
            rewards={"reward": 0.9, "steps": 12},
        )
    )
    df = store.df()
    assert set(df.columns) >= {"key", "kind", "task", "phase", "arm", "reward", "steps"}
    assert df.loc[df.key == "b", "steps"].iloc[0] == 12


def test_df_kind_filter_and_empty(store):
    assert store.df().empty
    store.put(row(key="e1", kind="episode"))
    store.put(row(key="e1#t0", kind="trace", rewards={"score": 0.1}))
    assert list(store.df("trace")["key"]) == ["e1#t0"]


def test_reward_column_collision_prefixed(store):
    store.put(row(key="c", tags={"reward": "tag-wins"}, rewards={"reward": 1.0}))
    df = store.df()
    assert df["reward"].iloc[0] == "tag-wins"
    assert df["reward_reward"].iloc[0] == 1.0


def test_tag_colliding_with_base_column_is_prefixed(store):
    store.put(row(key="x", tags={"task": "short-name", "phase": 1}))
    df = store.df()
    assert df["task"].iloc[0] == "t/x"  # base column wins
    assert df["tag_task"].iloc[0] == "short-name"
    assert df["phase"].iloc[0] == 1


def test_delete_prefix(store):
    store.put(row(key="e1"))
    store.put(row(key="e1#t0", kind="trace"))
    store.put(row(key="e1#t1", kind="trace"))
    store.put(row(key="e2"))
    assert store.delete_prefix("e1#") == 2
    assert store.get("e1") is not None and store.get("e2") is not None
    assert store.get("e1#t0") is None


def test_delete_prefix_matches_literally(store):
    """Keys are user-supplied (stream names, explicit keys), so glob
    characters in one must not reach another episode's rows."""
    store.put(row(key="a1#t0", kind="trace"))
    store.put(row(key="a[1]#t0", kind="trace"))
    store.put(row(key="a*#t0", kind="trace"))
    assert store.delete_prefix("a[1]#") == 1
    assert store.delete_prefix("a*#") == 1
    assert store.get("a1#t0") is not None


def test_put_many_is_all_or_nothing(store):
    store.put(row(key="e1#t1", kind="trace"))
    with pytest.raises(Exception, match="UNIQUE"):
        store.put_many([row(key="e1#t0", kind="trace"), row(key="e1#t1", kind="trace")])
    assert store.get("e1#t0") is None  # the batch's first row rolled back
    store.put(row(key="e2"))  # the connection is still usable


def test_put_many_clears_a_prefix_in_the_same_transaction(store):
    store.put(row(key="e1#t0", kind="trace", rewards={"score": 0.1}))
    store.put_many(
        [row(key="e1#t0", kind="trace", rewards={"score": 0.9}), row(key="e1")],
        clear_traces_of="e1",
    )
    assert store.get("e1#t0").rewards == {"score": 0.9}
    assert store.get("e1") is not None


def test_a_failed_put_many_keeps_what_it_would_have_cleared(store):
    store.put(row(key="e1#t0", kind="trace"))
    store.put(row(key="e1"))
    with pytest.raises(Exception, match="UNIQUE"):
        store.put_many([row(key="e1")], clear_traces_of="e1")
    assert store.get("e1#t0") is not None


@pytest.mark.parametrize("last", ["\ud7ff", "\U0010ffff", "\0\U0010ffff", "#"])
def test_delete_prefix_at_the_edges_of_unicode(store, last):
    """The upper end of the key range is the prefix with its last character
    bumped, which has no meaning after U+10FFFF and lands on a surrogate
    after U+D7FF."""
    prefix = f"e{last}"
    store.put(row(key=f"{prefix}t0", kind="trace"))
    store.put(row(key="e", kind="episode"))
    store.put(row(key="f", kind="episode"))
    assert store.delete_prefix(prefix) == 1
    assert store.get("e") is not None
    assert store.get("f") is not None


class FailingCommit:
    def __init__(self, conn):
        self._conn = conn
        self.fail = True

    def commit(self):
        if self.fail:
            raise sqlite3.OperationalError("database is locked")
        self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_a_failed_commit_leaves_nothing_pending(store):
    """A commit can fail after the inserts succeeded. The batch must not stay
    on the connection, where get() would see it and the next write would
    commit it."""

    store._conn = FailingCommit(store._conn)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        store.put_many([row(key="e1")])
    assert store.get("e1") is None

    store._conn.fail = False
    store.put(row(key="e2"))
    assert store.get("e1") is None  # the failed batch did not ride along


def test_a_failed_delete_leaves_nothing_pending(store):

    store.put(row(key="e1#t0", kind="trace"))
    store._conn = FailingCommit(store._conn)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        store.delete_prefix("e1#")
    assert store.get("e1#t0") is not None  # the delete did not half-happen


def test_delete_episode_removes_one_episode_and_only_that_one(store):
    """Keys that begin alike are different episodes. The documented way to
    run one again used delete_prefix(key), which took its neighbours too."""
    for key in ("run1", "run10", "run1-b"):
        store.put(row(key=key))
        store.put(row(key=f"{key}#t0", kind="trace"))
        store.put(row(key=f"{key}#t1", kind="trace"))

    assert store.delete_episode("run1") == 3

    left = sorted(store.df()["key"])
    assert left == ["run1-b", "run1-b#t0", "run1-b#t1", "run10", "run10#t0", "run10#t1"]
    assert store.delete_episode("run1") == 0  # already gone: nothing to do


def test_an_episode_owns_its_traces_and_not_a_lookalike_neighbour(store):
    """Keys are free-form. ``run1#retry`` is its own episode, and so is one
    named like a trace row; neither belongs to ``run1``."""
    store.put(row(key="run1"))
    store.put(row(key="run1#t0", kind="trace"))
    store.put(row(key="run1#t12", kind="trace"))
    neighbours = [
        row(key="run1#retry"),
        row(key="run1#retry#t0", kind="trace"),
        row(key="run1#t0x"),  # an episode whose name merely looks like a trace
        row(key="run1#t0#t0", kind="trace"),  # ...and that episode's trace
        row(key="run1#t"),
    ]
    for neighbour in neighbours:
        store.put(neighbour)

    assert store.delete_episode("run1") == 3

    assert sorted(store.df()["key"]) == sorted(n.key for n in neighbours)


def test_rewriting_an_episode_clears_only_its_own_stale_traces(store):
    """What Lab.run does when it stores an episode over leftovers."""
    store.put(row(key="run1#t0", kind="trace"))
    store.put(row(key="run1#retry"))
    store.put(row(key="run1#retry#t0", kind="trace"))

    store.put_many(
        [row(key="run1#t0", kind="trace"), row(key="run1")], clear_traces_of="run1"
    )

    assert sorted(store.df()["key"]) == [
        "run1",
        "run1#retry",
        "run1#retry#t0",
        "run1#t0",
    ]


def test_delete_episode_spares_another_episodes_trace(store):
    store.put(row(key="run#t0", kind="trace"))
    assert store.delete_episode("run#t0") == 0
    assert store.get("run#t0") is not None


def test_delete_episode_matches_the_full_key_including_nul(store):
    key = "雪\0run"
    store.put(row(key=key))
    store.put(row(key=key + "#t0", kind="trace"))
    neighbour = key + "#t0\0other"
    store.put(row(key=neighbour, kind="trace"))
    assert store.delete_episode(key) == 2
    assert store.get(neighbour) is not None
