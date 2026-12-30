"""The results store: one SQLite table, viewed as a DataFrame.

Design rules (see docs/design.md):

- Dimensions are tags, not schema. Rows carry a free-form JSON tag dict and
  ``df()`` expands tags into columns. Metrics never require a fixed schema:
  each metric function documents the tag names it expects.
- Raw scores only. Normalization happens at query time, never at write time.
- Re-running resumes. Each row's key is a stable ID for the call that
  produced it; ``get()`` lets callers skip work that already has a row.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from reef_eval.types import Row

if TYPE_CHECKING:
    import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    key        TEXT PRIMARY KEY,
    kind       TEXT NOT NULL,
    task       TEXT NOT NULL,
    tags       TEXT NOT NULL,
    rewards    TEXT NOT NULL,
    uri        TEXT,
    created_at REAL NOT NULL
);
-- df(kind) reads through the first of these. The rest are for querying
-- results.sqlite directly, which the data model treats as a supported way to
-- audit a run.
CREATE INDEX IF NOT EXISTS idx_results_kind ON results (kind);
CREATE INDEX IF NOT EXISTS idx_results_task ON results (task);
"""


class Store:
    """SQLite store, safe for use from one asyncio process."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def put(self, row: Row) -> None:
        """Insert a row. Raises on a duplicate key: callers are expected to
        check ``get()`` first, and a violated assumption should be loud."""
        self.put_many([row])

    def put_many(
        self,
        rows: Iterable[Row],
        *,
        clear_traces_of: str | None = None,
        replace_episode: Row | None = None,
    ) -> None:
        """Insert *rows* in one transaction: all of them land, or none do.

        An episode is its trace rows plus its episode row, and writing them
        together means a crash can never leave half an episode behind. It is
        also one commit instead of one per row. ``clear_traces_of`` first
        removes the trace rows of the episode with that key, in the same
        transaction. A retry can supply the exact old row as
        ``replace_episode``. If another writer changed it, the retry fails
        without touching the newer result. Other duplicate keys still raise.
        """
        params = [
            (
                row.key,
                row.kind,
                row.task,
                json.dumps(row.tags, sort_keys=True),
                json.dumps(row.rewards, sort_keys=True),
                row.uri,
                row.created_at,
            )
            for row in rows
        ]
        with self._lock:
            try:
                if replace_episode is not None:
                    key = replace_episode.key
                    if (
                        replace_episode.kind != "episode"
                        or key != clear_traces_of
                        or not any(r[0] == key and r[1] == "episode" for r in params)
                    ):
                        raise ValueError("a retry must replace the same episode")
                    self._conn.execute("BEGIN IMMEDIATE")
                    if self._get_unlocked(key) != replace_episode:
                        raise sqlite3.IntegrityError("episode changed during retry")
                    self._conn.execute("DELETE FROM results WHERE key = ?", (key,))
                if clear_traces_of is not None:
                    self._delete_traces(clear_traces_of)
                self._conn.executemany(
                    "INSERT INTO results"
                    " (key, kind, task, tags, rewards, uri, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    params,
                )
                # Inside the try: a commit can fail too (another process
                # holding the file locked), and without the rollback the
                # batch would stay pending on this connection, visible to
                # get() as if stored and committed by whatever wrote next.
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def get(self, key: str) -> Row | None:
        with self._lock:
            return self._get_unlocked(key)

    def _get_unlocked(self, key: str) -> Row | None:
        cur = self._conn.execute(
            "SELECT key, kind, task, tags, rewards, uri, created_at"
            " FROM results WHERE key = ?",
            (key,),
        )
        hit = cur.fetchone()
        return self._to_row(hit) if hit else None

    def delete_prefix(self, key_prefix: str) -> int:
        """Remove rows whose key starts with *key_prefix*.

        The prefix is matched literally, so a key containing ``*``, ``?`` or
        ``[`` clears its own rows and no other episode's. It is still a
        prefix: ``delete_prefix("run1")`` also removes ``run10``. To remove
        one episode, use :meth:`delete_episode`.
        """
        with self._lock:
            try:
                count = self._delete_prefix(key_prefix)
                self._conn.commit()
            except BaseException:
                self._conn.rollback()  # as in put_many: leave nothing pending
                raise
            return count

    def delete_episode(self, key: str) -> int:
        """Remove one episode: the row stored under *key* and its trace rows
        (``<key>#t0``, ``<key>#t1``, ...). Returns how many rows went.

        This is how an episode is run again in place: with its row gone, the
        next ``Lab.run`` for the key executes instead of skipping. Unlike
        ``delete_prefix(key)`` it leaves other episodes alone, however their
        keys begin: ``run10`` and ``run1#retry`` are not part of ``run1``.
        """
        with self._lock:
            try:
                count = self._conn.execute(
                    "DELETE FROM results WHERE key = ? AND kind = 'episode'", (key,)
                ).rowcount
                count += self._delete_traces(key)
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            return count

    def _delete_traces(self, key: str) -> int:
        """Delete the trace rows of the episode stored under *key*, without
        locking or committing.

        A trace row is ``<key>#t<i>`` with kind ``trace``, and exactly that
        is matched. Keys are free-form, so ``<key>#`` as a prefix would also
        take another episode that happens to be named ``<key>#retry``, along
        with its traces.
        """
        prefix = f"{key}#t"
        # SQLite text length and GLOB stop at NUL. Slice the UTF-8 bytes
        # first and require the entire suffix to consist of ASCII digits.
        start = len(prefix.encode()) + 1
        return self._conn.execute(
            "DELETE FROM results WHERE kind = 'trace'"
            " AND key > ? AND key < ?"
            " AND instr(substr(CAST(key AS BLOB), ?), x'00') = 0"
            " AND CAST(substr(CAST(key AS BLOB), ?) AS TEXT) NOT GLOB '*[^0-9]*'",
            (prefix, f"{key}#u", start, start),
        ).rowcount

    def _delete_prefix(self, key_prefix: str) -> int:
        """The delete itself, without locking or committing."""
        if not key_prefix:
            return self._conn.execute("DELETE FROM results").rowcount
        # A literal prefix is the key range [prefix, prefix-with-last-char+1),
        # which the primary-key index answers directly. Keys compare by code
        # point, so bumping the last character gives the exclusive upper end.
        last = ord(key_prefix[-1])
        if last >= 0x10FFFF:  # no next character: compare the prefix itself
            cur = self._conn.execute(
                "DELETE FROM results WHERE instr(key, ?) = 1",
                (key_prefix,),
            )
        else:
            # U+D800..U+DFFF are surrogates, which are not characters and
            # cannot be stored, so the one after U+D7FF is U+E000.
            following = 0xE000 if last == 0xD7FF else last + 1
            cur = self._conn.execute(
                "DELETE FROM results WHERE key >= ? AND key < ?",
                (key_prefix, key_prefix[:-1] + chr(following)),
            )
        return cur.rowcount

    def df(self, kind: str | None = None) -> pd.DataFrame:
        """All rows as a DataFrame with tags and rewards expanded to columns.

        Reward keys become columns verbatim (a plain Harbor task yields a
        ``reward`` column); tag keys likewise. Collisions are resolved with
        prefixes so every column stays 1-dimensional:

        - a tag named like a base column (``key``, ``kind``, ``task``,
          ``uri``, ``created_at``) becomes ``tag_<name>``;
        - a reward named like a base or tag column becomes ``reward_<name>``.
        """
        import pandas as pd  # deferred: most of the package's import time

        # Filter in SQL: a store is mostly trace rows, and the episode rows
        # are not worth loading every one of those for.
        query = "SELECT * FROM results"
        params: tuple[str, ...] = ()
        if kind is not None:
            query, params = query + " WHERE kind = ?", (kind,)
        with self._lock:
            raw = pd.read_sql_query(query, self._conn, params=params)
        if raw.empty:
            return raw

        base = raw.drop(columns=["tags", "rewards"]).reset_index(drop=True)
        tags = pd.json_normalize(raw["tags"].map(json.loads))
        tags.columns = [f"tag_{c}" if c in base.columns else c for c in tags.columns]
        rewards = pd.json_normalize(raw["rewards"].map(json.loads))
        taken = set(base.columns) | set(tags.columns)
        rewards.columns = [f"reward_{c}" if c in taken else c for c in rewards.columns]
        return pd.concat([base, tags, rewards], axis=1)

    @staticmethod
    def _to_row(hit: tuple) -> Row:
        key, kind, task, tags, rewards, uri, created_at = hit
        return Row(
            key=key,
            kind=kind,
            task=task,
            tags=json.loads(tags),
            rewards=json.loads(rewards),
            uri=uri,
            created_at=created_at,
        )
