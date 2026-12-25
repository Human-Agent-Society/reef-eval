"""Reading files the agent's container wrote.

After an episode the host reads a few files out of the trial directory:
the agent's exit code, the submission log, the judge's signed reply. The
agent's container had those directories mounted, so what sits at each path
is the agent's choice. A symlink there would be followed on the host (to
``/dev/zero``, say, which never ends), a FIFO would block the read for
good, and an ordinary file can be any size. Any of those from one agent
would stall or sink the whole sweep, so none of these files is opened with
a plain ``Path.read_text()``: they all come through here.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

MAX_BYTES = 64 * 1024 * 1024
"""The default cap: more than any log or result needs."""


class UnreadableFile(OSError):
    """What is at the path is not a file this process will read."""


def read_regular_file(path: Path, *, limit: int = MAX_BYTES) -> bytes:
    """The bytes of *path*, if it is an ordinary file of at most *limit*.

    Raises ``OSError``: the usual ones for a missing file or a symlink
    (which is refused, not followed), and :class:`UnreadableFile` for a
    FIFO, device, socket or directory, or a file over the limit. The open
    does not block and the read is bounded.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise UnreadableFile(f"{path.name} is not a regular file")
        data = file.read(limit + 1)
    if len(data) > limit:
        raise UnreadableFile(f"{path.name} is too large (over {limit} bytes)")
    return data


def read_text(path: Path, *, limit: int = MAX_BYTES) -> str:
    """:func:`read_regular_file`, decoded; bytes that are not UTF-8 become
    replacement characters instead of an error."""
    return read_regular_file(path, limit=limit).decode("utf-8", errors="replace")
