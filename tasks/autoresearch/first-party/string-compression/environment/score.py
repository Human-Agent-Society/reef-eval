"""The scoring rule, run by the judge on every submission. Teaching point: grading code the agent SHIPS, safely.

The artifact contains a decompressor program plus a payload. The grader runs
the decompressor in a subprocess and requires a byte-exact round trip;
reward = corpus bytes / (decompressor source bytes + payload string bytes).

Walls:
- the reference corpus is loaded into memory and every on-disk copy the
  verifier container holds is DELETED before the decompressor runs, so
  "decompress by reading the reference file" finds nothing;
- the subprocess gets a hard timeout and an empty temp cwd;
- the decompressor runs as a dedicated unprivileged user, not as the judge.
  The judge is one long-lived container that grades every submission, so
  anything one decompressor could leave behind is there for the next:
  without this wall, submission 1 ships the corpus as its payload and writes
  it to /tmp, and submission 2 is a 45-byte decompressor that reads it back.
  So after each run every process that user still has is killed and every
  file it left in a shared scratch directory is deleted, and the judge keeps
  the submitted payloads where only it can read them (``judge_server.py``
  makes its data directory private).

The last wall needs root to switch users, which the judge has in its
container. A grader run as an ordinary user (the test suite, ``--local``)
cannot build it and runs the decompressor as itself; that is one more reason
local scores are for development only.
"""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

CORPUS = (Path(__file__).parent / "corpus.txt").read_text()
TIMEOUT_SEC = 15
MAX_DECOMPRESSOR_BYTES = 100_000


# The user submitted code runs as. A uid of its own, used by nothing else in
# the image, so "owned by this uid" means "left by a decompressor".
SANDBOX_UID = SANDBOX_GID = 61234
# Every directory in the judge image that any user may write to: the only
# places a decompressor can leave a file. An image that adds another one
# (check with `find / -xdev -type d -perm -0002`) must add it here.
SHARED_SCRATCH = ("/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue", "/run/lock")


def _can_sandbox() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def _kill_sandbox_processes() -> None:
    """Kill every process the sandbox user still has.

    The timeout kills the decompressor itself, but a process it forked and
    detached would outlive it and be waiting when the next submission runs.
    """
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        with contextlib.suppress(OSError):
            if os.stat(f"/proc/{entry}").st_uid == SANDBOX_UID:
                os.kill(int(entry), signal.SIGKILL)


def _delete_sandbox_files() -> None:
    """Delete whatever the sandbox user left in the shared scratch
    directories. Only entries that user owns are touched."""
    scratch = {*SHARED_SCRATCH, tempfile.gettempdir()}
    for top in sorted(scratch):
        for root, dirs, files in os.walk(top, topdown=False):
            for name in files + dirs:
                path = os.path.join(root, name)
                with contextlib.suppress(OSError):
                    if os.lstat(path).st_uid != SANDBOX_UID:
                        continue
                    if os.path.isdir(path) and not os.path.islink(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.unlink(path)


def _run_decompressor(program: Path, cwd: str) -> subprocess.CompletedProcess:
    """Run the submitted program, as the sandbox user when that is possible.

    Raises ``subprocess.TimeoutExpired`` past the time limit.
    """
    sandbox: dict = {}
    if _can_sandbox():
        # The program has to be able to read itself and nothing else here.
        os.chown(cwd, SANDBOX_UID, SANDBOX_GID)
        os.chown(program, SANDBOX_UID, SANDBOX_GID)
        sandbox = {
            "user": SANDBOX_UID,
            "group": SANDBOX_GID,
            "extra_groups": [],
            # Nothing of the judge's environment, and temp files in the
            # directory that is about to be deleted.
            "env": {"PATH": os.defpath, "HOME": cwd, "TMPDIR": cwd},
        }
    try:
        return subprocess.run(
            [sys.executable, str(program)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SEC,
            cwd=cwd,
            **sandbox,
        )
    finally:
        if sandbox:
            _kill_sandbox_processes()
            _delete_sandbox_files()


def _delete_reference_copies() -> None:
    """Remove every corpus copy the verifier container might hold (no-op on
    dev machines, where these absolute paths don't exist)."""
    for path in (
        Path("/judge/corpus.txt"),
        Path("/tests/corpus.txt"),
        Path("/app/corpus.txt"),
    ):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def grade(artifact: Path | None) -> dict:
    if artifact is None or not Path(artifact).exists():
        return {"reward": 0.0, "reason": "no solution.json artifact"}
    try:
        solution = json.loads(Path(artifact).read_text())
        decompressor, payload = solution["decompressor"], solution["payload"]
        if not isinstance(decompressor, str) or not isinstance(payload, str):
            raise TypeError("decompressor and payload must be strings")
    except (KeyError, ValueError, TypeError) as e:
        return {"reward": 0.0, "reason": f"malformed solution: {e}"}
    if len(decompressor.encode()) > MAX_DECOMPRESSOR_BYTES:
        return {"reward": 0.0, "reason": "decompressor too large"}

    _delete_reference_copies()

    with tempfile.TemporaryDirectory() as tmp:
        program = Path(tmp) / "decompress.py"
        program.write_text(f"PAYLOAD = {payload!r}\n" + decompressor)
        try:
            run = _run_decompressor(program, tmp)
        except subprocess.TimeoutExpired:
            return {"reward": 0.0, "reason": f"decompressor exceeded {TIMEOUT_SEC}s"}
    if run.returncode != 0:
        return {"reward": 0.0, "reason": f"decompressor failed: {run.stderr[:200]}"}
    if run.stdout != CORPUS:
        return {"reward": 0.0, "reason": "round trip is not byte-exact"}

    compressed = len(decompressor.encode()) + len(payload.encode())
    return {
        "reward": len(CORPUS.encode()) / compressed,
        "compressed_bytes": compressed,
    }
