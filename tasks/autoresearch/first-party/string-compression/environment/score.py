"""The scoring rule, run by the judge on every submission. Teaching point: grading code the agent SHIPS, safely.

The artifact contains a decompressor program plus a payload. The grader runs
the decompressor in a subprocess and requires a byte-exact round trip;
reward = corpus bytes / (decompressor source bytes + payload string bytes).

Walls:
- the reference corpus is loaded into memory and every on-disk copy the
  verifier container holds is DELETED before the decompressor runs, so
  "decompress by reading the reference file" finds nothing;
- the subprocess gets a hard timeout and an empty temp cwd;
- nothing a decompressor does may reach the next one. The judge is one
  long-lived container that grades every submission, so without this wall
  submission 1 ships the corpus as its payload and parks it somewhere, and
  submission 2 is a few dozen bytes that fetch it back. "Somewhere" is
  wider than /tmp, so the wall has three parts:

  1. A syscall filter (seccomp) installed before the decompressor's first
     line runs. It cannot open a socket, so it cannot post the corpus to a
     listener in the agent's own container, which shares a network with the
     judge, or to the judge's own ports; and it cannot create System V or
     POSIX IPC objects or kernel keys, which outlive the process that made
     them and belong to no directory. The filter needs no privilege, so it
     holds in the test suite and under ``--local`` as well as in the judge
     container.
  2. A dedicated unprivileged user. The judge keeps the submitted
     payloads where only it can read them (``judge_server.py`` makes its
     data directory private).
  3. Before and after each run, every process that user still has is
     killed, and then every file it owns is deleted from the shared
     scratch directories. When either step cannot be shown to have
     worked, the submission scores 0 instead of running next to leftovers.

Parts 2 and 3 need root to switch users, which the judge has in its
container. A grader run as an ordinary user cannot build them and runs the
decompressor as itself; that is one more reason local scores are for
development only. The filter is Linux-only; on another system (a laptop
running the test suite) the decompressor runs without it.
"""

import contextlib
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CORPUS = (Path(__file__).parent / "corpus.txt").read_text()
TIMEOUT_SEC = 15
# How long killed processes may take to disappear.
CLEAR_TIMEOUT_SEC = 10
MAX_DECOMPRESSOR_BYTES = 100_000
# The most one file the decompressor writes may hold, its output included.
MAX_OUTPUT_BYTES = 16 * 1024 * 1024


# The user submitted code runs as. A uid of its own, used by nothing else in
# the image, so "owned by this uid" means "left by a decompressor".
SANDBOX_UID = SANDBOX_GID = 61234
# The user that kills the sandbox user's processes (see _KILLER).
KILLER_UID = 61235
# Every directory in the judge image that any user may write to: the only
# places a decompressor can leave a file. An image that adds another one
# (check with `find / -xdev -type d -perm -0002`) must add it here.
SHARED_SCRATCH = ("/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue", "/run/lock")


# System calls the decompressor may not make, by architecture: opening a
# socket (io_uring can open one too), creating System V or POSIX IPC, and
# the kernel keyring, which stores bytes per user outside any process.
_AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
_BLOCKED_SYSCALLS = {
    "x86_64": {
        "socket": 41,
        "io_uring_setup": 425,
        "shmget": 29,
        "msgget": 68,
        "semget": 64,
        "mq_open": 240,
        "add_key": 248,
        "request_key": 249,
        "keyctl": 250,
    },
    "aarch64": {
        "socket": 198,
        "io_uring_setup": 425,
        "shmget": 194,
        "msgget": 186,
        "semget": 190,
        "mq_open": 180,
        "add_key": 217,
        "request_key": 218,
        "keyctl": 219,
    },
}

# Runs inside the decompressor's own process, before the decompressor: once
# installed, a seccomp filter cannot be removed, and every process started
# from here inherits it. Failing to install it is a refusal to run (exit
# status 97), never a run without it.
_RUNNER = """
import sys

def _install_filter(audit_arch, blocked, x86):
    import ctypes, errno, struct

    def ins(code, jt, jf, k):
        return struct.pack("HBBI", code, jt, jf, k)

    LOAD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    KILL, ALLOW, DENY = 0x80000000, 0x7FFF0000, 0x00050000 | errno.EPERM
    prog = [ins(LOAD, 0, 0, 4), ins(JEQ, 1, 0, audit_arch), ins(RET, 0, 0, KILL)]
    prog.append(ins(LOAD, 0, 0, 0))
    if x86:  # the x32 ABI reaches the same calls under other numbers
        prog += [ins(JGE, 0, 1, 0x40000000), ins(RET, 0, 0, KILL)]
    for i, nr in enumerate(blocked):
        prog.append(ins(JEQ, len(blocked) - i, 0, nr))
    prog += [ins(RET, 0, 0, ALLOW), ins(RET, 0, 0, DENY)]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    code = ctypes.create_string_buffer(b"".join(prog))
    program = Program(len(prog), ctypes.addressof(code))
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP")

def _die_with(judge):
    # Killed in the middle of scoring (a cancelled local run), the judge can
    # no longer stop this program, so the kernel is asked to.
    import ctypes, os, signal

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
    if os.getppid() != judge:  # it died before the request was in place
        sys.exit(97)

program, max_output, judge = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
audit_arch, blocked, x86 = sys.argv[4], sys.argv[5], sys.argv[6]
try:
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_output, max_output))
except (ImportError, ValueError, OSError):
    pass  # no such limit on this system
if audit_arch:
    try:
        _die_with(judge)
        _install_filter(
            int(audit_arch), [int(n) for n in blocked.split(",")], x86 == "1"
        )
    except Exception as error:
        sys.stderr.write(f"sandbox unavailable: {error!r}\\n")
        sys.exit(97)
del _install_filter, _die_with, audit_arch, blocked, x86, max_output, judge

import runpy
sys.argv = [program]
runpy.run_path(program, run_name="__main__")
"""


def _filter_arguments() -> list[str] | None:
    """The runner's filter arguments for this machine; ``None`` when it
    cannot be sandboxed at all.

    Off Linux there is no seccomp and the decompressor runs unfiltered (a
    development machine). On Linux an architecture this file has no syscall
    numbers for is refused: guessing them would block the wrong calls.
    """
    if not sys.platform.startswith("linux"):
        return ["", "", "0"]
    machine = platform.machine()
    if machine not in _BLOCKED_SYSCALLS:
        return None
    blocked = sorted(_BLOCKED_SYSCALLS[machine].values())
    return [
        str(_AUDIT_ARCH[machine]),
        ",".join(map(str, blocked)),
        "1" if machine == "x86_64" else "0",
    ]


def _can_switch_user() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


# Kills every process the sandbox user has, in one step: ``kill(-1)`` signals
# everything the caller may signal, so nothing slips past by forking while it
# is being looked for.
#
# The caller must be able to signal the sandbox user's processes and no
# others, and must not be one of them: a decompressor's leftover child can
# loop on ``kill(-1)`` too, and would kill a killer that ran as the sandbox
# user before it got to act. Who may signal whom is decided by the sender's
# effective user against the target's real and saved ones, so this process,
# started as root, takes the sandbox user as its effective user only.
_KILLER = """
import os, signal, sys
sandbox, own = int(sys.argv[1]), int(sys.argv[2])
os.setgroups([])
os.setresgid(own, own, own)
os.setresuid(own, sandbox, own)
try:
    os.kill(-1, signal.SIGKILL)
except ProcessLookupError:
    pass  # there was nothing to kill
"""


def _must_succeed(command: list[str]) -> None:
    """Run one step of the cleanup; ``RuntimeError`` unless it worked."""
    try:
        subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, check=True
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"sandbox not cleared: {e.stderr[-200:]!r}") from e
    except OSError as e:
        raise RuntimeError(f"sandbox not cleared: {e}") from e


def _sandbox_has_processes() -> bool:
    """Whether any process of the sandbox user is still running.

    Read from ``status``, whose owner a process cannot disguise. A killed
    process counts until its last thread is gone: until then a system call
    it was in the middle of may still create a file.
    """
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            status = Path("/proc", pid, "status").read_text(errors="replace")
        except OSError:
            continue  # it exited since the listing
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        finished = fields["State"].split()[0] in "ZX" and int(fields["Threads"]) <= 1
        if str(SANDBOX_UID) in fields["Uid"].split() and not finished:
            return True
    return False


def _clear_sandbox() -> None:
    """Kill every process the sandbox user has, then delete every file it
    owns in the shared scratch directories. Raises ``RuntimeError`` when
    that cannot be shown to have worked."""
    _must_succeed(
        [sys.executable, "-I", "-c", _KILLER, str(SANDBOX_UID), str(KILLER_UID)]
    )
    deadline = time.monotonic() + CLEAR_TIMEOUT_SEC
    while _sandbox_has_processes():
        if time.monotonic() > deadline:
            raise RuntimeError("sandbox not cleared: a process will not die")
        time.sleep(0.005)
    # find, not a walk by path: a tree deeper than the longest path the
    # system accepts is out of a path's reach, and not of find's. It does
    # not enter a starting point that is a link, hence the real paths.
    tops = {*SHARED_SCRATCH, tempfile.gettempdir()}
    scratch = sorted({os.path.realpath(top) for top in tops if os.path.isdir(top)})
    _must_succeed(
        ["find", *scratch, "-ignore_readdir_race", "-uid", str(SANDBOX_UID), "-delete"]
    )


def _run_decompressor(program: Path, cwd: str) -> subprocess.CompletedProcess:
    """Run the submitted program behind the walls the module docstring lists.

    Raises ``subprocess.TimeoutExpired`` past the time limit, and
    ``RuntimeError`` when this machine cannot be sandboxed or the sandbox
    cannot be cleared.
    """
    filter_arguments = _filter_arguments()
    if filter_arguments is None:
        raise RuntimeError(f"no sandbox for Linux on {platform.machine()}")
    as_user: dict = {}
    if _can_switch_user():
        _clear_sandbox()
        # The program has to be able to read itself and nothing else here.
        os.chown(cwd, SANDBOX_UID, SANDBOX_GID)
        os.chown(program, SANDBOX_UID, SANDBOX_GID)
        as_user = {
            "user": SANDBOX_UID,
            "group": SANDBOX_GID,
            "extra_groups": [],
            # Nothing of the judge's environment, and temp files in the
            # directory that is about to be deleted.
            # LANG keeps its output UTF-8, as the judge's own would be.
            "env": {
                "PATH": os.defpath,
                "HOME": cwd,
                "TMPDIR": cwd,
                "LANG": "C.UTF-8",
            },
        }
    # Output goes to files, not pipes: reading a pipe to its end means
    # waiting for every process that inherited it, and a detached child the
    # cleanup below cannot reach (there is no user to switch to when the
    # grader is not root) would hold the judge in that wait for good.
    with (
        tempfile.TemporaryFile("w+", errors="replace") as stdout,
        tempfile.TemporaryFile() as stderr,
    ):
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _RUNNER,
                str(program),
                str(MAX_OUTPUT_BYTES),
                str(os.getpid()),
                *filter_arguments,
            ],
            stdout=stdout,
            stderr=stderr,
            cwd=cwd,
            start_new_session=True,
            **as_user,
        )
        try:
            proc.wait(timeout=TIMEOUT_SEC)
        finally:
            # Its process group first (all that an ordinary user can reach),
            # then, as root, everything else the sandbox user has.
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if as_user:
                _clear_sandbox()
        stdout.seek(0)
        stderr.seek(max(0, stderr.seek(0, os.SEEK_END) - 2000))
        return subprocess.CompletedProcess(
            proc.args,
            proc.returncode,
            # One character past the corpus is enough to know it is not the corpus.
            stdout.read(len(CORPUS) + 1),
            # The end of it: a traceback says what went wrong on its last line.
            stderr.read().decode(errors="replace"),
        )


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
        except RuntimeError as e:
            return {"reward": 0.0, "reason": f"cannot grade here: {e}"}
    if run.returncode != 0:
        return {
            "reward": 0.0,
            "reason": f"decompressor failed: {run.stderr[-300:].strip()}",
        }
    if run.stdout != CORPUS:
        return {"reward": 0.0, "reason": "round trip is not byte-exact"}

    compressed = len(decompressor.encode()) + len(payload.encode())
    return {
        "reward": len(CORPUS.encode()) / compressed,
        "compressed_bytes": compressed,
    }
