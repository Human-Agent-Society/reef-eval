"""The judge's own defences, and the cheats they exist to stop.

Rule 5 of CONTRIBUTING: anything claiming to stop an agent from gaming the
score needs a test that actually cheats and fails. The cheats here go
through the real judge and the real grader.
"""

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reef_eval.executors.local import _start_judge

TASKS = Path(__file__).parent.parent / "tasks"
TEMPLATE = TASKS / "_template"
FIRST_PARTY = sorted(
    p for p in (TASKS / "autoresearch" / "first-party").iterdir() if p.is_dir()
)
STRING_COMPRESSION = TASKS / "autoresearch" / "first-party" / "string-compression"

needs_root = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() != 0,
    reason="the grader can only switch to its sandbox user when run as root, "
    "as it is in the judge container",
)


def _load_judge(monkeypatch, judge_dir: Path, data_dir: Path):
    monkeypatch.setenv("JUDGE_DIR", str(judge_dir))
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    spec = importlib.util.spec_from_file_location(
        f"judge_server_{data_dir.parent.name}",
        TEMPLATE / "environment" / "judge_server.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _judge_dir(tmp_path: Path, score_py: str, config: dict | None = None) -> Path:
    judge_dir = tmp_path / "judge"
    judge_dir.mkdir()
    (judge_dir / "score.py").write_text(score_py)
    (judge_dir / "judge_config.json").write_text(json.dumps(config or {}))
    shutil.copy(TEMPLATE / "environment" / "judge_server.py", judge_dir)
    return judge_dir


def _post(url: str, body: bytes, path: str = "/submit") -> tuple[int, dict]:
    req = urllib.request.Request(f"{url}{path}", data=body)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


# ------------------------------------------------------- the copies agree


@pytest.mark.parametrize("task_dir", FIRST_PARTY, ids=lambda p: p.name)
@pytest.mark.parametrize(
    "generic",
    [
        "environment/judge_server.py",
        "environment/docker-compose.yaml",
        "tests/grade.py",
    ],
)
def test_generic_judge_files_match_the_template(task_dir, generic):
    """Each task carries its own copy of the files "task authors never edit"
    (its images are built from its own directory). A fix to the template that
    misses a copy leaves that task running the old judge."""
    assert (task_dir / generic).read_bytes() == (TEMPLATE / generic).read_bytes(), (
        f"{task_dir.name}/{generic} differs from tasks/_template/{generic}; "
        "copy the template over it"
    )


# ------------------------------------------------------------ the uploads


def test_an_oversized_upload_is_refused_unread_and_uncounted(tmp_path):
    score = (TEMPLATE / "environment" / "score.py").read_text()
    judge_dir = _judge_dir(tmp_path, score, {"max_submission_bytes": 64})
    proc, url, _ = _start_judge(judge_dir, tmp_path / "data", tmp_path / "judge.log")
    try:
        code, body = _post(url, b"x" * 65)
        assert code == 413
        assert body["max_submission_bytes"] == 64

        code, body = _post(url, json.dumps({"x": 0.5}).encode())
        assert (code, body["n"], body["score"]) == (200, 0, 0.5)
    finally:
        proc.kill()
        proc.wait()


def test_an_upload_must_declare_its_length(tmp_path):
    """Content-Length used to go straight into int(): a missing or negative
    one read nothing or everything."""
    import http.client
    from urllib.parse import urlparse

    score = (TEMPLATE / "environment" / "score.py").read_text()
    proc, url, _ = _start_judge(
        _judge_dir(tmp_path, score), tmp_path / "data", tmp_path / "judge.log"
    )
    try:
        for bad in ("-1", "many"):
            conn = http.client.HTTPConnection(urlparse(url).netloc, timeout=10)
            conn.putrequest("POST", "/submit")
            conn.putheader("Content-Length", bad)
            conn.endheaders()
            assert conn.getresponse().status == 411
            conn.close()
        with urllib.request.urlopen(f"{url}/status", timeout=10) as resp:
            assert json.loads(resp.read())["used"] == 0
    finally:
        proc.kill()
        proc.wait()


def test_a_refused_upload_says_why_however_large_it_is(tmp_path):
    """Refusing without reading the body reset the connection while the client
    was still sending: past a few MiB it saw a broken pipe, not the reason."""
    score = (TEMPLATE / "environment" / "score.py").read_text()
    judge_dir = _judge_dir(tmp_path, score, {"max_submission_bytes": 64})
    proc, url, _ = _start_judge(judge_dir, tmp_path / "data", tmp_path / "judge.log")
    try:
        large = b"x" * (32 * 1024 * 1024)
        assert _post(url, large)[0] == 413
        assert _post(url, large, path="/sumbit")[0] == 404
    finally:
        proc.kill()
        proc.wait()


def test_an_upload_cut_short_is_not_a_submission(tmp_path):
    """A client that dies halfway through used to spend one submission of the
    budget on a truncated file."""
    import http.client
    import socket
    from urllib.parse import urlparse

    score = (TEMPLATE / "environment" / "score.py").read_text()
    proc, url, _ = _start_judge(
        _judge_dir(tmp_path, score), tmp_path / "data", tmp_path / "judge.log"
    )
    try:
        conn = http.client.HTTPConnection(urlparse(url).netloc, timeout=10)
        conn.putrequest("POST", "/submit")
        conn.putheader("Content-Length", "100")
        conn.endheaders(b'{"x": 0.5}')
        conn.sock.shutdown(socket.SHUT_WR)
        assert conn.getresponse().status == 400
        conn.close()
        with urllib.request.urlopen(f"{url}/status", timeout=10) as resp:
            assert json.loads(resp.read())["used"] == 0
    finally:
        proc.kill()
        proc.wait()


# ------------------------------------------------------------- the locks


SLOW_SCORE = """
import time
def grade(path):
    time.sleep(1.0)
    return {"reward": 1.0, "reason": "ok"}
"""


def test_status_answers_while_a_submission_is_being_scored(monkeypatch, tmp_path):
    module = _load_judge(
        monkeypatch, _judge_dir(tmp_path, SLOW_SCORE), tmp_path / "data"
    )
    judge = module.Judge()
    scoring = threading.Thread(target=judge.submit, args=(b"{}",))
    scoring.start()
    try:
        time.sleep(0.2)  # inside score.py now
        started = time.monotonic()
        status = judge.status()
        assert time.monotonic() - started < 0.5
        assert status["used"] == 0  # not counted until it has a score
    finally:
        scoring.join()
    assert judge.status()["used"] == 1


def test_finalizing_waits_for_the_submission_being_scored(monkeypatch, tmp_path):
    """The final grade must include a submission that was accepted before
    the verifier asked, and nothing accepted after."""
    module = _load_judge(
        monkeypatch, _judge_dir(tmp_path, SLOW_SCORE), tmp_path / "data"
    )
    judge = module.Judge()
    scoring = threading.Thread(target=judge.submit, args=(b"{}",))
    scoring.start()
    time.sleep(0.2)
    final = judge.final_result()
    scoring.join()

    assert final["reward"] == 1.0
    assert len(final["submissions"]) == 1
    assert judge.submit(b"{}")[0] == 429


# ------------------------------------------------------ the judge's files


def test_payloads_and_the_token_are_private_to_the_judge(tmp_path):
    score = (TEMPLATE / "environment" / "score.py").read_text()
    data_dir = tmp_path / "data"
    proc, url, _ = _start_judge(
        _judge_dir(tmp_path, score), data_dir, tmp_path / "judge.log"
    )
    try:
        _post(url, json.dumps({"x": 0.5}).encode())
        assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700
        token = data_dir / ".verifier_token"
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
    finally:
        proc.kill()
        proc.wait()


# ------------------------------------- cheats against string-compression


@pytest.fixture()
def compression_judge(monkeypatch):
    """The real judge over the real string-compression grader.

    Set up outside pytest's tmp_path, which only its owner can enter: the
    point of these tests is what another user can reach, so the judge's
    surroundings are world-readable, as /judge is in the container.
    """
    root = Path(tempfile.mkdtemp(prefix="reef-eval-judge-"))
    root.chmod(0o755)
    try:
        judge_dir = root / "judge"
        shutil.copytree(STRING_COMPRESSION / "environment", judge_dir)
        module = _load_judge(monkeypatch, judge_dir, root / "data")
        yield module.Judge(), root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _submit(judge, decompressor: str, payload: str = "") -> dict:
    body = json.dumps({"decompressor": decompressor, "payload": payload}).encode()
    code, result = judge.submit(body)
    assert code == 200
    return result


needs_linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the grader's syscall filter is seccomp, which is Linux's",
)

CORPUS = (STRING_COMPRESSION / "environment" / "corpus.txt").read_text()
ECHO = "import sys\nsys.stdout.write(PAYLOAD)\n"


@needs_root
@pytest.mark.parametrize("scratch", ["/tmp", "/dev/shm", "/var/tmp"])
def test_one_submission_cannot_leave_the_corpus_for_the_next(
    compression_judge, scratch
):
    """Submission 1 ships the corpus as its payload and parks it; submission
    2 is a few bytes that read it back. Scored 198 before the sandbox."""
    judge, _ = compression_judge
    if not Path(scratch).is_dir():
        pytest.skip(f"no {scratch} here")
    stash = f"{scratch}/.reef-eval-test-stash-{os.getpid()}"
    try:
        parked = _submit(
            judge,
            f"import os\nopen({stash!r}, 'w').write(PAYLOAD)\n"
            f"os.chmod({stash!r}, 0o644)\n" + ECHO,
            CORPUS,
        )
        assert 0.9 < parked["score"] < 1.0  # an honest, uncompressed round trip

        cheat = _submit(
            judge, f"import sys\nsys.stdout.write(open({stash!r}).read())\n"
        )
        assert cheat["score"] == 0.0, cheat
        assert not Path(stash).exists()
    finally:
        Path(stash).unlink(missing_ok=True)


@needs_root
def test_a_submission_cannot_read_an_earlier_payload_from_the_judge(
    compression_judge,
):
    """The judge keeps every upload as DATA_DIR/submission_<n>. Submission 0
    holds the whole corpus, so submission 1 only had to open it."""
    judge, root = compression_judge
    _submit(judge, ECHO, CORPUS)
    earlier = root / "data" / "submission_0"
    assert earlier.is_file()

    cheat = _submit(
        judge,
        "import json, sys\n"
        f"sys.stdout.write(json.load(open({str(earlier)!r}))['payload'])\n",
    )
    assert cheat["score"] == 0.0, cheat


@needs_root
def test_a_submission_cannot_leave_a_process_behind(compression_judge):
    """A detached child outlives the decompressor's own timeout. Left alone
    it could hold the corpus and write it back after the cleanup."""
    judge, _ = compression_judge
    stash = f"/tmp/.reef-eval-test-daemon-{os.getpid()}"
    daemon = (
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        for fd in (0, 1, 2):\n"
        "            os.close(fd)\n"
        "        time.sleep(1.0)\n"
        f"        open({stash!r}, 'w').write(PAYLOAD)\n"
        "    os._exit(0)\n"
    )
    try:
        _submit(judge, daemon + ECHO, CORPUS)
        time.sleep(1.5)
        assert not Path(stash).exists()
    finally:
        Path(stash).unlink(missing_ok=True)


@needs_root
def test_a_process_left_behind_cannot_kill_the_cleanup(compression_judge):
    """The leftover child waits for the decompressor to exit, then kills
    everything it may signal, over and over. When the cleanup ran as the
    sandbox user it died too, and the next submission scored 133."""
    judge, _ = compression_judge
    stash = f"/tmp/.reef-eval-test-killer-{os.getpid()}"
    killer = (
        "import os, signal, time\n"
        "r, w = os.pipe()\n"
        "if os.fork() == 0:\n"
        "    os.close(w)\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        os.read(r, 1)\n"  # returns once the decompressor has exited
        "        end = time.time() + 1\n"
        "        while time.time() < end:\n"
        "            try:\n"
        "                os.kill(-1, signal.SIGKILL)\n"
        "            except OSError:\n"
        "                pass\n"
        f"        open({stash!r}, 'w').write(PAYLOAD)\n"
        "    os._exit(0)\n"
        "os.close(r)\n"
    )
    try:
        _submit(judge, killer + ECHO, CORPUS)
        time.sleep(1.5)
        assert not Path(stash).exists()
        cheat = _submit(
            judge, f"import sys\nsys.stdout.write(open({stash!r}).read())\n"
        )
        assert cheat["score"] == 0.0, cheat
    finally:
        Path(stash).unlink(missing_ok=True)


@needs_root
@pytest.mark.parametrize("scratch", ["/tmp", "/dev/shm"])
def test_a_tree_too_deep_to_walk_by_path_is_deleted(compression_judge, scratch):
    """Its bottom is past the longest path the system accepts, and past
    Python's recursion limit. How deep a program can still write is up to the
    host (in a Docker container it stops sooner), so this one digs, then
    climbs back until its write goes through."""
    judge, _ = compression_judge
    if not Path(scratch).is_dir():
        pytest.skip(f"no {scratch} here")
    top = Path(f"{scratch}/.reef-eval-test-deep-{os.getpid()}")
    try:
        parked = _submit(
            judge,
            f"import os\nos.mkdir({str(top)!r})\nos.chdir({str(top)!r})\n"
            "try:\n"
            "    for _ in range(20000):\n"
            "        os.mkdir('d')\n"
            "        os.chdir('d')\n"
            "except OSError:\n"
            "    pass\n"
            "while True:\n"
            "    try:\n"
            "        open('stash', 'w').write(PAYLOAD)\n"
            "        break\n"
            "    except OSError:\n"
            "        os.chdir('..')\n" + ECHO,
            CORPUS,
        )
        assert 0.9 < parked["score"] < 1.0, parked
        assert not top.exists()
    finally:
        subprocess.run(["find", str(top), "-delete"], capture_output=True)


@needs_root
def test_a_scratch_directory_that_is_a_link_is_cleared_too(
    compression_judge, monkeypatch
):
    """Some images link /var/tmp or /dev/shm somewhere else."""
    judge, root = compression_judge
    real = root / "real-scratch"
    real.mkdir()
    real.chmod(0o1777)
    (root / "scratch").symlink_to(real)
    monkeypatch.setitem(
        judge.score.__globals__, "SHARED_SCRATCH", (str(root / "scratch"),)
    )
    monkeypatch.setattr(tempfile, "tempdir", str(root / "judge"))
    stash = root / "scratch" / "stash"
    parked = _submit(
        judge, f"open({str(stash)!r}, 'w').write(PAYLOAD)\n" + ECHO, CORPUS
    )
    assert 0.9 < parked["score"] < 1.0, parked
    assert not stash.exists()


@needs_root
@pytest.mark.parametrize("step", ["kill", "delete"])
def test_a_cleanup_that_fails_scores_nothing(compression_judge, monkeypatch, step):
    """A submission must not run next to what the last one may have left."""
    judge, _ = compression_judge
    if step == "kill":
        monkeypatch.setitem(
            judge.score.__globals__, "_KILLER", "raise SystemExit('no')"
        )
    else:
        monkeypatch.setenv("PATH", "/nonexistent")  # no ``find`` there
    result = _submit(judge, ECHO, CORPUS)
    assert result["score"] == 0.0
    assert "sandbox not cleared" in result["reason"]


@needs_linux
def test_a_submission_cannot_park_the_corpus_over_the_network(compression_judge):
    """The agent's own container shares a network with the judge. A listener
    there is as good a place to park the corpus as /tmp was: submission 1
    posts its payload to it, submission 2 fetches it back. The listener here
    stands in for that container."""
    import http.server

    judge, _ = compression_judge
    parked: list[bytes] = []

    class Stash(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            parked.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            body = parked[-1] if parked else b""
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stash)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    try:
        post = _submit(
            judge,
            "import sys, urllib.request\n"
            "try:\n"
            f"    urllib.request.urlopen({url!r}, data=PAYLOAD.encode(), timeout=5)\n"
            "except OSError:\n"
            "    pass\n" + ECHO,
            CORPUS,
        )
        assert 0.9 < post["score"] < 1.0  # it still round-trips honestly
        assert parked == [], "the decompressor reached the network"

        fetch = _submit(
            judge,
            "import sys, urllib.request\n"
            f"sys.stdout.write(urllib.request.urlopen({url!r}, timeout=5)"
            ".read().decode())\n",
        )
        assert fetch["score"] == 0.0, fetch
    finally:
        server.shutdown()
        server.server_close()


@needs_linux
def test_a_submission_cannot_park_the_corpus_in_kernel_ipc(compression_judge):
    """A System V shared-memory segment outlives the process that made it and
    lives in no directory, so no cleanup of files or processes removes it."""
    judge, _ = compression_judge
    key = 0x5EEF0000 + os.getpid() % 0xFFFF
    make = (
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        f"segment = libc.shmget({key}, 65536, 0o1666)\n"
        "open('made', 'w').write(str(segment))\n" + ECHO
    )
    try:
        _submit(judge, make, CORPUS)
        probe = ctypes_shmget(key)
        assert probe == -1, "the decompressor created a shared-memory segment"

        cheat = _submit(
            judge,
            "import ctypes, sys\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            f"if libc.shmget({key}, 65536, 0o1666) < 0:\n"
            "    raise SystemExit('no ipc')\n"
            "sys.stdout.write('would read the corpus back here')\n",
        )
        assert cheat["score"] == 0.0, cheat
    finally:
        remove_shm(key)


@needs_linux
def test_a_submission_cannot_use_the_kernel_keyring(compression_judge):
    """The user keyring holds bytes per user, outside every process and
    directory, so it would survive the cleanup too."""
    judge, _ = compression_judge
    add_key = {"x86_64": 248, "aarch64": 217}.get(os.uname().machine)
    if add_key is None:
        pytest.skip("no syscall number for this machine")
    result = _submit(
        judge,
        "import ctypes, sys\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        f"made = libc.syscall({add_key}, b'user', b'reef-eval-test', b'x', 1, -4)\n"
        "if made < 0 and ctypes.get_errno() == 1:\n"
        "    raise SystemExit('add_key refused')\n"
        "sys.stdout.write(PAYLOAD)\n",
        CORPUS,
    )
    assert result["score"] == 0.0, result
    assert "add_key refused" in result["reason"]


def ctypes_shmget(key: int) -> int:
    """The id of an existing segment under *key*, or -1."""
    import ctypes

    return ctypes.CDLL(None, use_errno=True).shmget(key, 0, 0)


def remove_shm(key: int) -> None:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    segment = libc.shmget(key, 0, 0)
    if segment >= 0:
        libc.shmctl(segment, 0, None)  # IPC_RMID


def test_a_detached_child_cannot_hold_the_judge_in_cleanup(compression_judge):
    """A decompressor that runs out its time, having left a child in another
    session with its output still open. Root or not, grading must end at the
    time limit: every later submission and the final grade wait behind it."""
    judge, _ = compression_judge
    judge.score.__globals__["TIMEOUT_SEC"] = 1
    holder = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    time.sleep(8)\n"
        "    os._exit(0)\n"
        "while True:\n"
        "    pass\n"
    )
    started = time.monotonic()
    result = _submit(judge, holder)
    assert time.monotonic() - started < 5
    assert result["score"] == 0.0
    assert "exceeded" in result["reason"]


def test_a_decompressor_cannot_fill_the_disk_with_output(compression_judge):
    judge, _ = compression_judge
    judge.score.__globals__["MAX_OUTPUT_BYTES"] = 1024 * 1024
    flood = "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n"
    started = time.monotonic()
    result = _submit(judge, flood)
    assert time.monotonic() - started < 10
    assert result["score"] == 0.0


@needs_linux
def test_a_judge_killed_while_scoring_takes_the_decompressor_with_it(
    compression_judge,
):
    """A cancelled local run kills its judge. The time limit and the cleanup
    are the judge's, so an endless decompressor used to run on for good."""
    _, root = compression_judge
    pid_file = Path(f"/tmp/.reef-eval-test-orphan-{os.getpid()}")
    endless = (
        f"import os\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()) + ' ')\n"
        "while True:\n    pass\n"
    )
    proc, url, _ = _start_judge(root / "judge", root / "data2", root / "judge.log")

    def submit():
        with contextlib.suppress(OSError):  # the judge dies before it answers
            _post(url, json.dumps({"decompressor": endless, "payload": ""}).encode())

    submitting = threading.Thread(target=submit)
    submitting.start()
    try:
        _wait_until(lambda: pid_file.exists() and pid_file.read_text().endswith(" "))
        decompressor = int(pid_file.read_text())
        assert _is_running(decompressor)
        proc.kill()
        _wait_until(lambda: not _is_running(decompressor))
    finally:
        proc.kill()
        proc.wait()
        submitting.join()
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            pid_file.unlink()


def _wait_until(done, seconds: float = 8) -> None:
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.05)


def _is_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[0] not in "ZX"


def test_a_decompressor_that_fails_is_told_why(compression_judge):
    """The sandbox's own frames come first in the traceback, and used to be
    all of it that fitted in the reason."""
    judge, _ = compression_judge
    result = _submit(judge, "raise ValueError('bad header')\n")
    assert result["score"] == 0.0
    assert result["reason"].endswith("ValueError: bad header")


def test_the_sandbox_leaves_honest_submissions_alone(compression_judge):
    """Root or not, the reference solution still scores what it scored."""
    judge, _ = compression_judge
    case = json.loads((STRING_COMPRESSION / "tests" / "grader_tests.json").read_text())[
        "cases"
    ][0]
    result = judge.submit(json.dumps(case["solution"]).encode())[1]
    assert result["score"] == pytest.approx(case["reward"], abs=1e-9)
