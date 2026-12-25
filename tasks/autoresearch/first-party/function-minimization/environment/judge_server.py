"""The judge: one scoring implementation, a submission budget, two ports.

Generic: task authors never edit this file. It loads the scoring from the
files next to it:

- ``score.py``: ``grade(path) -> {"reward": float, "reason": str}``,
  run on every submission (the session score the agent sees);
- ``final.py``: optional, same signature, run once on the best
  submission when the verifier asks for the final result. This is where
  hidden tests live: the file ships only in the judge image, and querying
  it costs the whole session (see /final below).
- ``judge_config.json``: ``{"max_submissions": int|null,
  "min_interval_sec": float, "max_submission_bytes": int}``. The
  submission budget is the task's anti-probing dial: generous for public
  metrics, tight where feedback would leak information.
  ``max_submission_bytes`` (default 64 MiB) bounds one upload, which the
  judge otherwise reads into memory whole.

Two ports, two capability levels:

Agent port (``PORT``, default 8082), the URL handed to the agent as
``$JUDGE_URL``:

- ``POST /submit``: body = the raw solution file. Scores it, appends to
  the submission log, returns ``{"n", "score", "reason", "best", "remaining"}``.
  Over budget or too soon returns 429; a body over ``max_submission_bytes``
  returns 413, one without a valid ``Content-Length`` returns 411, and one
  that ends before its declared length returns 400, none of them counting
  as a submission.
- ``GET /status``: ``{"used", "remaining", "best"}``.
- ``GET /final``: 403. Finalization is a verifier-only capability; the
  agent cannot trigger or observe hidden evaluation.
- ``GET /health``: liveness.

Verifier port (``VERIFIER_PORT``, default ``PORT + 1``), meant for the
verifier. In containers the agent can reach it too, so nothing it serves
in the clear is secret (see the sealed final grade below); locally the
token is hidden by the filesystem:

- ``GET /final``: ``{"reward", "reason", "best_n", "submissions"}``,
  the final judgment (final.py on the best submission if present, else the
  best session score) plus the full submission log. Finalizing is
  terminal: the first call locks the session, the result is computed
  once and cached (safe for the verifier to retry), and every later
  /submit is refused. Requires ``Authorization: Bearer <token>``.
- ``GET /token``: returns the verifier token (so the verifier can
  fetch it without filesystem access).
- ``GET /health``: liveness.

The token is generated at startup with ``secrets.token_hex(32)`` and
written to ``{DATA_DIR}/.verifier_token``, a file inside the judge's own
filesystem/container, never in the agent's environment. ``DATA_DIR`` is
readable by the judge's own user only: it also holds every submitted
payload, and a ``score.py`` that runs submitted code as another user must
not be handing it the earlier submissions. The local executor
reads it from there; the container verifier fetches it via ``GET /token``
on the verifier port. The agent can reach that port as well (the network
allows a host, not a port), which is why the final grade is sealed.

The final result is signed. The verifier that fetches it runs in the
agent's container, where a process the agent left behind can rewrite
whatever the verifier writes down, so the files there prove nothing by
themselves. When ``JUDGE_SIGNING_KEY`` is set (reef-eval makes a key for
each episode and gives it to this container alone), ``/final`` adds a
``signature``: an HMAC-SHA256 over the rest of the result. The host
recomputes it, so a result that was edited, invented, or copied from any
other episode is refused instead of recorded.

With a key the final grade is also sealed. The agent can reach the
verifier port (the network allows a host, not a port), so whatever
``/final`` says in the clear, the agent can read. The reply therefore
carries the best *session* score, which ``/status`` already shows, as its
``reward``, and the real final grade (``final.py`` on the best submission)
encrypted under the key in ``sealed``. An agent that finalizes early ends
its own session and learns nothing it did not know.

Environment: ``PORT`` (default 8082), ``VERIFIER_PORT`` (default
``PORT + 1``), ``JUDGE_DIR`` (where score.py etc. live; defaults to this
file's directory), ``DATA_DIR`` (payload storage, default ``/judge/data``),
``JUDGE_SIGNING_KEY`` (optional, see above).
"""

import contextlib
import hashlib
import hmac
import importlib.util
import json
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

JUDGE_DIR = Path(os.environ.get("JUDGE_DIR", Path(__file__).parent))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/judge/data"))
PORT = int(os.environ.get("PORT", "8082"))
VERIFIER_PORT = int(os.environ.get("VERIFIER_PORT", str(PORT + 1)))
VERIFIER_TOKEN = secrets.token_hex(32)
DEFAULT_MAX_SUBMISSION_BYTES = 64 * 1024 * 1024
# How long a refused upload is still read (and thrown away): in all, and
# while nothing arrives.
LINGER_SEC = 30
LINGER_IDLE_SEC = 5
# Taken out of the environment at once: score.py may start processes, and
# they have no business inheriting it.
SIGNING_KEY = os.environ.pop("JUDGE_SIGNING_KEY", "")


SEAL_BLOCK = 1024


def seal(secret: dict, key: str, nonce: bytes) -> str:
    """Encrypt *secret* under *key*, as hex: the JSON text XORed with a
    keystream of HMAC-SHA256 blocks over the nonce and a counter. The
    signature over the whole result is what authenticates it."""
    text = json.dumps(secret, sort_keys=True, separators=(",", ":")).encode()
    # Padded with spaces to a whole number of blocks, so the length of what
    # is sealed says nothing about the grade inside (a 0.0 is shorter than a
    # 17-digit float). JSON ignores the trailing spaces when it is opened.
    text = text.ljust(-(-len(text) // SEAL_BLOCK) * SEAL_BLOCK)
    stream_key = hmac.new(key.encode(), b"seal", hashlib.sha256).digest()
    stream = b""
    counter = 0
    while len(stream) < len(text):
        block = nonce + counter.to_bytes(8, "big")
        stream += hmac.new(stream_key, block, hashlib.sha256).digest()
        counter += 1
    return bytes(a ^ b for a, b in zip(text, stream, strict=False)).hex()


def sign(result: dict, key: str) -> str:
    """The HMAC-SHA256 of *result* (without any ``signature`` field) under
    *key*, as hex. The host computes the same over what it reads back."""
    body = {k: v for k, v in result.items() if k != "signature"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hmac.new(key.encode(), canonical.encode(), hashlib.sha256).hexdigest()


def _load(name: str):
    path = JUDGE_DIR / name
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade


def _config() -> dict:
    path = JUDGE_DIR / "judge_config.json"
    return json.loads(path.read_text()) if path.is_file() else {}


class Judge:
    def __init__(self):
        self.score = _load("score.py")
        self.final = _load("final.py")
        config = _config()
        self.max_submissions = config.get("max_submissions")
        self.min_interval_sec = float(config.get("min_interval_sec", 0))
        self.max_submission_bytes = int(
            config.get("max_submission_bytes", DEFAULT_MAX_SUBMISSION_BYTES)
        )
        self.t0 = time.monotonic()
        self.log: list[dict] = []
        self.finalized: dict | None = None
        # Two locks. ``scoring`` admits one submission (or the finalization)
        # at a time, for as long as its scoring takes. ``lock`` guards the
        # log and is only ever held briefly, so /status answers while a slow
        # score.py is still running.
        self.scoring = threading.Lock()
        self.lock = threading.Lock()
        _private_dir(DATA_DIR)

    def _refusal(self, now: float) -> tuple[int, dict] | None:
        """Why a submission arriving at *now* is refused, if it is.
        Call with ``lock`` held."""
        if self.finalized is not None:
            return 429, {"error": "session finalized, no more submissions"}
        if self.max_submissions is not None and len(self.log) >= int(
            self.max_submissions
        ):
            return 429, {"error": "submission limit reached", "used": len(self.log)}
        if self.log and now - self.log[-1]["t"] < self.min_interval_sec:
            wait = self.min_interval_sec - (now - self.log[-1]["t"])
            return 429, {"error": "too soon", "retry_after_sec": round(wait, 1)}
        return None

    def submit(self, body: bytes) -> tuple[int, dict]:
        with self.scoring:
            now = time.monotonic() - self.t0
            with self.lock:
                refusal = self._refusal(now)
                if refusal is not None:
                    return refusal
                n = len(self.log)

            payload = DATA_DIR / f"submission_{n}"
            payload.write_bytes(body)
            try:
                result = self.score(payload)
                score, reason = float(result["reward"]), result.get("reason", "")
            except Exception as e:  # a broken submission scores 0, loudly
                score, reason = 0.0, f"scoring failed: {e!r}"

            with self.lock:
                self.log.append(
                    {"n": n, "t": round(now, 3), "score": score, "reason": reason}
                )
                best = max(entry["score"] for entry in self.log)
                remaining = (
                    None
                    if self.max_submissions is None
                    else int(self.max_submissions) - len(self.log)
                )
            return 200, {
                "n": n,
                "score": score,
                "reason": reason,
                "best": best,
                "remaining": remaining,
            }

    def status(self) -> dict:
        with self.lock:
            return {
                "used": len(self.log),
                "remaining": (
                    None
                    if self.max_submissions is None
                    else int(self.max_submissions) - len(self.log)
                ),
                "best": max((e["score"] for e in self.log), default=None),
            }

    def final_result(self) -> dict:
        # Waits for a submission still being scored, then closes the session:
        # every later /submit finds ``finalized`` set and is refused.
        with self.scoring:
            with self.lock:
                if self.finalized is not None:
                    return self.finalized
            result = self._compute_final()
            if SIGNING_KEY:
                # The final grade leaves here sealed. In the clear goes only
                # what the agent can already see: its best session score.
                nonce = secrets.token_bytes(16)
                final = {"reward": result["reward"], "reason": result["reason"]}
                result["sealed"] = seal(final, SIGNING_KEY, nonce)
                result["nonce"] = nonce.hex()
                best = max((e["score"] for e in self.log), default=0.0)
                result["reward"] = best
                result["reason"] = "best session score; the final grade is sealed"
                result["signature"] = sign(result, SIGNING_KEY)
            with self.lock:
                self.finalized = result
            return result

    def _compute_final(self) -> dict:
        if not self.log:
            return {
                "reward": 0.0,
                "reason": "no submissions",
                "best_n": None,
                "submissions": [],
            }
        best = max(self.log, key=lambda e: (e["score"], -e["n"]))
        if self.final is not None:
            payload = DATA_DIR / f"submission_{best['n']}"
            try:
                result = self.final(payload)
                reward, reason = float(result["reward"]), result.get("reason", "")
            except Exception as e:
                reward, reason = 0.0, f"final scoring failed: {e!r}"
        else:
            reward, reason = best["score"], best["reason"] or "best submission"
        return {
            "reward": reward,
            "reason": reason,
            "best_n": best["n"],
            "submissions": list(self.log),
        }


def _private_dir(path: Path) -> None:
    """Create *path* for the judge's own user only (see the module docstring)."""
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)


def _write_private(path: Path, text: str) -> None:
    """Write *text* to a file no other user can read, from its first byte."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    path.chmod(0o600)  # an existing file keeps its old mode through O_CREAT


judge = Judge()

_write_private(DATA_DIR / ".verifier_token", VERIFIER_TOKEN)


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, payload: dict, headers: dict | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    @property
    def _is_verifier(self) -> bool:
        return getattr(self.server, "is_verifier", False)

    def _check_token(self) -> bool:
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {VERIFIER_TOKEN}"

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {"ok": True})
        elif self._is_verifier and self.path == "/token":
            self._reply(200, {"token": VERIFIER_TOKEN})
        elif self.path == "/status":
            self._reply(200, judge.status())
        elif self.path == "/final":
            if not self._is_verifier:
                self._reply(403, {"error": "finalization is verifier-only"})
                return
            if not self._check_token():
                self._reply(403, {"error": "invalid verifier token"})
                return
            self._reply(200, judge.final_result())
        else:
            self._reply(404, {"error": "unknown path"})

    def do_POST(self):
        if self.path != "/submit":
            self._refuse(404, {"error": "unknown path"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if length < 0:
                raise ValueError(length)
        except ValueError:
            self._refuse(411, {"error": "a valid Content-Length is required"})
            return
        if length > judge.max_submission_bytes:
            self._refuse(
                413,
                {
                    "error": "submission too large",
                    "max_submission_bytes": judge.max_submission_bytes,
                },
            )
            return
        body = self.rfile.read(length)
        if len(body) < length:
            self._refuse(400, {"error": "the upload was cut short"})
            return
        code, payload = judge.submit(body)
        self._reply(code, payload)

    def _refuse(self, code: int, payload: dict) -> None:
        """Reply to a request whose body was not read, and drop the connection.

        The rest of the body is read and thrown away first. Closing a socket
        with unread data in it resets the connection, and a client still
        sending would then see a broken pipe in place of the reason.
        """
        self.close_connection = True
        with contextlib.suppress(OSError):  # the client has gone away
            self._reply(code, payload, {"Connection": "close"})
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(LINGER_IDLE_SEC)
            deadline = time.monotonic() + LINGER_SEC
            while time.monotonic() < deadline and self.rfile.read1(65536):
                pass

    def log_message(self, *args):
        pass  # keep container logs quiet


if __name__ == "__main__":
    agent_server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    agent_server.is_verifier = False
    verifier_server = ThreadingHTTPServer(("0.0.0.0", VERIFIER_PORT), Handler)
    verifier_server.is_verifier = True
    threading.Thread(target=agent_server.serve_forever, daemon=True).start()
    verifier_server.serve_forever()
