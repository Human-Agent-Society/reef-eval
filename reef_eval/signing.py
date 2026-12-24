"""Checking that a final result really came from the judge.

The verifier that asks the judge for the final result runs in the agent's
container. A process the agent left running there can rewrite anything the
verifier writes, so a reward read from that container is the agent's word,
not the judge's. In a container test, a submission the judge scored 0.5 was
recorded as 1.0 this way.

So the judge signs its result. reef-eval makes a key on the host and hands
it to the judge's container alone (Compose reads it from this process's
environment; nothing puts it in the agent's). The judge returns its final
result with an HMAC over it, the verifier saves that reply as it came, and
:func:`read_final` recomputes the HMAC here. An edited or invented result
fails the check, and so does one copied from an earlier episode, because
the signed result carries the time it was issued.

The final grade itself travels sealed (encrypted under the same key). The
agent can reach the judge's verifier port, so anything the judge says there
in the clear the agent can read; what it says in the clear is the best
session score, which the agent sees after every submission anyway.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import stat
from pathlib import Path
from typing import Any

KEY_VARIABLE = "REEF_EVAL_JUDGE_KEY"
"""The environment variable a task's docker-compose.yaml passes to its judge
as ``JUDGE_SIGNING_KEY``. A task whose compose file names it is a task
whose results are signed."""

FINAL_FILE = "judge_final.json"
"""The judge's reply, saved verbatim by the verifier in its log directory."""

MAX_FINAL_BYTES = 64 * 1024 * 1024
"""More than any real result needs. The file is the agent's container's to
write, so its size is not taken on trust either."""

CLOCK_SLACK_SEC = 5.0
"""How far the judge's clock may differ from this process's. They are the
same clock under Docker on Linux; a Docker Desktop VM can drift a little."""


class UntrustedResult(Exception):
    """The result on disk cannot be shown to be the judge's."""


def judge_key() -> str:
    """This process's signing key, created on first use.

    It lives in the environment because that is where Compose looks when it
    fills in a task's ``${REEF_EVAL_JUDGE_KEY}``. One you exported yourself
    is used as it is.
    """
    return os.environ.setdefault(KEY_VARIABLE, secrets.token_hex(32))


def sign(result: dict[str, Any], key: str) -> str:
    """The HMAC-SHA256 of *result*, leaving out any ``signature`` field, as
    hex. The judge (``judge_server.py``) computes the same."""
    body = {k: v for k, v in result.items() if k != "signature"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hmac.new(key.encode(), canonical.encode(), hashlib.sha256).hexdigest()


def unseal(sealed: str, key: str, nonce: bytes) -> dict[str, Any]:
    """Decrypt what the judge's ``seal`` produced. Raises ``ValueError`` on
    anything that is not a sealed JSON object."""
    data = bytes.fromhex(sealed)
    stream_key = hmac.new(key.encode(), b"seal", hashlib.sha256).digest()
    stream = b""
    counter = 0
    while len(stream) < len(data):
        block = nonce + counter.to_bytes(8, "big")
        stream += hmac.new(stream_key, block, hashlib.sha256).digest()
        counter += 1
    secret = json.loads(bytes(a ^ b for a, b in zip(data, stream, strict=False)))
    if not isinstance(secret, dict):
        raise ValueError("the sealed part is not an object")
    return secret


def judge_id(task_dir: Path) -> str:
    """Which judge a task's results must come from: the SHA-256 of its
    ``environment/score.py``, as the judge reports it in ``judge``."""
    return hashlib.sha256(
        (task_dir / "environment" / "score.py").read_bytes()
    ).hexdigest()


def is_signed_task(task_dir: Path) -> bool:
    """Whether the task hands its judge a signing key, so that an unsigned
    result from it is a refusal and not merely an older task."""
    compose = task_dir / "environment" / "docker-compose.yaml"
    try:
        return KEY_VARIABLE in compose.read_text()
    except OSError:
        return False


def _read_regular_file(path: Path) -> bytes:
    """The bytes of *path*, if it is an ordinary file of a sane size.

    The agent's container decides what is at this path. A symlink there
    would be followed on the host (to ``/dev/zero``, say, which never ends),
    and a FIFO would block the read for good, so neither is opened: the link
    is refused, and the file is opened without blocking and checked to be a
    regular file before a bounded read.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise UntrustedResult(f"{FINAL_FILE} is not a regular file")
        data = file.read(MAX_FINAL_BYTES + 1)
    if len(data) > MAX_FINAL_BYTES:
        raise UntrustedResult(f"{FINAL_FILE} is too large to be a result")
    return data


def read_final(
    verifier_dir: Path,
    key: str,
    started: float,
    ended: float,
    *,
    judge: str | None = None,
) -> dict[str, Any]:
    """The judge's final result from *verifier_dir*, once it checks out.

    *started* and *ended* bound the episode in wall-clock time, and *judge*
    is the :func:`judge_id` the result must name. Raises
    :class:`UntrustedResult` when the file is missing or unreadable, the
    signature is absent or wrong, the result was issued outside the episode
    or by another task's judge, or it lacks what a final result has.

    The file comes from the agent's container, so nothing about it is
    assumed: whatever it holds, the outcome is a result or this one
    exception.
    """
    try:
        result = json.loads(_read_regular_file(verifier_dir / FINAL_FILE))
    except OSError as error:
        raise UntrustedResult(f"no {FINAL_FILE} from the verifier") from error
    except (ValueError, RecursionError) as error:
        raise UntrustedResult(f"{FINAL_FILE} is not JSON") from error
    if not isinstance(result, dict):
        raise UntrustedResult(f"{FINAL_FILE} is not a result object")

    signature = result.get("signature")
    if not isinstance(signature, str):
        raise UntrustedResult("the result carries no signature")
    try:
        expected = sign(result, key)
    except (TypeError, ValueError, RecursionError) as error:
        raise UntrustedResult("the result cannot be signed as written") from error
    # As bytes: compare_digest refuses text that is not ASCII, and what is
    # in the file is whatever the agent's container put there.
    if not hmac.compare_digest(signature.encode(), expected.encode()):
        raise UntrustedResult("the signature does not match the result")

    # Signed from here on, so these are the judge's own words. They are
    # still checked: a judge of another vintage could sign something else.
    issued_at = result.get("issued_at")
    if not isinstance(issued_at, (int, float)) or isinstance(issued_at, bool):
        raise UntrustedResult("the signed result does not say when it was issued")
    if not started - CLOCK_SLACK_SEC <= issued_at <= ended + CLOCK_SLACK_SEC:
        raise UntrustedResult(
            "the signed result was not issued during this episode "
            "(a result replayed from another run)"
        )
    if judge is not None and result.get("judge") != judge:
        raise UntrustedResult(
            "the signed result is from another task's judge, not this task's"
        )
    if "sealed" in result:
        # The reward in the clear is only the best session score, which the
        # agent could see anyway. The final grade is the sealed one.
        try:
            final = unseal(result["sealed"], key, bytes.fromhex(result["nonce"]))
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            raise UntrustedResult("the sealed final grade cannot be read") from error
        result = {**result, "session_reward": result.get("reward"), **final}
    reward = result.get("reward")
    if not isinstance(reward, (int, float)) or isinstance(reward, bool):
        raise UntrustedResult("the signed result has no numeric reward")
    if not isinstance(result.get("submissions", []), list):
        raise UntrustedResult("the signed result's submissions are not a list")
    return result
