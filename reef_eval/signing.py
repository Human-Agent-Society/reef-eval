"""Checking that a final result really came from the judge.

The verifier that asks the judge for the final result runs in the agent's
container. A process the agent left running there can rewrite anything the
verifier writes, so a reward read from that container is the agent's word,
not the judge's. In a container test, a submission the judge scored 0.5 was
recorded as 1.0 this way.

So the judge signs its result. For every episode reef-eval makes a new key
and hands it to that episode's judge container, and to nothing else
(:func:`judge_overlay`). The judge returns its final result with an HMAC
over it, the verifier saves that reply as it came, and :func:`read_final`
recomputes the HMAC here. An edited or invented result fails the check, and
so does a genuine one from any other episode or task, whose key was another.

The final grade itself travels sealed (encrypted under the same key). The
agent can reach the judge's verifier port, so anything the judge says there
in the clear the agent can read; what it says in the clear is the best
session score, which the agent sees after every submission anyway.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import secrets
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from reef_eval.trialfiles import UnreadableFile, read_regular_file

logger = logging.getLogger("reef-eval")

KEY_VARIABLE = "JUDGE_SIGNING_KEY"
"""The environment variable the judge (``judge_server.py``) takes its key from."""

FINAL_FILE = "judge_final.json"
"""The judge's reply, saved whole by the verifier in its log directory."""

MAX_FINAL_BYTES = 64 * 1024 * 1024
"""More than any real result needs. The file is the agent's container's to
write, so its size is not taken on trust either."""


class UntrustedResult(Exception):
    """The result on disk cannot be shown to be the judge's."""


def new_key() -> str:
    """A signing key for one episode."""
    return secrets.token_hex(32)


@contextlib.contextmanager
def judge_overlay(key: str) -> Iterator[Path]:
    """A Compose file that gives *key* to the ``judge`` service alone.

    Compose merges it over the task's own file. It holds the key, so only
    this user can read it, and it is gone when the episode is.
    """
    services = {"judge": {"environment": {KEY_VARIABLE: key}}}
    with tempfile.TemporaryDirectory(prefix="reef-eval-judge-") as private:
        overlay = Path(private) / "judge-key.json"
        overlay.write_text(json.dumps({"services": services}))
        yield overlay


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


def is_signed_task(task_dir: Path) -> bool:
    """Whether the task's judge signs its result when given a key, so that an
    unsigned result from it is a refusal and not merely an older task."""
    import yaml  # Harbor's dependency, and only its executor asks

    environment = task_dir / "environment"
    try:
        judge = (environment / "judge_server.py").read_text()
        compose = (environment / "docker-compose.yaml").read_text()
    except OSError:
        return False
    if KEY_VARIABLE not in judge:
        return False
    try:
        named = "judge" in yaml.safe_load(compose)["services"]
    except (yaml.YAMLError, KeyError, TypeError):
        named = False
    if not named:
        logger.warning(
            "%s has a judge that can sign its result, but no Compose service "
            "named 'judge' to give the key to, so its reward is taken as the "
            "agent's container reports it",
            task_dir,
        )
    return named


def read_final(verifier_dir: Path, key: str) -> dict[str, Any]:
    """The judge's final result from *verifier_dir*, once it checks out.

    *key* is the one this episode's judge was given. Raises
    :class:`UntrustedResult` when the file is missing or unreadable, the
    signature is absent or wrong, or the result lacks what a final result
    has.

    The file comes from the agent's container, so nothing about it is
    assumed: whatever it holds, the outcome is a result or this one
    exception.
    """
    try:
        result = json.loads(
            read_regular_file(verifier_dir / FINAL_FILE, limit=MAX_FINAL_BYTES)
        )
    except UnreadableFile as error:
        raise UntrustedResult(str(error)) from error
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
    # in the file is whatever the agent's container put there (a lone
    # surrogate, say, which has no encoding of its own).
    if not hmac.compare_digest(signature.encode(errors="replace"), expected.encode()):
        raise UntrustedResult("the signature does not match the result")

    # Signed from here on, so these are the judge's own words. They are
    # still checked: a judge of another vintage could sign something else.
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
