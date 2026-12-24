"""The local executor: the development run, with the task's real judge as a
local process and no containers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

from reef_eval import signing
from reef_eval.types import EpisodeResult, EpisodeSpec, TracePoint

logger = logging.getLogger("reef-eval")


class LocalExecutor:
    """Runs episodes on this machine against the task's real judge, no Docker.

    The contract is identical to the container run: the same
    ``judge_server.py`` that runs as a sidecar in containers is started as a
    local process, your command gets ``$JUDGE_URL`` (and ``$BUDGET_SEC``)
    and submits solutions to it, and the final result is the judge's
    grade. Being killed at the deadline is a normal ending.

    Fast and dependency-free, for the development loop. Local rows carry a
    ``local://`` uri because the judge ran on a machine the agent also
    controls; report container numbers. Works for any task following the
    template layout (``environment/judge_server.py`` and ``score.py``);
    image-based tasks (EdgeBench, FrontierCS) need containers.
    """

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    async def execute(self, spec: EpisodeSpec) -> EpisodeResult:
        task_dir = Path(spec.task)
        judge_dir = task_dir / "environment"
        if not (
            (judge_dir / "judge_server.py").is_file()
            and (judge_dir / "score.py").is_file()
        ):
            return EpisodeResult(
                rewards={},
                error=f"{spec.task} does not follow the template layout "
                "(environment/judge_server.py + score.py); run it in containers",
            )
        command = spec.agent.get("command")
        if not command:
            return EpisodeResult(
                rewards={},
                error='local runs need agent={"command": "..."} '
                "(the CLI flag is --command)",
            )

        budget = spec.agent.get("override_timeout_sec")
        if budget is None:
            config = tomllib.loads((task_dir / "task.toml").read_text())
            budget = config.get("agent", {}).get("timeout_sec", 600.0)

        state_env: dict[str, str] = {}
        state_dir = spec.overrides.get("state_dir")
        if state_dir:
            Path(state_dir).mkdir(parents=True, exist_ok=True)
            state_env["REEF_EVAL_STATE_DIR"] = str(state_dir)

        workdir = Path(tempfile.mkdtemp(prefix=f"{task_dir.name}-", dir=self.root))
        data_dir = workdir / "judge_data"
        judge_log = workdir / "judge.log"
        judge, judge_url, verifier_url = await asyncio.to_thread(
            _start_judge, judge_dir, data_dir, judge_log
        )
        try:
            returncode, stderr = await asyncio.to_thread(
                _run_command,
                command,
                {
                    **_environment(),
                    "JUDGE_URL": judge_url,
                    "BUDGET_SEC": str(budget),
                    **state_env,  # a stream's carried state, if any
                    # Budget signals (REEF_EVAL_MAX_TOKENS, ...) the command may pace on.
                    **spec.agent.get("env", {}),
                },
                float(budget),
            )
            error = None
            # None is the budget spent: a normal ending.
            if returncode not in (None, 0):
                error = f"agent command exited {returncode}: {stderr[-500:]}"

            token = (data_dir / ".verifier_token").read_text()
            final = await asyncio.to_thread(_get_json, f"{verifier_url}/final", token)
        finally:
            judge.kill()
            judge.wait()

        submissions = final.get("submissions", [])
        with (workdir / "submissions.jsonl").open("w") as f:
            for entry in submissions:
                f.write(json.dumps({"t": entry["t"], "score": entry["score"]}) + "\n")
        return EpisodeResult(
            rewards={"reward": float(final["reward"])},
            uri=f"local://{workdir}",
            trace=tuple(TracePoint(t=e["t"], score=e["score"]) for e in submissions),
            error=error,
            usage={"n_submissions": float(len(submissions))},
        )


_JUDGE_KEYS = {signing.KEY_VARIABLE, "JUDGE_SIGNING_KEY"}


def _environment() -> dict[str, str]:
    """This process's environment, for a process started on its behalf.

    Without the judge signing key, under either of its names. A Harbor
    episode in the same process puts that key in the environment for Compose
    to read, and a local agent command that inherited it could sign any
    result it liked for the container episodes that follow. A local judge
    that inherited it would sign and seal its reply, and this executor reads
    that reply directly: it would record the session score in place of the
    final grade.
    """
    return {k: v for k, v in os.environ.items() if k not in _JUDGE_KEYS}


def _run_command(
    command: str, env: dict[str, str], timeout_sec: float
) -> tuple[int | None, str]:
    """Run the agent's shell command; returns ``(exit code, stderr tail)``.

    The exit code is ``None`` when the budget ran out. The command gets its
    own process group, and the whole group is killed the moment the shell
    exits or the budget ends: killing only the shell would leave everything
    it started (a subshell, a pipeline, a backgrounded worker) running past
    the deadline.

    Output goes to files, not pipes. Waiting on a pipe means waiting for
    every process that inherited it, so a backgrounded worker would keep the
    run open after the shell had exited, and one that left the group could
    keep it open for good.

    What this cannot stop is a process that leaves the group on purpose
    (``setsid``): it is no longer findable from here, and it outlives the
    episode. Local runs are for development, where the command is yours;
    containers are what bound an agent that is not.
    """
    with tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(
            command,
            shell=True,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            exited = _wait_unreaped(proc, timeout_sec)
        finally:
            _kill_group(proc)
            proc.wait()  # the shell is dead or dying: reap it
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell() - 4096))
        # Whatever the command wrote, in whatever encoding: this is a
        # diagnostic, and failing to decode it must not cost the grade.
        tail = stderr.read().decode(errors="replace")
    return (proc.returncode if exited else None), tail


def _wait_unreaped(proc: subprocess.Popen, timeout_sec: float) -> bool:
    """Wait until *proc* exits or the timeout passes; True if it exited.

    Where the platform allows, the exit is observed without reaping the
    process, so its pid (which is also its group's id) still belongs to it
    when :func:`_kill_group` signals the group. Reaped first, the pid could
    be handed to an unrelated process in between.
    """
    if not hasattr(os, "waitid"):  # pragma: no cover - e.g. macOS before 3.13
        try:
            proc.wait(timeout=timeout_sec)
            return True
        except subprocess.TimeoutExpired:
            return False
    deadline = time.monotonic() + timeout_sec
    while True:
        if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.02, remaining))


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill *proc* and every process still in its group."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:  # pragma: no cover - Windows has no process groups to signal
        proc.kill()


def _start_judge(
    judge_dir: Path,
    data_dir: Path,
    log: Path,
    attempts: int = 3,
    *,
    signing_key: str | None = None,
) -> tuple[subprocess.Popen, str, str]:
    """Start the judge and wait for both its ports, retrying a lost race.

    Ports are chosen, released, and only then bound by the judge, so another
    process on the machine can take one in between. That shows up as the
    judge exiting on a bind error, which is worth retrying with fresh ports;
    any other startup failure is raised on the first attempt.
    """
    last: RuntimeError | None = None
    for attempt in range(attempts):
        port, verifier_port = _free_ports(2)
        with log.open("w") as stderr:
            judge = subprocess.Popen(
                [sys.executable, str(judge_dir / "judge_server.py")],
                env={
                    **_environment(),
                    "PORT": str(port),
                    "VERIFIER_PORT": str(verifier_port),
                    "JUDGE_DIR": str(judge_dir),
                    "DATA_DIR": str(data_dir),
                    # Only on request (the test suite): a local judge does
                    # not sign, since nothing here would check it.
                    **({"JUDGE_SIGNING_KEY": signing_key} if signing_key else {}),
                },
                stdout=subprocess.DEVNULL,
                stderr=stderr,
            )
        judge_url = f"http://127.0.0.1:{port}"
        verifier_url = f"http://127.0.0.1:{verifier_port}"
        try:
            _wait_healthy(judge_url, judge, log)
            _wait_healthy(verifier_url, judge, log)
            return judge, judge_url, verifier_url
        except RuntimeError as exc:
            judge.kill()
            judge.wait()
            last = exc
            if "address already in use" not in str(exc).lower():
                raise
            logger.warning("judge lost the port race, retry %d", attempt + 1)
    raise RuntimeError(f"judge could not get a free port in {attempts} tries") from last


def _free_ports(count: int) -> list[int]:
    """Pick *count* distinct free loopback ports.

    Every socket is held until all of them are bound, so no two ports can
    come back equal. Binding one at a time and releasing it can hand out the
    same port twice, and the judge needs its two ports to differ.
    """
    held: list[socket.socket] = []
    try:
        for _ in range(count):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            held.append(s)
        return [s.getsockname()[1] for s in held]
    finally:
        for s in held:
            s.close()


def _wait_healthy(
    judge_url: str,
    process: subprocess.Popen | None = None,
    log: Path | None = None,
    timeout_sec: float = 10.0,
) -> None:
    """Block until the judge answers /health.

    A judge that fails at startup would otherwise show up as ten seconds of
    silence, so *process* is polled for an early exit and *log* is quoted in
    either failure. Both are optional to keep the function usable on a server
    this process did not start.
    """

    def _tail() -> str:
        if log is None or not log.is_file():
            return "no judge log"
        text = log.read_text().strip()
        return text[-800:] if text else "judge log is empty"

    deadline = time.monotonic() + timeout_sec
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"judge exited with code {process.returncode} before serving "
                f"{judge_url}: {_tail()}"
            )
        try:
            with urllib.request.urlopen(f"{judge_url}/health", timeout=2):
                return
        except Exception as e:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"judge at {judge_url} never became healthy in "
                    f"{timeout_sec:g}s: {_tail()}"
                ) from e
            time.sleep(0.05)


def _get_json(url: str, token: str | None = None) -> dict:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())
