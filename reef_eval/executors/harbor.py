"""The Harbor executor: the benchmark run (containers, judge sidecar,
verifier). Harbor itself is imported lazily, so the rest of reef-eval works
without it."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from reef_eval import signing, trialfiles
from reef_eval.executors.base import SetupError
from reef_eval.submissions import load_trace
from reef_eval.types import EpisodeResult, EpisodeSpec, TracePoint

logger = logging.getLogger("reef-eval")

STATE_TARGET = "/reef_eval/state"
"""Where a stream's state directory appears inside the agent's container."""


def apply_state_mount(
    agent: dict[str, Any], overrides: dict[str, Any], state_dir: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add a stream's state directory to Harbor trial config.

    Mounts *state_dir* into the agent's container at :data:`STATE_TARGET`
    and sets ``$REEF_EVAL_STATE_DIR`` both at container startup and through the
    agent adapter. Existing mounts and env entries are preserved.
    """
    mount = {"type": "bind", "source": state_dir, "target": STATE_TARGET}
    env_cfg = dict(overrides.get("environment") or {})
    env_cfg["mounts"] = [*(env_cfg.get("mounts") or []), mount]
    env_cfg["env"] = {"REEF_EVAL_STATE_DIR": STATE_TARGET, **(env_cfg.get("env") or {})}
    agent = dict(agent)
    agent["env"] = {"REEF_EVAL_STATE_DIR": STATE_TARGET, **agent.get("env", {})}
    return agent, {**overrides, "environment": env_cfg}


class HarborExecutor:
    """Runs episodes as Harbor trials.

    ``trials_dir`` is where Harbor writes trial directories (one per episode);
    each stored row's ``uri`` points into it. ``agent`` dicts use Harbor's
    ``AgentConfig`` field names verbatim; ``spec.overrides`` maps onto
    ``TrialConfig`` fields (e.g. ``{"verifier": {"disable": True}}`` or
    ``{"timeout_multiplier": 2.0}``).
    """

    def __init__(self, trials_dir: Path | str):
        self.trials_dir = Path(trials_dir)

    async def execute(self, spec: EpisodeSpec) -> EpisodeResult:
        # Lazy import: Harbor's dependency tree is heavy and optional.
        from harbor.models.trial.config import TaskConfig, TrialConfig
        from harbor.trial.trial import Trial

        missing = _unset_compose_vars(Path(spec.task))
        if missing:
            # Raised, not recorded: a row would be skipped on every later run,
            # including the one made after setting the variables.
            raise SetupError(
                f"{spec.task} needs {', '.join(missing)}, which nothing "
                "provides. Its docker-compose.yaml builds mount paths from "
                "them, and Compose reads an unset variable as an empty "
                "string, so the task would run and score 0 with nothing to "
                "show for it. Set them in the environment or in an .env "
                "beside the compose file, then run again; the benchmark's "
                "README says which, and for frontier-cs `python fetch.py "
                "--problems <id>` does it for you."
            )

        task_field = (
            {"path": Path(spec.task)}
            if Path(spec.task).exists()
            else {"name": spec.task}
        )
        agent, overrides = dict(spec.agent), dict(spec.overrides)
        state_dir = overrides.pop("state_dir", None)
        if state_dir:
            Path(state_dir).mkdir(parents=True, exist_ok=True)
            agent, overrides = apply_state_mount(agent, overrides, str(state_dir))
        signed = _signs_results(Path(spec.task), overrides)
        key = signing.new_key()
        with signing.judge_overlay(key) as overlay:
            if signed:
                overrides = _add_compose_file(overrides, overlay)
            trial = await Trial.create(
                TrialConfig.model_validate(
                    {
                        "task": TaskConfig.model_validate(task_field).model_dump(),
                        "trials_dir": self.trials_dir,
                        "agent": agent,
                        **overrides,
                    }
                )
            )
            result = await trial.run()

        rewards = result.verifier_result.rewards if result.verifier_result else {}
        # Harbor creates each step before setup. A failed setup has a
        # step exception but no agent execution timing.
        steps = result.step_results or []
        failure = result.exception_info or next(
            (step.exception_info for step in steps if step.exception_info is not None),
            None,
        )
        error = failure.exception_message if failure is not None else None
        error_type = failure.exception_type if failure is not None else None
        trace: tuple[TracePoint, ...]
        if not signed:
            trace = tuple(load_trace(trial.paths.trial_dir))
        else:
            # The log on disk is not read at all here: it sits beside the
            # reward file, as rewritable as that is. The signed reply
            # carries the submissions too.
            rewards, trace, error, error_type = _trusted_outcome(
                trial.paths.trial_dir / "verifier",
                key,
                claimed=dict(rewards),
                error=error,
                error_type=error_type,
            )
        return EpisodeResult(
            rewards=dict(rewards),
            uri=result.trial_uri,
            trace=trace,
            error=error,
            error_type=error_type,
            agent_started=result.agent_execution is not None
            or any(step.agent_execution is not None for step in steps),
            usage=_harbor_usage(result.agent_result, len(trace)),
            agent_exit_code=_agent_exit_code(trial.paths.trial_dir),
        )


UNTRUSTED = "UntrustedResultError"
"""The ``error_type`` of an episode whose result could not be shown to be
the judge's."""


def _signs_results(task_dir: Path, overrides: dict[str, Any]) -> bool:
    """Whether this episode's result will come back signed.

    The judge has to know how to sign, and the key has to reach it, which is
    certain only where Compose runs on this machine: Harbor's own Docker
    backend. Results from any other are taken as Harbor reports them.
    """
    environment = overrides.get("environment") or {}
    local_docker = (
        environment.get("type") or "docker"
    ) == "docker" and not environment.get("import_path")
    return local_docker and signing.is_signed_task(task_dir)


def _add_compose_file(overrides: dict[str, Any], path: Path) -> dict[str, Any]:
    """*overrides* with one more Compose file for Harbor to merge over the
    task's own."""
    environment = dict(overrides.get("environment") or {})
    environment["extra_docker_compose"] = [
        *(environment.get("extra_docker_compose") or []),
        path,
    ]
    return {**overrides, "environment": environment}


def _trusted_outcome(
    verifier_dir: Path,
    key: str,
    *,
    claimed: dict[str, Any],
    error: str | None,
    error_type: str | None,
) -> tuple[dict[str, Any], tuple[TracePoint, ...], str | None, str | None]:
    """The episode's reward, trace and error, from the judge's signed result.

    *claimed* is the reward Harbor read from the agent's container, where a
    process the agent left running can rewrite it. It is never returned: the
    signed result replaces it, and without one there is no reward at all.
    """
    try:
        final = signing.read_final(verifier_dir, key)
    except signing.UntrustedResult as untrusted:
        if not claimed:
            # Nothing was graded: the trial failed first, which is its own
            # error, or the verifier was turned off, which is none at all.
            return {}, (), error, error_type
        logger.warning(
            "refusing the reward in %s: %s (the container reported %s)",
            verifier_dir,
            untrusted,
            claimed,
        )
        refusal = (
            f"the reward could not be verified as the judge's: {untrusted}. "
            f"The agent's container reported {claimed}."
        )
        return {}, (), refusal, UNTRUSTED
    trace = tuple(
        TracePoint(t=float(entry["t"]), score=float(entry["score"]))
        for entry in final.get("submissions", [])
        if isinstance(entry, dict) and "t" in entry and "score" in entry
    )
    return {"reward": float(final["reward"])}, trace, error, error_type


def _unset_compose_vars(task_dir: Path) -> list[str]:
    """Compose variables the task needs that nothing is going to supply.

    Harbor fills in its own set and the rest have to come from the
    environment. An unset one is not an error to Compose: it substitutes an
    empty string, the mount quietly points somewhere else, and the run ends
    at a score of 0 that reads like the agent's fault.
    """
    compose = task_dir / "environment" / "docker-compose.yaml"
    if not compose.is_file():
        return []
    try:
        from harbor.environments.docker.compose_env import ComposeInfraEnvVars

        provided = {name.upper() for name in ComposeInfraEnvVars.model_fields}
    except ImportError:  # pragma: no cover - harbor is optional
        provided = set()
    provided |= set(os.environ) | _dotenv_names(compose.parent)
    # Compose reads "$$" as a literal "$". Match it first, so "$${NAME}" names
    # no variable; the empty match it leaves is dropped. "${NAME}" and the
    # required forms "${NAME?err}" and "${NAME:?err}" need NAME. The "-", ":-",
    # "+" and ":+" forms give a value when NAME is unset.
    referenced = set(
        re.findall(r"\$\$|\$\{([A-Z_][A-Z0-9_]*)(?:\}|:?\?)", compose.read_text())
    ) - {""}
    return sorted(referenced - provided)


def _dotenv_names(environment_dir: Path) -> set[str]:
    """Names an ``.env`` beside the compose file defines.

    Harbor points Compose at this directory, and Compose reads a ``.env``
    there, so a variable set in one is as good as an exported one and the
    check has to look in the same places Compose does.
    """
    dotenv = environment_dir / ".env"
    if not dotenv.is_file():
        return set()
    names = set()
    for line in dotenv.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            names.add(line.split("=", 1)[0].strip())
    return names


def _agent_exit_code(trial_dir: Path) -> int | None:
    """The agent's exit status, when Harbor recorded a non-zero one.

    Harbor writes ``agent/exit-code.txt`` only on a non-zero exit, and its
    trial result carries no other sign of it, so an agent that died leaves a
    perfectly ordinary row unless this is read back.
    """
    path = trial_dir / "agent" / "exit-code.txt"
    try:
        # The agent's own directory: see trialfiles. A real code is a few bytes.
        return int(trialfiles.read_text(path, limit=64).strip())
    except (OSError, ValueError):
        return None


def _harbor_usage(agent_result: Any, n_submissions: int) -> dict[str, float]:
    """Pull the harness's own token accounting off Harbor's AgentContext.

    These numbers come from each adapter parsing its harness's usage report
    (claude-code, codex, or qwen trajectories), so they are the counts the
    harness reported for itself. Absent fields are omitted.
    """
    usage: dict[str, float] = {"n_submissions": float(n_submissions)}
    if agent_result is None:
        return usage
    fields = {
        "n_input_tokens": "n_input_tokens",
        "n_output_tokens": "n_output_tokens",
        "n_cache_tokens": "n_cache_tokens",
    }
    for out_key, attr in fields.items():
        value = getattr(agent_result, attr, None)
        if value:
            usage[out_key] = float(value)
    tok = usage.get("n_input_tokens", 0) + usage.get("n_output_tokens", 0)
    if tok:
        usage["n_total_tokens"] = tok
    return usage
