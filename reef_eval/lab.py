"""The Lab: reef-eval's one public surface.

A Lab is a directory. Inside it live the results database (``results.sqlite``)
and, when the Harbor executor is used, the Harbor trial directories
(``trials/``). Everything a Lab ever does is:

- ``run()``: execute one episode (a Harbor task under an agent), store the
  trusted reward plus the judge's submission log, and skip work that
  already has a stored result.
- ``df()``: everything as a pandas DataFrame; metrics are queries.

Persistence lives in the data: there is no daemon, and re-running a crashed
script resumes it because completed keys are skipped.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from reef_eval.budget import Budget
from reef_eval.executors import Executor, HarborExecutor
from reef_eval.targets import short_name
from reef_eval.types import EpisodeSpec, Row, Tags

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger("reef-eval")


class Lab:
    def __init__(
        self,
        root: Path | str,
        *,
        executor: Executor | None = None,
        concurrency: int = 4,
        retry_errors: bool = False,
    ):
        """``retry_errors`` runs an episode again when its stored row holds
        an error and no reward: something broke before anything was
        measured (an image that failed to build, a judge that never came
        up). By default such a row is a result like any other and is
        skipped. An episode that has a reward is never run again, error or
        not: being stopped at the deadline records an error too, and that
        is a normal ending. Neither is a failure recorded after the agent
        had started (the ``agent_started`` tag): the agent may be why nothing
        was scored, and one that spoils a bad result would get another
        attempt. :meth:`reef_eval.store.Store.delete_episode` still allows it.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

        from reef_eval.store import Store

        self.store = Store(self.root / "results.sqlite")
        self.executor: Executor = executor or HarborExecutor(self.root / "trials")
        self.retry_errors = retry_errors
        self._semaphore = asyncio.Semaphore(concurrency)
        # The episodes running now, by key: a concurrent identical call
        # awaits the first one's result instead of running it twice.
        self._inflight: dict[str, asyncio.Future[Row]] = {}
        self._warned_no_judge = False

    # ------------------------------------------------------------- episodes

    async def run(
        self,
        task: str,
        agent: dict[str, Any],
        *,
        tags: Tags | None = None,
        budget: Budget | dict[str, Any] | float | int | str | None = None,
        key: str | None = None,
        **overrides: Any,
    ) -> Row:
        """Run one episode and store its trusted result.

        ``key`` is the episode's stable ID; when omitted it is derived
        from (task, agent, tags, overrides), so identical calls are one
        episode. If the key already has a stored row, that row is
        returned and nothing runs.
        ``overrides`` pass through to the executor (for Harbor: TrialConfig
        fields such as ``verifier=...`` or ``timeout_multiplier=...``).

        ``budget`` bounds the run across any of three dimensions (time,
        submissions, tokens); see :class:`reef_eval.budget.Budget`.
        A bare number is hours. It sets the timeout, hands the agent
        ``REEF_EVAL_*`` budget-signal env vars, and tags the episode with its
        budget so runs group and pivot by it. What was actually spent comes
        back as ``used_*`` columns.
        """
        tags = dict(tags or {})
        agent = dict(agent)
        overrides = dict(overrides)
        budget = Budget.coerce(budget)
        if budget is not None and not budget.is_empty:
            self._warn_if_no_judge(task, budget)
            tags = {**budget.to_tags(), **tags}
            if budget.timeout_sec() is not None:
                agent.setdefault("override_timeout_sec", budget.timeout_sec())
            env = budget.to_env()
            if env:
                agent["env"] = {**env, **agent.get("env", {})}  # local + exec delivery
                env_cfg = dict(overrides.get("environment") or {})
                env_cfg["env"] = {
                    **env,
                    **(env_cfg.get("env") or {}),
                }  # container startup
                overrides["environment"] = env_cfg
        spec = EpisodeSpec(task=task, agent=agent, overrides=overrides)
        key = key or self._default_key(spec, tags)

        existing = self.store.get(key)
        if existing is not None and existing.kind != "episode":
            raise ValueError(
                f"episode key {key!r} already belongs to a {existing.kind} row"
            )
        retrying = existing is not None and self._should_retry(existing)
        if existing is not None and not retrying:
            logger.info("skip %s (already recorded)", key)
            return existing

        # Only one caller, the leader, executes a key. Identical concurrent
        # callers find its in-flight future and await that, so the executor
        # runs exactly once and every caller gets the same Row. Nothing is
        # awaited between looking for a claim and making one, so two callers
        # cannot both become the leader.
        while (leading := self._inflight.get(key)) is not None:
            try:
                # Shielded: cancelling this caller must not cancel the future
                # that the leader and the other callers share.
                return await asyncio.shield(leading)
            except asyncio.CancelledError:
                me = asyncio.current_task()
                if me is None or me.cancelling():
                    raise
                # The leader was cancelled, not this caller, so the episode
                # is still wanted: claim it, or wait for whoever just did.
        in_flight: asyncio.Future[Row] = asyncio.get_running_loop().create_future()
        self._inflight[key] = in_flight

        try:
            async with self._semaphore:
                if retrying:
                    logger.info("retry %s (stored an error and no reward)", key)
                else:
                    logger.info("run %s", key)
                result = await self.executor.execute(spec)

            trace_rows = [
                Row(
                    key=f"{key}#t{i}",
                    kind="trace",
                    task=task,
                    # The log's own fields go first: the episode's tags
                    # and t identify the row and must not be shadowed by
                    # whatever a task recorded alongside a submission.
                    tags={**point.data, **tags, "t": point.t},
                    rewards={"score": point.score},
                    uri=result.uri,
                )
                for i, point in enumerate(result.trace)
            ]
            used = {f"used_{k}": v for k, v in result.usage.items()}
            row = Row(
                key=key,
                kind="episode",
                task=task,
                tags={
                    **tags,
                    **used,
                    **({"error": result.error} if result.error else {}),
                    **({"error_type": result.error_type} if result.error_type else {}),
                    **(
                        {"agent_started": True}
                        if result.agent_started and (result.error or result.error_type)
                        else {}
                    ),
                    **(
                        {"agent_exit_code": result.agent_exit_code}
                        if result.agent_exit_code
                        else {}
                    ),
                },
                rewards=dict(result.rewards),
                uri=result.uri,
            )
            # One transaction for the whole episode: the trace and the episode
            # row land together or not at all. Trace rows a crashed run left
            # behind (stores written before this was atomic) are cleared in
            # the same step, so the trace is never double-recorded.
            self.store.put_many(
                [*trace_rows, row],
                clear_traces_of=key,
                replace_episode=existing if retrying else None,
            )
            logger.info("done %s: %s", key, row.rewards or result.error or "no reward")
            in_flight.set_result(row)
            return row
        except BaseException as exc:
            # Release the claim so a later call can retry. A failure is every
            # waiter's outcome too; a cancellation is only this caller's, and
            # a waiter takes over. Nothing has been stored, so the store
            # stays duplicate-free.
            if isinstance(exc, asyncio.CancelledError):
                in_flight.cancel()
            else:
                in_flight.set_exception(exc)
                # With no concurrent caller waiting, nobody reads the future,
                # and asyncio would log "exception was never retrieved" for a
                # failure this caller is about to receive anyway.
                in_flight.exception()
            raise
        finally:
            # Single await-free dict op: atomic in one asyncio task, and
            # safe to run even while unwinding a cancellation.
            self._inflight.pop(key, None)

    async def run_many(self, calls: list[dict[str, Any]]) -> list[Row]:
        """Run many episodes concurrently (bounded by the Lab's concurrency).

        Each entry is a kwargs dict for :meth:`run`. Order of results matches
        the order of calls.

        An episode that raises does not stop the others: it is logged, every
        other call runs to its end and stores its row, and then the first
        failure is raised. Re-running the same calls therefore repeats only
        what failed.
        """

        async def run(call: dict[str, Any]) -> Row:
            try:
                return await self.run(**call)
            except Exception as error:
                # Now, not hours later when the last episode has finished.
                logger.error("%s raised: %r", call.get("task"), error)
                raise

        results = await asyncio.gather(
            *(run(call) for call in calls), return_exceptions=True
        )
        failures = [r for r in results if isinstance(r, BaseException)]
        if failures:
            logger.error(
                "%d of %d episode(s) raised; the other %d are stored. First: %r",
                len(failures),
                len(calls),
                len(calls) - len(failures),
                failures[0],
            )
            raise failures[0]
        return [r for r in results if not isinstance(r, BaseException)]

    # -------------------------------------------------------------- queries

    def df(self, kind: str | None = None) -> pd.DataFrame:
        return self.store.df(kind)

    # -------------------------------------------------------------- helpers

    def _should_retry(self, row: Row) -> bool:
        """Whether a stored row is a failure this Lab was asked to run again:
        it recorded an error, nothing was scored, and the agent is not known
        to have started. A row stored before that was recorded does not say,
        and is retried: asking for retries is the caller's choice.

        Either tag marks an error. A failure can carry a type and an empty
        message, and it is no less a failure for that.
        """
        failed = "error" in row.tags or "error_type" in row.tags
        unscored = failed and not row.rewards
        return (
            row.kind == "episode"
            and self.retry_errors
            and unscored
            and not row.tags.get("agent_started")
        )

    def _warn_if_no_judge(self, task: str, budget: Budget) -> None:
        """Warn when a submission cap is set on a task that has no judge.

        ``max_submissions`` is enforced by the judge sidecar, so a task
        graded only by its verifier ignores it. The budget is still tagged
        on the row, which makes the no-op easy to miss. Warns once per Lab,
        and only for local task directories (a registry id is not readable
        from here).
        """
        if budget.max_submissions is None or self._warned_no_judge:
            return
        task_dir = Path(task)
        if not task_dir.is_dir():
            return
        if (task_dir / "environment" / "judge_config.json").is_file():
            return
        self._warned_no_judge = True
        logger.warning(
            "%s has no judge (environment/judge_config.json), so its "
            "max_submissions=%s does nothing: the task is graded by its "
            "verifier after the episode and has nothing to submit to. "
            "Bound this run with time or tokens instead.",
            task,
            budget.max_submissions,
        )

    @staticmethod
    def _digest(obj: Any) -> str:
        blob = json.dumps(obj, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @classmethod
    def _default_key(cls, spec: EpisodeSpec, tags: Tags) -> str:
        # Normalize a filesystem-path task to its canonical absolute form so
        # that "tasks/x", "tasks/x/", and an absolute path all key to one
        # episode (otherwise resume silently re-runs). Harbor registry ids
        # (non-paths) are hashed verbatim.
        task_path = Path(spec.task)
        task_id = str(task_path.resolve()) if task_path.exists() else spec.task
        digest = cls._digest(
            {
                "task": task_id,
                "agent": spec.agent,
                "tags": tags,
                "overrides": spec.overrides,
            }
        )
        return f"{short_name(spec.task)}:{digest}"
