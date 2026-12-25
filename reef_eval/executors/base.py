"""What every executor is: the protocol, and the error for a machine that
is not set up to run an episode."""

from __future__ import annotations

from typing import Protocol

from reef_eval.types import EpisodeResult, EpisodeSpec


class Executor(Protocol):
    async def execute(self, spec: EpisodeSpec) -> EpisodeResult: ...


class SetupError(RuntimeError):
    """An episode could not start because of how this machine is set up.

    Nothing about the agent or the task was measured, so nothing is stored:
    fix the setup and the same call runs the episode.
    """
