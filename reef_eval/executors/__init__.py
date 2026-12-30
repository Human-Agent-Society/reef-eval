"""Episode executors.

An executor turns an :class:`EpisodeSpec` into an :class:`EpisodeResult`.
The Lab does not care how. That indirection keeps the core testable
without Docker and lets the same orchestration drive containers today and
anything else later.

- :class:`HarborExecutor`: the benchmark run (containers, judge sidecar,
  verifier). Harbor is imported lazily so the rest of reef-eval works without it.
- :class:`LocalExecutor`: the development run, with the task's real judge
  as a local process and no containers.
- :class:`FakeExecutor`: deterministic, instant, dependency-free. Used by
  the test suite and the quickstart demo.

Executors recognize one reef-eval-level override, ``state_dir``: a host
directory that :class:`reef_eval.stream.Stream` carries across episodes.
Harbor mounts it into the agent's container at :data:`STATE_TARGET` and
sets ``$REEF_EVAL_STATE_DIR``; the local executor passes the host path itself.
The judge and verifier never see it.

One module per executor: :mod:`.harbor`, :mod:`.local`, :mod:`.fake`, and
:mod:`.base` for the protocol they share. Everything is importable from
``reef_eval.executors`` itself.
"""

from reef_eval.executors.base import Executor, SetupError
from reef_eval.executors.fake import FakeExecutor
from reef_eval.executors.harbor import STATE_TARGET, HarborExecutor, apply_state_mount
from reef_eval.executors.local import LocalExecutor

__all__ = [
    "Executor",
    "SetupError",
    "HarborExecutor",
    "LocalExecutor",
    "FakeExecutor",
    "STATE_TARGET",
    "apply_state_mount",
]
