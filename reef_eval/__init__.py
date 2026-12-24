"""reef-eval: autoresearch and continual-learning evaluation on the Harbor
task standard.

One primitive, the episode (one Harbor trial): a task run under an agent
and scored by an isolated verifier. The judge's score for every submission
along the way is recorded as ``trace`` rows beside it.

Two regimes on top. Autoresearch measures learning within one open-ended
episode (the anytime curve of judge-scored submissions); streams measure
what carries into later tasks (a :class:`Stream` of episodes under one
carried agent state).

:class:`Lab` runs episodes into an append-only results store,
:class:`Stream` sequences them with carried state, and
:mod:`reef_eval.metrics` turns the store into curves.
"""

from typing import TYPE_CHECKING, Any

from reef_eval.budget import Budget
from reef_eval.executors import FakeExecutor, HarborExecutor, LocalExecutor
from reef_eval.lab import Lab
from reef_eval.stream import Stream
from reef_eval.targets import tasks
from reef_eval.types import EpisodeResult, EpisodeSpec, Row, TracePoint

if TYPE_CHECKING:
    from reef_eval import metrics

__version__ = "0.1.1"

__all__ = [
    "Lab",
    "Stream",
    "tasks",
    "Budget",
    "HarborExecutor",
    "LocalExecutor",
    "FakeExecutor",
    "EpisodeSpec",
    "EpisodeResult",
    "TracePoint",
    "Row",
    "metrics",
]


def __getattr__(name: str) -> Any:
    """Load :mod:`reef_eval.metrics` on first use.

    It is the one part of the package that needs pandas at import, and
    pandas is most of the time ``import reef_eval`` would otherwise take, so
    ``reef-eval --version`` or a run that never builds a DataFrame does not
    pay for it.
    """
    if name == "metrics":
        import importlib

        return importlib.import_module("reef_eval.metrics")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
