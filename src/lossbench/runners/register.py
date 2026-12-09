"""Factory for model runners by kind name."""

from __future__ import annotations

from typing import Any

from lossbench.extensions import (
    register_runner_kind,
    registered_runner_kinds,
    runner_factory,
)
from lossbench.runners.base import ModelRunner
from lossbench.runners.openai_compat import OpenAICompatRunner
from lossbench.runners.stub import make_stub_runner

# RUNNER_KINDS is the frozen built-in tuple kept for backwards-compatible
# introspection. registered_runner_kinds() is the dynamic extension-aware view.
RUNNER_KINDS = ("stub", "openai_compat")


def _stub_factory(**config: Any) -> ModelRunner:
    return make_stub_runner(
        name=config.pop("name", "stub"),
        responses=config.pop("responses", {}),
    )


def _openai_compat_factory(**config: Any) -> ModelRunner:
    return OpenAICompatRunner(**config)


for _kind, _factory in (
    ("stub", _stub_factory),
    ("openai_compat", _openai_compat_factory),
):
    register_runner_kind(_kind, _factory)


def make_runner(name: str, **config: Any) -> ModelRunner:
    """Build a runner by registered kind name; unknown kinds raise ValueError."""
    runner = runner_factory(name)(**config)
    if not isinstance(runner, ModelRunner):
        raise TypeError(
            f"runner factory for '{name}' returned {type(runner).__name__}, "
            "which does not implement the ModelRunner protocol"
        )
    return runner


__all__ = [
    "RUNNER_KINDS",
    "make_runner",
    "register_runner_kind",
    "registered_runner_kinds",
]
