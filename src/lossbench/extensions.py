"""In-process extension registry for third-party domains and model runners.

This is the supported registration seam. Registration is process-local and
explicit; importing lossbench does not scan packages, execute entry points, or
otherwise discover third-party code implicitly.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from lossbench.schema import Task

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class DomainSpec:
    """One registered domain.

    `generator` follows the `generate_suite` keyword contract: seed, n_tasks,
    severity_mix, difficulty, verifier. `verifier_name` is the stable string
    stored on generated tasks and used by EvalHarness dispatch.
    """

    name: str
    generator: Callable[..., list[Task]] | None
    verifier: Callable[[Task, dict[str, Any]], bool]
    verifier_name: str


_DOMAINS: dict[str, DomainSpec] = {}
_VERIFIERS: dict[str, Callable[[Task, dict[str, Any]], bool]] = {}
_VERIFIER_OWNERS: dict[str, str] = {}
_RUNNER_FACTORIES: dict[str, Callable[..., Any]] = {}

# Names backed by shipped code must have the same collision behavior no
# matter which lossbench module a consumer happened to import first. The
# finance-v1 domains are registered below before this module finishes
# importing; the vNext verifier is reserved because its harness fallback is
# lazy and it is not part of the extension registry's generation contract.
_RESERVED_VERIFIER_NAMES = frozenset(
    {
        "verifier_reconciliation",
        "verifier_payment_repair",
        "verifier_settlement",
        "verifier_hidden_reconciliation_v0",
    }
)
_REPLACEABLE_SHIPPED_VERIFIER_DOMAINS = {
    "verifier_reconciliation": "reconciliation",
    "verifier_payment_repair": "payment_repair",
    "verifier_settlement": "settlement",
}

# EvalHarness is part of the frozen HSR measurement closure, so it must keep
# its frozen bytes. Its dispatch table is nevertheless process-local mutable
# Python state. Registration bridges non-shipped verifiers through that seam
# by installing one synthetic module outside the frozen closure and pointing
# only explicitly registered verifier names at it. The shipped names are not
# bridged while they use their shipped implementations: they continue through
# the harness's original lazy-import path byte-for-byte. An explicit
# replace=True of a shipped verifier is bridged only for the life of that
# replacement, and restoring the shipped implementation restores the original
# table entry.
_EXTENSION_VERIFIER_MODULE_NAME = "lossbench._registered_extension_verifiers"
_BRIDGED_VERIFIERS: set[str] = set()
_HARNESS_VERIFIER_BASELINE: dict[str, str] | None = None


def register_domain(
    name: str,
    *,
    generator: Callable[..., list[Task]] | None,
    verifier: Callable[[Task, dict[str, Any]], bool],
    verifier_name: str | None = None,
    replace: bool = False,
) -> DomainSpec:
    """Register a domain and its verifier, returning the immutable spec.

    Names are lowercase snake_case. A duplicate domain name raises ValueError
    unless `replace=True`; replacement is explicit because it makes results
    incomparable with runs made under the prior definition. A verifier name
    owned by another domain always raises ValueError. Passing a generator of
    None registers verifier-only dispatch; such a domain cannot be generated
    or validated through `generate_suite`/`validate_domain`.
    """
    _validate_name(name, kind="domain")
    verifier_name = verifier_name or f"verifier_{name}"
    _validate_name(verifier_name, kind="verifier")
    if generator is not None and not callable(generator):
        raise TypeError("domain generator must be callable or None")
    if not callable(verifier):
        raise TypeError("domain verifier must be callable")
    if name in _DOMAINS and not replace:
        raise ValueError(f"domain '{name}' is already registered")
    owner = _VERIFIER_OWNERS.get(verifier_name)
    if owner is not None and owner != name:
        raise ValueError(
            f"verifier '{verifier_name}' is already registered for domain '{owner}'"
        )
    replaceable_owner = _REPLACEABLE_SHIPPED_VERIFIER_DOMAINS.get(verifier_name)
    if verifier_name in _RESERVED_VERIFIER_NAMES and name != replaceable_owner:
        raise ValueError(f"verifier '{verifier_name}' is reserved for a shipped verifier")
    spec = DomainSpec(
        name=name,
        generator=generator,
        verifier=verifier,
        verifier_name=verifier_name,
    )
    old = _DOMAINS.get(name)
    if old is not None:
        _VERIFIERS.pop(old.verifier_name, None)
        _VERIFIER_OWNERS.pop(old.verifier_name, None)
        if old.verifier_name != verifier_name:
            _unbridge_harness_verifier(old.verifier_name)
    _DOMAINS[name] = spec
    _VERIFIERS[verifier_name] = verifier
    _VERIFIER_OWNERS[verifier_name] = name
    _bridge_harness_verifier(verifier_name, verifier)
    return spec


def domain_spec(name: str) -> DomainSpec:
    """Return a registered DomainSpec or raise ValueError with known names."""
    try:
        return _DOMAINS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown domain '{name}'; expected one of {registered_domains()}"
        ) from exc


def registered_domains() -> tuple[str, ...]:
    """All registered domain names in deterministic sorted order."""
    return tuple(sorted(_DOMAINS))


def verifier_by_name(verifier_name: str) -> Callable[[Task, dict[str, Any]], bool]:
    """Look up a verifier by the exact string stored on a task."""
    try:
        return _VERIFIERS[verifier_name]
    except KeyError as exc:
        raise ValueError(f"unknown verifier name '{verifier_name}'") from exc


def validate_domain(domain: str, *, seed: int = 0, n_tasks: int = 3) -> dict[str, Any]:
    """Execute the registered domain contract and return machine-readable checks.

    The checks are exact and limited: exact task count, Task type, domain and
    verifier labels, verifier acceptance of each task's own gold object, and
    byte-identical regeneration for the same seed. This validates interface
    behavior only; it is not external correctness, construct validity, or
    scientific validation of the domain.
    """
    if n_tasks < 1:
        raise ValueError("n_tasks must be positive")
    # Local import avoids a module cycle: generate imports this registry.
    from lossbench.generate import generate_suite

    spec = domain_spec(domain)
    if spec.generator is None:
        raise ValueError(f"domain '{domain}' has no registered generator")
    tasks = generate_suite(domain, seed=seed, n_tasks=n_tasks)
    repeated = generate_suite(domain, seed=seed, n_tasks=n_tasks)
    problems: list[str] = []
    if not isinstance(tasks, list) or not isinstance(repeated, list):
        problems.append(
            "generator must return list[Task], got "
            f"{type(tasks).__name__} and {type(repeated).__name__} on regeneration"
        )
        tasks = []
        repeated = []
    if len(tasks) != n_tasks:
        problems.append(f"expected {n_tasks} tasks, got {len(tasks)}")
    for index, task in enumerate(tasks):
        if not isinstance(task, Task):
            problems.append(f"task {index} is {type(task).__name__}, not Task")
            continue
        if task.domain != domain:
            problems.append(f"task {index} domain is '{task.domain}', expected '{domain}'")
        if task.verifier != spec.verifier_name:
            problems.append(
                f"task {index} verifier is '{task.verifier}', expected '{spec.verifier_name}'"
            )
        try:
            gold_ok = bool(spec.verifier(task, task.gold))
        except Exception as exc:  # noqa: BLE001 - validation reports any verifier failure
            problems.append(f"task {index} verifier raised {type(exc).__name__}: {exc}")
        else:
            if not gold_ok:
                problems.append(f"task {index} gold does not pass its registered verifier")
    first_all_tasks = all(isinstance(task, Task) for task in tasks)
    repeated_all_tasks = all(isinstance(task, Task) for task in repeated)
    if not repeated_all_tasks:
        problems.append("same-seed regeneration returned a non-Task element")
    deterministic = (
        first_all_tasks
        and repeated_all_tasks
        and [task.model_dump_json() for task in tasks]
        == [task.model_dump_json() for task in repeated]
    )
    if not deterministic:
        problems.append("same-seed regeneration is not byte-identical")
    if problems:
        raise ValueError(
            f"domain '{domain}' failed validation: " + "; ".join(sorted(problems))
        )
    return {
        "deterministic": deterministic,
        "domain": domain,
        "gold_verified": True,
        "n_tasks": len(tasks),
        "seed": seed,
        "verifier": spec.verifier_name,
    }


def register_runner_kind(
    kind: str,
    factory: Callable[..., Any],
    *,
    replace: bool = False,
) -> None:
    """Register a model-runner factory under `kind` for `make_runner`.

    The factory receives the keyword arguments passed to `make_runner` after
    the kind and must return an object implementing the ModelRunner protocol.
    Registration is in-process and does not perform discovery or inference.
    """
    _validate_name(kind, kind="runner kind")
    if not callable(factory):
        raise TypeError("runner factory must be callable")
    if kind in _RUNNER_FACTORIES and not replace:
        raise ValueError(f"runner kind '{kind}' is already registered")
    _RUNNER_FACTORIES[kind] = factory


def runner_factory(kind: str) -> Callable[..., Any]:
    """Return a registered runner factory or raise ValueError with known kinds."""
    try:
        return _RUNNER_FACTORIES[kind]
    except KeyError as exc:
        raise ValueError(
            f"Unknown runner {kind!r}; expected one of: {', '.join(registered_runner_kinds())}"
        ) from exc


def registered_runner_kinds() -> tuple[str, ...]:
    """All registered runner kind names in deterministic sorted order."""
    return tuple(sorted(_RUNNER_FACTORIES))


def _validate_name(value: str, *, kind: str) -> None:
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise ValueError(
            f"{kind} name must be lowercase snake_case matching {_NAME_RE.pattern!r}; got {value!r}"
        )


def _harness_verifier_table() -> dict[str, str]:
    """Return the frozen harness's verifier-module table and snapshot its baseline."""
    global _HARNESS_VERIFIER_BASELINE
    harness = importlib.import_module("lossbench.eval.harness")
    if _HARNESS_VERIFIER_BASELINE is None:
        _HARNESS_VERIFIER_BASELINE = dict(harness._VERIFIER_MODULES)
    return harness._VERIFIER_MODULES


def _extension_verifier_module() -> ModuleType:
    module = sys.modules.get(_EXTENSION_VERIFIER_MODULE_NAME)
    if module is None:
        module = ModuleType(_EXTENSION_VERIFIER_MODULE_NAME)
        module.__doc__ = "Process-local verifier attributes installed by register_domain."
        sys.modules[_EXTENSION_VERIFIER_MODULE_NAME] = module
    return module


def _is_shipped_builtin_verifier(
    verifier_name: str, verifier: Callable[[Task, dict[str, Any]], bool]
) -> bool:
    shipped = {
        "verifier_reconciliation": _verifier_reconciliation_builtin,
        "verifier_payment_repair": _verifier_payment_repair_builtin,
        "verifier_settlement": _verifier_settlement_builtin,
    }
    return shipped.get(verifier_name) is verifier


def _bridge_harness_verifier(
    verifier_name: str, verifier: Callable[[Task, dict[str, Any]], bool]
) -> None:
    if _is_shipped_builtin_verifier(verifier_name, verifier):
        _unbridge_harness_verifier(verifier_name)
        return
    table = _harness_verifier_table()
    module = _extension_verifier_module()
    setattr(module, verifier_name, verifier)
    table[verifier_name] = _EXTENSION_VERIFIER_MODULE_NAME
    _BRIDGED_VERIFIERS.add(verifier_name)


def _unbridge_harness_verifier(verifier_name: str) -> None:
    if verifier_name not in _BRIDGED_VERIFIERS:
        return
    table = _harness_verifier_table()
    assert _HARNESS_VERIFIER_BASELINE is not None
    original_module = _HARNESS_VERIFIER_BASELINE.get(verifier_name)
    if original_module is None:
        table.pop(verifier_name, None)
    else:
        table[verifier_name] = original_module
    module = sys.modules.get(_EXTENSION_VERIFIER_MODULE_NAME)
    if module is not None and hasattr(module, verifier_name):
        delattr(module, verifier_name)
    _BRIDGED_VERIFIERS.discard(verifier_name)


def _generate_reconciliation_builtin(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None,
    difficulty: tuple[float, float],
    verifier: Callable[[Task, dict[str, Any]], bool],
) -> list[Task]:
    from lossbench.generate.reconciliation import generate_suite_internal

    return generate_suite_internal(
        seed=seed,
        n_tasks=n_tasks,
        severity_mix=severity_mix,
        difficulty=difficulty,
        verifier=verifier,
    )


def _generate_payment_repair_builtin(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None,
    difficulty: tuple[float, float],
    verifier: Callable[[Task, dict[str, Any]], bool],
) -> list[Task]:
    from lossbench.generate.payment_repair import generate_payment_repair_suite_internal

    return generate_payment_repair_suite_internal(
        seed=seed,
        n_tasks=n_tasks,
        severity_mix=severity_mix,
        difficulty=difficulty,
        verifier=verifier,
    )


def _generate_settlement_builtin(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None,
    difficulty: tuple[float, float],
    verifier: Callable[[Task, dict[str, Any]], bool],
) -> list[Task]:
    from lossbench.generate.settlement import generate_settlement_suite_internal

    return generate_settlement_suite_internal(
        seed=seed,
        n_tasks=n_tasks,
        severity_mix=severity_mix,
        difficulty=difficulty,
        verifier=verifier,
    )


def _verifier_reconciliation_builtin(task: Task, outcome: dict[str, Any]) -> bool:
    from lossbench.generate.reconciliation import verifier_reconciliation

    return verifier_reconciliation(task, outcome)


def _verifier_payment_repair_builtin(task: Task, outcome: dict[str, Any]) -> bool:
    from lossbench.generate.payment_repair import verifier_payment_repair

    return verifier_payment_repair(task, outcome)


def _verifier_settlement_builtin(task: Task, outcome: dict[str, Any]) -> bool:
    from lossbench.generate.settlement import verifier_settlement

    return verifier_settlement(task, outcome)


# Register the shipped finance-v1 domains before any consumer can call the
# public registration API. The wrappers defer importing generator modules
# until use, but ownership of their names does not depend on import order.
# Replacing one of these domains still requires the same explicit replace=True
# as replacing any other registered domain.
for _name, _generator, _verifier, _verifier_name in (
    (
        "reconciliation",
        _generate_reconciliation_builtin,
        _verifier_reconciliation_builtin,
        "verifier_reconciliation",
    ),
    (
        "payment_repair",
        _generate_payment_repair_builtin,
        _verifier_payment_repair_builtin,
        "verifier_payment_repair",
    ),
    (
        "settlement",
        _generate_settlement_builtin,
        _verifier_settlement_builtin,
        "verifier_settlement",
    ),
):
    register_domain(
        _name,
        generator=_generator,
        verifier=_verifier,
        verifier_name=_verifier_name,
    )
