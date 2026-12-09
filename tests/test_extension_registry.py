"""Regression tests for the supported in-process extension registration API."""

from __future__ import annotations

import pytest

from lossbench.eval.harness import domain_verifier
from lossbench.extensions import domain_spec, register_domain, register_runner_kind
from lossbench.generate import generate_suite, registered_domains, validate_domain
from lossbench.runners import make_runner, registered_runner_kinds
from lossbench.runners.base import RunnerResult
from lossbench.schema import Severity, Task


def _verifier(task: Task, outcome: dict) -> bool:
    return outcome == task.gold


def _generate_one(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None,
    difficulty: tuple[float, float],
    verifier,
) -> list[Task]:
    return [
        Task(
            id=f"registry_probe:{seed}:{index}",
            domain="registry_probe",
            prompt="probe",
            policy_id="probe",
            gold={"verdict": "ok"},
            severity=Severity.LOW,
            verifier="verifier_registry_probe",
            cost_model_ref="flat",
            seed=seed,
        )
        for index in range(n_tasks)
    ]


def test_domain_registration_generation_validation_and_dispatch():
    spec = register_domain(
        "registry_probe",
        generator=_generate_one,
        verifier=_verifier,
        verifier_name="verifier_registry_probe",
    )
    assert spec.name == "registry_probe"
    assert "registry_probe" in registered_domains()
    assert registered_domains() == tuple(sorted(registered_domains()))
    tasks = generate_suite("registry_probe", seed=3, n_tasks=2)
    assert len(tasks) == 2
    assert domain_verifier(tasks[0], {"verdict": "ok"}) is True
    summary = validate_domain("registry_probe", seed=3, n_tasks=2)
    assert summary["gold_verified"] is True
    assert summary["deterministic"] is True
    assert domain_spec("registry_probe").verifier_name == "verifier_registry_probe"


def test_duplicate_domain_requires_explicit_replace():
    with pytest.raises(ValueError, match="already registered"):
        register_domain(
            "registry_probe",
            generator=_generate_one,
            verifier=_verifier,
            verifier_name="verifier_registry_probe",
        )
    register_domain(
        "registry_probe",
        generator=_generate_one,
        verifier=_verifier,
        verifier_name="verifier_registry_probe",
        replace=True,
    )


def test_invalid_domain_name_and_unknown_domain_fail_closed():
    with pytest.raises(ValueError, match="lowercase snake_case"):
        register_domain("Bad-Name", generator=None, verifier=_verifier)
    with pytest.raises(ValueError, match="unknown domain"):
        generate_suite("definitely_unregistered_domain", seed=1, n_tasks=1)


def test_verifier_only_domain_cannot_generate():
    register_domain("verifier_only_probe", generator=None, verifier=_verifier)
    with pytest.raises(ValueError, match="no registered generator"):
        generate_suite("verifier_only_probe", seed=1, n_tasks=1)
    with pytest.raises(ValueError, match="no registered generator"):
        validate_domain("verifier_only_probe", seed=1, n_tasks=1)


class _RegistryProbeRunner:
    name = "registry-probe-runner"

    def decide(self, prompt: str, **params) -> RunnerResult:
        return RunnerResult(text='{"verdict":"ok"}', model_id=self.name, latency_ms=0.0)


def test_runner_kind_registration_and_factory_validation():
    register_runner_kind("registry_probe_runner", lambda **config: _RegistryProbeRunner())
    assert "registry_probe_runner" in registered_runner_kinds()
    assert registered_runner_kinds() == tuple(sorted(registered_runner_kinds()))
    assert make_runner("registry_probe_runner").decide("x").text == '{"verdict":"ok"}'
    with pytest.raises(ValueError, match="already registered"):
        register_runner_kind("registry_probe_runner", lambda **config: _RegistryProbeRunner())


def test_runner_factory_returning_non_runner_fails_closed():
    register_runner_kind("bad_shape_probe_runner", lambda **config: object())
    with pytest.raises(TypeError, match="ModelRunner protocol"):
        make_runner("bad_shape_probe_runner")


def test_unknown_runner_error_uses_deterministic_sorted_kinds():
    with pytest.raises(ValueError, match="Unknown runner"):
        make_runner("definitely_unregistered_runner")


def test_root_package_exports_supported_extension_api():
    import lossbench

    assert lossbench.register_domain is register_domain
    assert lossbench.register_runner_kind is register_runner_kind
    assert lossbench.registered_domains is registered_domains
    assert lossbench.registered_runner_kinds is registered_runner_kinds
    assert callable(lossbench.validate_domain)


def test_replace_cannot_steal_verifier_owned_by_another_domain():
    with pytest.raises(ValueError, match="already registered for domain"):
        register_domain(
            "verifier_collision_probe",
            generator=None,
            verifier=_verifier,
            verifier_name="verifier_registry_probe",
            replace=True,
        )


def test_validate_domain_reports_non_list_and_wrong_element_type():
    def bad_generator(**kwargs) -> list[object]:
        return [object()]

    register_domain(
        "invalid_shape_probe",
        generator=bad_generator,
        verifier=_verifier,
    )
    with pytest.raises(ValueError, match="not Task"):
        validate_domain("invalid_shape_probe", seed=1, n_tasks=1)


def test_validate_domain_reports_raising_verifier():
    def raising_verifier(task: Task, outcome: dict) -> bool:
        raise RuntimeError("probe verifier failure")

    register_domain(
        "raising_verifier_probe",
        generator=lambda **kwargs: [
            Task(
                id="raising-verifier-probe:1:0",
                domain="raising_verifier_probe",
                prompt="probe",
                policy_id="probe",
                gold={},
                severity=Severity.LOW,
                verifier="verifier_raising_verifier_probe",
                cost_model_ref="flat",
                seed=1,
            )
        ],
        verifier=raising_verifier,
    )
    with pytest.raises(ValueError, match="verifier raised RuntimeError"):
        validate_domain("raising_verifier_probe", seed=1, n_tasks=1)
