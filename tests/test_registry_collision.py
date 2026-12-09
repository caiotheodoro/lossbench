"""External-consumer collision tests for shipped verifier/domain names.

Each probe runs in a fresh Python process because registration is process-local
and the regression being pinned is import-order dependence.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"


def _run_consumer(script: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        env=env,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, (
        f"consumer probe failed with {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    return completed.stdout


def test_verifier_only_shadowing_fails_before_generate_import() -> None:
    _run_consumer(
        """
        import lossbench
        from lossbench.eval.harness import domain_verifier
        from lossbench.schema import Severity, Task

        def always_true(task, outcome):
            return True

        try:
            lossbench.register_domain(
                "shadow_probe",
                generator=None,
                verifier=always_true,
                verifier_name="verifier_reconciliation",
            )
        except ValueError as exc:
            assert "already registered for domain 'reconciliation'" in str(exc)
        else:
            raise AssertionError("shipped verifier name was captured before generate import")

        task = Task(
            id="shadow",
            domain="reconciliation",
            prompt="",
            policy_id="p",
            gold={},
            severity=Severity.LOW,
            verifier="verifier_reconciliation",
            cost_model_ref="flat",
            seed=0,
        )
        assert domain_verifier(task, {}) is False
        import lossbench.generate  # noqa: F401 - must not collide after the failed probe
        """
    )


def test_verifier_only_shadowing_fails_after_generate_import() -> None:
    _run_consumer(
        """
        import lossbench.generate
        import lossbench

        def always_true(task, outcome):
            return True

        try:
            lossbench.register_domain(
                "shadow_probe",
                generator=None,
                verifier=always_true,
                verifier_name="verifier_reconciliation",
            )
        except ValueError as exc:
            assert "already registered for domain 'reconciliation'" in str(exc)
        else:
            raise AssertionError("shipped verifier name was captured after generate import")
        """
    )


def test_full_domain_registration_cannot_claim_shipped_verifier_in_either_order() -> None:
    for generate_first in (False, True):
        _run_consumer(
            f"""
            if {generate_first!r}:
                import lossbench.generate  # noqa: F401
            import lossbench

            def generator(**kwargs):
                return []

            try:
                lossbench.register_domain(
                    "full_shadow_probe",
                    generator=generator,
                    verifier=lambda task, outcome: True,
                    verifier_name="verifier_payment_repair",
                )
            except ValueError as exc:
                assert "already registered for domain 'payment_repair'" in str(exc)
            else:
                raise AssertionError("full domain registration captured a shipped verifier")
            if not {generate_first!r}:
                import lossbench.generate  # noqa: F401
            """
        )


def test_domain_collision_requires_replace_in_both_import_orders() -> None:
    for generate_first in (False, True):
        _run_consumer(
            f"""
            if {generate_first!r}:
                import lossbench.generate  # noqa: F401
            import lossbench

            def always_true(task, outcome):
                return True

            try:
                lossbench.register_domain(
                    "reconciliation", generator=None, verifier=always_true
                )
            except ValueError as exc:
                assert "domain 'reconciliation' is already registered" in str(exc)
            else:
                raise AssertionError("shipped domain was implicitly replaced")
            if not {generate_first!r}:
                import lossbench.generate  # noqa: F401
            """
        )


def test_explicit_shipped_domain_replacement_is_order_independent() -> None:
    for generate_first in (False, True):
        _run_consumer(
            f"""
            if {generate_first!r}:
                import lossbench.generate  # noqa: F401
            import lossbench
            from lossbench.eval.harness import domain_verifier
            from lossbench.schema import Severity, Task

            def always_true(task, outcome):
                return True

            lossbench.register_domain(
                "reconciliation",
                generator=None,
                verifier=always_true,
                verifier_name="verifier_reconciliation",
                replace=True,
            )
            if not {generate_first!r}:
                import lossbench.generate  # noqa: F401 - must not restore the built-in
            task = Task(
                id="explicit-replacement",
                domain="reconciliation",
                prompt="",
                policy_id="p",
                gold={{}},
                severity=Severity.LOW,
                verifier="verifier_reconciliation",
                cost_model_ref="flat",
                seed=0,
            )
            assert domain_verifier(task, {{}}) is True
            assert lossbench.registered_domains() == tuple(sorted(lossbench.registered_domains()))
            """
        )


def test_shipped_verifier_stays_reserved_after_explicit_domain_replacement() -> None:
    _run_consumer(
        """
        import lossbench

        lossbench.register_domain(
            "reconciliation",
            generator=None,
            verifier=lambda task, outcome: True,
            verifier_name="verifier_custom_reconciliation",
            replace=True,
        )
        try:
            lossbench.register_domain(
                "post_replacement_shadow_probe",
                generator=None,
                verifier=lambda task, outcome: True,
                verifier_name="verifier_reconciliation",
                replace=True,
            )
        except ValueError as exc:
            assert "reserved for a shipped verifier" in str(exc)
        else:
            raise AssertionError("shipped verifier escaped its reservation after replacement")
        """
    )


def test_reserved_lazy_vnext_verifier_cannot_be_claimed() -> None:
    for domain_name in ("shadow_probe", "hidden_reconciliation_v0"):
        _run_consumer(
            f"""
            import lossbench

            try:
                lossbench.register_domain(
                    {domain_name!r},
                    generator=None,
                    verifier=lambda task, outcome: True,
                    verifier_name="verifier_hidden_reconciliation_v0",
                    replace=True,
                )
            except ValueError as exc:
                assert "reserved for a shipped verifier" in str(exc)
            else:
                raise AssertionError("lazy vNext verifier name was captured")
            """
        )


def test_non_shipped_custom_verifier_only_name_still_registers() -> None:
    _run_consumer(
        """
        import lossbench
        from lossbench.eval.harness import domain_verifier
        from lossbench.schema import Severity, Task

        lossbench.register_domain(
            "fresh_external_probe",
            generator=None,
            verifier=lambda task, outcome: outcome == task.gold,
        )
        task = Task(
            id="fresh-external",
            domain="fresh_external_probe",
            prompt="",
            policy_id="p",
            gold={"verdict": "ok"},
            severity=Severity.LOW,
            verifier="verifier_fresh_external_probe",
            cost_model_ref="flat",
            seed=0,
        )
        assert domain_verifier(task, {"verdict": "ok"}) is True
        import lossbench.generate  # noqa: F401 - custom registration must survive this import
        assert domain_verifier(task, {"verdict": "ok"}) is True
        """
    )
