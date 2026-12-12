"""Focused task-regime labels: retries are never clean pass@1 (issue #17)."""

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402  # pytest pythonpath loads repo root here
from lossbench.run import cli as run_cli  # noqa: E402
from lossbench.run.regimes import (  # noqa: E402
    LEGACY_HARNESS_ID,
    REGIME_LEGACY_ORACLE_CONTAMINATED_RETRY,
    REGIME_LEGACY_SINGLE_SHOT,
    RUN_REGIME_SCHEMA,
    legacy_frozen_run_metadata,
    oracle_free_run_metadata,
)


def test_new_runs_default_to_oracle_free_and_legacy_is_explicit():
    source = inspect.getsource(run_cli._main_impl)
    assert '"--harness"' in source
    assert 'choices=(HARNESS_ORACLE_FREE, HARNESS_LEGACY_FROZEN)' in source
    assert 'harness_selection = args.harness or HARNESS_ORACLE_FREE' in source
    assert '"--legacy-byte-reproduction"' in source
    assert 'regime_metadata["headline_eligible"] is True' in source


def test_regime_metadata_distinguishes_clean_schema_and_legacy():
    single = oracle_free_run_metadata(1)
    assert single == {
        "regime_schema": RUN_REGIME_SCHEMA,
        "harness_id": "lossbench.eval.oracle-free",
        "harness_revision": "v1",
        "harness_version": "lossbench.eval.oracle-free.v1",
        "max_steps": 1,
        "task_regime": "single_shot",
        "feedback_scope": "published_output_contract_only",
        "oracle_feedback": False,
        "pass1_eligible": True,
        "headline_eligible": True,
        "measurement_status": "current",
    }
    recovery = oracle_free_run_metadata(3)
    assert recovery["task_regime"] == "schema_recovery"
    assert recovery["pass1_eligible"] is False
    assert recovery["headline_eligible"] is False
    assert recovery["oracle_feedback"] is False

    legacy = legacy_frozen_run_metadata(1)
    assert legacy["harness_id"] == LEGACY_HARNESS_ID
    assert legacy["task_regime"] == REGIME_LEGACY_SINGLE_SHOT
    assert legacy["oracle_feedback"] is False
    assert legacy["pass1_eligible"] is False
    assert legacy["headline_eligible"] is False
    legacy_retry = legacy_frozen_run_metadata(2)
    assert legacy_retry["task_regime"] == REGIME_LEGACY_ORACLE_CONTAMINATED_RETRY
    assert legacy_retry["feedback_scope"] == "domain_verifier_verdict"
    assert legacy_retry["oracle_feedback"] is True
    assert legacy_retry["pass1_eligible"] is False


def test_rows_stamp_schema_recovery_pass_and_suppress_pass_at_1():
    summary = {
        "pass_at_1": 0.75,
        "pass_at_k": 0.75,
        "pass_k": 0.75,
        "false_success_rate": None,
        "false_success_applicable": False,
        "parse_rate": 1.0,
        "error_rate": 0.25,
        "total_cost": 0.0,
        "mean_duration_ms": 1.0,
    }
    recovery = oracle_free_run_metadata(4)
    row = full_run._row(
        "m",
        summary,
        2.0,
        {"ece": None},
        max_steps=4,
        metric_version=2,
        raw_loss=2.0,
        regime=recovery,
    )
    assert row["pass_at_1"] is None
    assert row["retry_assisted_pass"] == 0.75
    for key, value in recovery.items():
        assert row[key] == value
    single_regime = oracle_free_run_metadata(1)
    single = full_run._row(
        "m",
        summary,
        2.0,
        {"ece": None},
        max_steps=1,
        metric_version=2,
        raw_loss=2.0,
        regime=single_regime,
    )
    assert single["pass_at_1"] == 0.75
    assert single["retry_assisted_pass"] is None
    assert single["pass1_eligible"] is True
    assert single["headline_eligible"] is True


def test_schema_recovery_limits_disclose_contract_only_non_pass1():
    limits = "\n".join(
        full_run._honest_limits(False, 4, 2, oracle_free_run_metadata(4))
    )
    assert "SCHEMA-RECOVERY RETRY-ASSISTED RUN (max_steps=4)" in limits
    assert "only a published output-contract failure" in limits
    assert "not clean single-shot, pass@1, H1, or headline evidence" in limits


def test_legacy_retry_limits_disclose_oracle_contamination():
    limits = "\n".join(
        full_run._honest_limits(False, 4, 2, legacy_frozen_run_metadata(4))
    )
    assert "LEGACY ORACLE-CONTAMINATED RETRY-ASSISTED RUN" in limits
    assert "disclosed verifier failure" in limits
    assert "non-evidence for pass@1, H1, or any headline claim" in limits
