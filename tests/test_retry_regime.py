"""Focused retry-regime labels: retries are never pass@1 (issue #17)."""

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402  # pytest pythonpath loads repo root here


def test_multi_step_run_configuration_is_retry_assisted_by_construction():
    source = inspect.getsource(full_run.main)
    assert 'metric_mode = "single_shot" if args.max_steps == 1 else "retry_assisted"' in source
    assert 'model_class = CLASS_LLM if args.max_steps == 1 else CLASS_LLM_RETRY' in source


def test_rows_stamp_retry_assisted_pass_and_suppress_pass_at_1():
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
    row = full_run._row(
        "m", summary, 2.0, {"ece": None}, max_steps=4, metric_version=2, raw_loss=2.0
    )
    assert row["pass_at_1"] is None
    assert row["retry_assisted_pass"] == 0.75
    single = full_run._row(
        "m", summary, 2.0, {"ece": None}, max_steps=1, metric_version=2, raw_loss=2.0
    )
    assert single["pass_at_1"] == 0.75
    assert single["retry_assisted_pass"] is None


def test_retry_limits_disclose_verifier_feedback_and_budgeted_mode():
    limits = "\n".join(full_run._honest_limits(False, 4, 2))
    assert "RETRY-ASSISTED RUN (max_steps=4)" in limits
    assert "previous answer failed the verifier" in limits
    assert "not pass@1" in limits
