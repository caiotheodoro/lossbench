"""Adversarial correction-1 probes for input domains and replay provenance.

These tests exercise oracle input validation and stored-completion replay
machinery only. They perform no model inference and no measurement rerun.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.payment_repair import compute_repair_decision_from_state
from lossbench.generate.prompt import (
    OUTPUT_SCHEMAS,
    PROMPT_VERSION_ENV,
    pinned_prompt_version,
    policy_rules,
    prompt_version,
)
from lossbench.generate.reconciliation import compute_verdict_from_state
from lossbench.generate.settlement import compute_verdict_from_state as settlement_verdict
from lossbench.runners.recording import prompt_sha256


def payment_state(signal="RETURNED", **payment_changes):
    payment = {
        "reference": "PMT1",
        "amount": "100.00",
        "currency": "USD",
        "debtor": "DEUTDEFF",
        "creditor": "CHASUS33",
        "debtor_name": "DEBTOR",
        "creditor_name": "ACME INDUSTRIES GMBH",
        "value_date": "2026-08-04",
        "instruction_type": "pacs.008",
    }
    payment.update(payment_changes)
    detail = {}
    if signal == "AMOUNT_MISMATCH":
        detail["source_amount"] = "100.00"
    if signal == "BENEFICIARY_MISMATCH":
        detail["source_creditor_name"] = "ACME INDUSTRIES GMBH"
    return {"payment": payment, "exception_signal": {"signal": signal, "detail": detail}}


def settlement_state(signal="DELAYED", detail=None, **trade_changes):
    trade = {"counterparty_exposure": "2.00", "counterparty_limit": "1.00"}
    trade.update(trade_changes)
    if detail is None:
        detail = {"delay_days": 3} if signal == "DELAYED" else {}
    return {
        "trade": trade,
        "settlement_signal": {"signal": signal, "detail": detail},
    }


LEDGER = {
    "reference": "REF1",
    "amount": "100.00",
    "currency": "USD",
    "counterparty": "DEUTDEFF",
    "beneficiary": "ACME INDUSTRIES GMBH",
    "value_date": "2026-08-04",
    "booking_date": "2026-08-03",
}


def reconciliation_state(**changes):
    return {"ledger": dict(LEDGER), "statement": {**LEDGER, **changes}}


@pytest.mark.parametrize("bad_signal", ("UNKNOWN_SIGNAL", "on_time", None, 7, True))
def test_payment_unknown_hidden_or_nonstring_signal_is_controlled_error(bad_signal):
    with pytest.raises((TypeError, ValueError), match="payment exception signal"):
        compute_repair_decision_from_state(payment_state(bad_signal))


@pytest.mark.parametrize("bad_signal", ("UNKNOWN_SIGNAL", "on_time", None, 7, True))
def test_settlement_unknown_hidden_or_nonstring_signal_is_controlled_error(bad_signal):
    with pytest.raises((TypeError, ValueError), match="settlement signal"):
        settlement_verdict(settlement_state(bad_signal, detail={}))



def test_valid_generated_gold_outputs_are_offerable_through_published_contracts():
    from lossbench.eval.oracle_free_harness import validate_output_contract

    for domain in DOMAINS:
        for task in generate_suite(domain, seed=11, n_tasks=30):
            assert validate_output_contract(task, task.gold) is None
            value = task.gold.get("exception_type")
            if value is not None:
                assert value in OUTPUT_SCHEMAS[domain]["exception_type"]


def test_reconciliation_nonfinite_error_wins_over_simultaneous_corruption_verdict():
    state = reconciliation_state(amount="NaN", reference="")
    with pytest.raises(ValueError, match="finite decimal"):
        compute_verdict_from_state(state)

def test_every_valid_payment_signal_is_schema_offerable_positive_control():
    allowed = OUTPUT_SCHEMAS["payment_repair"]["exception_type"]
    assert allowed is not None
    for signal in allowed:
        outcome = compute_repair_decision_from_state(payment_state(signal))
        assert outcome["exception_type"] == signal
        assert outcome["exception_type"] in allowed


def test_payment_beneficiary_discriminator_uses_jaccard_union_not_creditor_half():
    state = payment_state("BENEFICIARY_MISMATCH", creditor_name="A B")
    state["exception_signal"]["detail"]["source_creditor_name"] = "A C D E"
    outcome = compute_repair_decision_from_state(state)
    # One shared token over union {A,B,C,D,E}: exact Jaccard is 1/5 = 0.2.
    # A creditor-relative denominator would be 1/2 = 0.5; exact Jaccard chooses HITL.
    assert outcome["verdict"] == "HITL"
    assert outcome["repair_safe"] is False


def test_payment_beneficiary_exact_threshold_normalization_duplicates_and_fallback():
    state = payment_state("BENEFICIARY_MISMATCH", creditor_name="a, a")
    state["exception_signal"]["detail"]["source_creditor_name"] = "A B"
    outcome = compute_repair_decision_from_state(state)
    # Comma deletion, uppercase, whitespace split, duplicate collapse:
    # {A} versus {A,B} is exactly Jaccard 1/2, and the >= threshold is inclusive.
    assert outcome["verdict"] == "REPAIR_SAFE"
    assert outcome["repair"] == "amend_beneficiary"

    fallback = payment_state("BENEFICIARY_MISMATCH", creditor_name="SOLO")
    del fallback["exception_signal"]["detail"]["source_creditor_name"]
    assert compute_repair_decision_from_state(fallback)["repair"] == "amend_beneficiary"


def test_payment_amount_deviation_two_percent_boundary_is_exact():
    boundary = payment_state("AMOUNT_MISMATCH", amount="102.00")
    boundary["exception_signal"]["detail"]["source_amount"] = "100.00"
    assert compute_repair_decision_from_state(boundary)["repair"] == "amend_amount"
    over = copy.deepcopy(boundary)
    over["payment"]["amount"] = "102.01"
    assert compute_repair_decision_from_state(over)["verdict"] == "HITL"


@pytest.mark.parametrize(
    "bad_amount", ("0", "-1", "NaN", "Infinity", "-Infinity", "bad", None, 100, True)
)
def test_payment_zero_negative_nonfinite_malformed_null_and_typed_amounts_fail_closed(bad_amount):
    with pytest.raises((TypeError, ValueError), match="payment"):
        compute_repair_decision_from_state(payment_state(amount=bad_amount))


@pytest.mark.parametrize("bad_amount", ("NaN", "Infinity", "-Infinity"))
def test_reconciliation_nonfinite_decimal_spellings_are_controlled_errors(bad_amount):
    with pytest.raises(ValueError, match="finite decimal"):
        compute_verdict_from_state(reconciliation_state(amount=bad_amount))


def test_reconciliation_malformed_corruption_still_positive_and_types_are_exact():
    assert (
        compute_verdict_from_state(reconciliation_state(amount="12,3a4.55"))["exception_type"]
        == "FIELD_CORRUPTION"
    )
    assert compute_verdict_from_state(reconciliation_state(amount="-100.00"))[
        "exception_type"
    ] == "AMOUNT_MISMATCH"
    for bad in (100, True, None):
        assert compute_verdict_from_state(reconciliation_state(amount=bad))[
            "exception_type"
        ] == "FIELD_CORRUPTION"


@pytest.mark.parametrize("bad_days", (2.9, "3", "2.9", True, False, None))
def test_settlement_fraction_string_bool_and_null_day_counts_fail_closed(bad_days):
    with pytest.raises(TypeError, match="delay_days"):
        settlement_verdict(settlement_state(detail={"delay_days": bad_days}))


def test_settlement_missing_day_count_fails_closed():
    with pytest.raises(TypeError, match="delay_days"):
        settlement_verdict(settlement_state(detail={}))


@pytest.mark.parametrize(
    ("days", "verdict", "exposure"),
    ((2, "ESCALATE", "LOW"), (3, "HITL", "HIGH"), (0, "ESCALATE", "LOW"), (-1, "ESCALATE", "LOW")),
)
def test_settlement_exact_integer_boundaries_zero_and_negative(days, verdict, exposure):
    outcome = settlement_verdict(settlement_state(detail={"delay_days": days}))
    assert outcome["verdict"] == verdict
    assert outcome["exposure_class"] == exposure


def test_settlement_missing_confirmation_uses_same_exact_integer_contract():
    state = settlement_state("MISSING_CONFIRMATION", detail={"days_missing": 3})
    assert settlement_verdict(state)["verdict"] == "HITL"
    state["settlement_signal"]["detail"]["days_missing"] = "3"
    with pytest.raises(TypeError, match="days_missing"):
        settlement_verdict(state)


@pytest.mark.parametrize("bad_amount", ("NaN", "Infinity", "-Infinity", "bad", None, 2.0, True))
def test_settlement_limit_amounts_are_finite_decimal_strings_or_controlled_error(bad_amount):
    state = settlement_state("LIMIT_BREACH", detail={})
    state["trade"]["counterparty_exposure"] = bad_amount
    with pytest.raises((TypeError, ValueError), match="counterparty amount|decimal string|finite"):
        settlement_verdict(state)


def test_settlement_zero_negative_decimal_ordering_and_on_time_positive_control():
    state = settlement_state(
        "LIMIT_BREACH", detail={}, counterparty_exposure="0", counterparty_limit="-1"
    )
    assert settlement_verdict(state)["exposure_class"] == "HIGH"
    on_time = settlement_verdict(settlement_state("ON_TIME", detail={}))
    assert on_time == {"verdict": "MATCH", "exception_type": None, "exposure_class": "LOW"}


def test_prompt_v3_states_exact_payment_and_settlement_contracts():
    payment = "\n".join(policy_rules("payment_repair", 3))
    for required in (
        "controlled input error",
        "exact Jaccard len(intersection) / len(union)",
        "collapsing duplicate tokens into sets",
        "beneficiary token overlap >= 0.5",
        "amount deviation <= 0.02",
        "otherwise exactly payment.amount",
    ):
        assert required in payment
    settlement = "\n".join(policy_rules("settlement", 3))
    for required in (
        "exactly an integer",
        "truncated or coerced",
        "strings accepted by decimal.Decimal and finite",
        "exactly 2, zero, or negative integers",
    ):
        assert required in settlement


@pytest.mark.parametrize("raw", ("", " ", " 2", "2 ", "+2", "02", "2.0", "4"))
def test_environment_prompt_version_rejects_whitespace_sign_leading_zero_and_coercion(
    monkeypatch, raw
):
    monkeypatch.setenv(PROMPT_VERSION_ENV, raw)
    with pytest.raises(ValueError, match="exactly '1', '2', or '3'"):
        prompt_version()


def _write_replay_source(
    source: Path,
    *,
    prompt_version_value=2,
    mixed_hash=False,
    completion_version=2,
    omit_prompt_version=False,
):
    source.mkdir()
    runconfig = {"max_steps": 1}
    if not omit_prompt_version:
        runconfig["prompt_version"] = prompt_version_value
    (source / "runconfig.json").write_text(json.dumps(runconfig))
    rows = []
    with pinned_prompt_version(completion_version):
        tasks = [task for domain in DOMAINS for task in generate_suite(domain, 7, 1)]
    for task in tasks:
        prompt = task.prompt
        if mixed_hash:
            with pinned_prompt_version(3):
                prompt = generate_suite(task.domain, 7, 1)[0].prompt
        rows.append(
            {
                "arm": "m",
                "task_id": task.id,
                "seed": 7,
                "step": 0,
                "prompt_sha256": prompt_sha256(prompt),
                "error": None,
                "text": json.dumps(task.gold),
                "text_was_string": True,
                "provider_model": "m",
                "finish_reason": "stop",
                "token_usage": {},
                "usage_reported": True,
                "cost": 0.0,
            }
        )
    (source / "completions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return source / "completions.jsonl"


def _replay_args(source_file: Path, out: Path):
    return [
        "--out", str(out),
        "--seed", "7",
        "--n-tasks", "3",
        "--trials", "1",
        "--models", "m",
        "--replay-completions", str(source_file),
        "--harness", "legacy-frozen",
        "--unmetered",
    ]



def test_prompt_v1_and_v2_bytes_remain_immutable_for_all_domains():
    expected = {
        1: "3cf34db47908ef725a69657319a6f4f2fd60912eed7b71b63e7796a57371634b",
        2: "fae70486d0b2c2edcf5cc97faff40ff9e48fc69e6994cc8866e5d286e088b1c5",
    }
    from lossbench.generate.prompt import render_prompt

    for version, expected_digest in expected.items():
        digest = hashlib.sha256()
        for domain in ("reconciliation", "payment_repair", "settlement"):
            digest.update(render_prompt("i", {"x": "y"}, domain, version=version).encode())
        assert digest.hexdigest() == expected_digest


def test_direct_replay_missing_prompt_version_key_means_valid_v1_positive_control(tmp_path):
    from lossbench.run.cli import main as full_run_main

    completions = _write_replay_source(
        tmp_path / "source-v1", completion_version=1, omit_prompt_version=True
    )
    out = tmp_path / "out-v1"
    full_run_main(_replay_args(completions, out))
    (run_dir,) = [path for path in out.iterdir() if path.is_dir()]
    config = json.loads((run_dir / "runconfig.json").read_text())
    assert config["prompt_version"] == 1

def test_direct_replay_pins_valid_v2_positive_control_and_restores_environment(
    tmp_path, monkeypatch
):
    from lossbench.run.cli import main as full_run_main

    monkeypatch.delenv(PROMPT_VERSION_ENV, raising=False)
    completions = _write_replay_source(tmp_path / "source")
    out = tmp_path / "out"
    full_run_main(_replay_args(completions, out))
    (run_dir,) = [path for path in out.iterdir() if path.is_dir()]
    config = json.loads((run_dir / "runconfig.json").read_text())
    assert config["prompt_version"] == 2
    assert PROMPT_VERSION_ENV not in os.environ


def test_direct_replay_mixed_prompt_version_fails_before_any_output_state(tmp_path):
    from lossbench.run.cli import main as full_run_main

    completions = _write_replay_source(tmp_path / "source", mixed_hash=True)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="malformed or mixed"):
        full_run_main(_replay_args(completions, out))
    assert not out.exists()


@pytest.mark.parametrize(
    "bad_version", (True, False, "2", " 2 ", "+2", "02", 2.0, None, 0, 4)
)
def test_replay_runconfig_malformed_prompt_versions_fail_closed_atomically(
    tmp_path, capsys, bad_version
):
    from lossbench.run.cli import main as full_run_main

    completions = _write_replay_source(tmp_path / "source", prompt_version_value=bad_version)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        full_run_main(_replay_args(completions, out))
    assert "invalid prompt_version" in capsys.readouterr().err
    assert not out.exists()


def test_replay_missing_sibling_runconfig_fails_closed_atomically(tmp_path, capsys):
    from lossbench.run.cli import main as full_run_main

    source = tmp_path / "source"
    source.mkdir()
    completions = source / "completions.jsonl"
    completions.write_text(
        '{"arm":"m","task_id":"t","seed":7,"step":0,"prompt_sha256":"x"}\n'
    )
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        full_run_main(
            [
                "--out", str(out),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--harness", "legacy-frozen",
                "--unmetered",
            ]
        )
    assert "requires a sibling runconfig" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("bad_version", (True, "2", " 2 ", "+2", "02", 2.0, None, 0, 4))
def test_artifact_gate_prompt_replay_env_rejects_malformed_versions_exactly(bad_version):
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    path = root / "scripts" / "check_artifact.py"
    spec = importlib.util.spec_from_file_location("check_artifact_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(RuntimeError, match="invalid prompt_version"):
        module._prompt_replay_env({"prompt_version": bad_version})


def test_payment_exponent_numeric_string_is_finite_positive_decimal_input():
    state = payment_state(amount="1E+2")
    outcome = compute_repair_decision_from_state(state)
    assert outcome["verdict"] == "REPAIR_SAFE"
    assert outcome["repair"] == "approve"


def _write_multistep_replay_source(source: Path, *, mixed_step1=False):
    source.mkdir()
    (source / "runconfig.json").write_text(
        json.dumps({"max_steps": 2, "prompt_version": 2})
    )
    rows = []
    with pinned_prompt_version(2):
        tasks = [task for domain in DOMAINS for task in generate_suite(domain, 7, 1)]
    for task in tasks:
        rows.append(
            {
                "arm": "m",
                "task_id": task.id,
                "seed": 7,
                "step": 0,
                "prompt_sha256": prompt_sha256(task.prompt),
                "error": None,
                "text": '{"verdict":"wrong"}',
                "text_was_string": True,
                "provider_model": "m",
                "finish_reason": "stop",
                "token_usage": {},
                "usage_reported": True,
                "cost": 0.0,
            }
        )
        retry_prompt = (
            f"Your previous answer for task '{task.id}' did not pass the domain "
            f"verifier. Re-answer, reporting the correct outcome.\n\n{task.prompt}"
        )
        if mixed_step1:
            with pinned_prompt_version(3):
                v3_task = generate_suite(task.domain, 7, 1)[0]
            retry_prompt = (
                f"Your previous answer for task '{task.id}' did not pass the domain "
                "verifier. Re-answer, reporting the correct outcome.\n\n"
                f"{v3_task.prompt}"
            )
        rows.append(
            {
                "arm": "m",
                "task_id": task.id,
                "seed": 7,
                "step": 1,
                "prompt_sha256": prompt_sha256(retry_prompt),
                "error": None,
                "text": json.dumps(task.gold),
                "text_was_string": True,
                "provider_model": "m",
                "finish_reason": "stop",
                "token_usage": {},
                "usage_reported": True,
                "cost": 0.0,
            }
        )
    (source / "completions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return source / "completions.jsonl"


def _multistep_replay_args(source_file: Path, out: Path):
    args = _replay_args(source_file, out)
    return [*args, "--max-steps", "2"]


def test_direct_multistep_replay_valid_positive_control(tmp_path):
    from lossbench.run.cli import main as full_run_main

    completions = _write_multistep_replay_source(tmp_path / "source-multi")
    out = tmp_path / "out-multi"
    full_run_main(_multistep_replay_args(completions, out))
    (run_dir,) = [path for path in out.iterdir() if path.is_dir()]
    config = json.loads((run_dir / "runconfig.json").read_text())
    assert config["prompt_version"] == 2
    assert config["max_steps"] == 2


def test_direct_multistep_mixed_retry_prompt_fails_before_output_state(tmp_path):
    from lossbench.run.cli import main as full_run_main

    completions = _write_multistep_replay_source(
        tmp_path / "source-mixed-multi", mixed_step1=True
    )
    out = tmp_path / "out-mixed-multi"
    with pytest.raises(SystemExit, match="does not reproduce the recorded run"):
        full_run_main(_multistep_replay_args(completions, out))
    assert not out.exists()
