"""Focused tests for the bounded output-contract sensitivity documentation lane.

The independent aggregation test below validates aggregation and custody plumbing
only. It is not independent scientific-semantics validation, because the pinned
parser/verifier behavior is itself the object being documented.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from lossbench.eval.harness import domain_verifier
from lossbench.eval.oracle_free_harness import parse_exact_contract_object, validate_output_contract
from lossbench.scoring.h1_validity import load_suite_tasks
from lossbench.util.strict_json import strict_json_loads

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.output_contract_sensitivity_doc import (  # noqa: E402
    EXPECTED_INPUTS,
    EXPECTED_MODULES,
    EXPECTED_ROW_KEYS,
    H1_DIAGNOSTIC,
    NONCLAIMS,
    ROOT,
    RUN_DIR,
    build_artifact,
    check_outputs,
    json_text,
    markdown_text,
    modal_floor_diagnostic,
    validate_rows,
    verify_input_files,
    verify_module_files,
)

RUN = ROOT / RUN_DIR


@pytest.fixture(scope="session")
def stored_bytes() -> dict[str, bytes]:
    return {name: (RUN / name).read_bytes() for name in EXPECTED_INPUTS}


@pytest.fixture(scope="session")
def runconfig() -> dict[str, Any]:
    return strict_json_loads((RUN / "runconfig.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def tasks(runconfig: dict[str, Any]) -> list[Any]:
    return load_suite_tasks(runconfig)


@pytest.fixture(scope="session")
def rows() -> list[dict[str, Any]]:
    return [
        strict_json_loads(line)
        for line in (RUN / "completions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="session")
def artifact(stored_bytes: dict[str, bytes]) -> dict[str, Any]:
    built = build_artifact(ROOT)
    # Input custody test: generation opens stored evidence read-only and every
    # byte is unchanged afterwards.
    for name, before in stored_bytes.items():
        assert (RUN / name).read_bytes() == before
    return built


def test_exact_input_and_module_hashes_hard_fail(artifact: dict[str, Any]) -> None:
    assert len(verify_input_files(RUN)) == len(EXPECTED_INPUTS)
    assert len(verify_module_files()) == len(EXPECTED_MODULES)
    assert artifact["schema"] == "lossbench.output-contract-sensitivity-doc.v1"
    assert artifact["source"]["implementation_base_commit"] == (
        "cbbfc4742e003912fd4d90376744028a9fc363a4"
    )


def test_input_hash_mismatch_hard_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        EXPECTED_INPUTS,
        "completions.jsonl",
        ("0" * 64, EXPECTED_INPUTS["completions.jsonl"][1]),
    )
    with pytest.raises(ValueError, match="completions.jsonl sha256"):
        verify_input_files(RUN)


def test_module_hash_mismatch_hard_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(EXPECTED_MODULES, "src/lossbench/util/strict_json.py", "0" * 64)
    with pytest.raises(ValueError, match="strict_json.py"):
        verify_module_files()


def test_row_coverage_key_inventory_seed_step_and_prompt_binding(
    artifact: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    coverage = artifact["coverage"]
    assert coverage["completion_rows"] == 6000
    assert coverage["rows_per_arm"] == {
        "phi-4-mini-instruct-q4_k_m": 3000,
        "qwen2.5-7b-instruct-q4_k_m": 3000,
    }
    assert coverage["unique_arm_task_pairs"] == 6000
    assert coverage["duplicate_arm_task_rows"] == 0
    assert coverage["missing_arm_task_rows"] == 0
    assert coverage["unknown_task_rows"] == 0
    assert coverage["prompt_hash_mismatches"] == 0
    assert coverage["expected_row_keys"] == EXPECTED_ROW_KEYS
    assert coverage["one_row_per_arm_task"] is True
    assert coverage["all_rows_seed"] == 1
    assert coverage["all_rows_step"] == 0
    assert all(set(row) == set(EXPECTED_ROW_KEYS) for row in rows)
    assert all(row["seed"] == 1 and row["step"] == 0 for row in rows)
    assert coverage["server_calls"]["rows"] == 12000
    assert coverage["server_calls"]["response_content_byte_fields_present"] is False


def _invalid_rows(rows: list[dict[str, Any]], mutate) -> list[dict[str, Any]]:
    copied = copy.deepcopy(rows)
    mutate(copied)
    return copied


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r[0].pop("cost"),
        lambda r: r[0].update(seed=2),
        lambda r: r[0].update(step=1),
        lambda r: r[0].update(task_id="unknown:task"),
        lambda r: r[0].update(prompt_sha256="0" * 64),
        lambda r: r[1].update(task_id=r[0]["task_id"], arm=r[0]["arm"]),
    ],
    ids=["missing-key", "wrong-seed", "wrong-step", "unknown-row", "bad-prompt", "duplicate-row"],
)
def test_duplicate_missing_unknown_prompt_and_inventory_rows_rejected(
    rows: list[dict[str, Any]], tasks: list[Any], mutate
) -> None:
    with pytest.raises(ValueError, match="completion row"):
        validate_rows(_invalid_rows(rows, mutate), tasks)


def test_historical_reading_crosschecks_committed_annex_and_audit(
    artifact: dict[str, Any],
) -> None:
    audit = strict_json_loads((RUN / "format_audit.json").read_text(encoding="utf-8"))
    annex = strict_json_loads((RUN / "h1_validity.json").read_text(encoding="utf-8"))
    arms = artifact["readings"]["historical_extraction_v2"]["arms"]
    for arm, values in arms.items():
        assert values["historical_extraction_verifier_correct"] == audit["arms"][arm]["pass_strict"]
        assert values["rows"] == audit["arms"][arm]["n"]
        assert annex["strict"]["arms"][arm]["pass_rate"] == pytest.approx(
            values["historical_extraction_verifier_correct_rate"]
        )
    crosscheck = artifact["readings"]["historical_extraction_v2"][
        "d011_representation_lenient_crosscheck"
    ]
    assert crosscheck["format_only_rescued"] == annex["format_only_rescued"]
    assert crosscheck["format_robust"] is True
    assert all(crosscheck["strict_lenient_pass_rates_equal_in_committed_annex_by_arm"].values())
    assert crosscheck["no_answer_counts"] == {
        arm: audit["arms"][arm]["no_answer"] for arm in audit["arms"]
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"verdict":"MATCH"}', True),
        ('{"verdict":"MATCH"}\n\t ', True),
        ('```json\n{"verdict":"MATCH"}\n```', False),
        ('prose {"verdict":"MATCH"}', False),
        ('{"verdict":"MATCH"} trailing', False),
        ('{"verdict":"MATCH"}{"x":1}', False),
        ('{"verdict":"MATCH"', False),
        ('{"verdict":"MATCH","verdict":"MATCH"}', False),
        ('{"a":1,"\\u0061":2}', False),
        ('{"verdict":"MATCH","confidence":NaN}', False),
        ('{"verdict":"MATCH","confidence":Infinity}', False),
        ('[]', False),
        ('null', False),
        ('"str"', False),
    ],
)
def test_raw_exact_whole_text_fixtures(text: str, expected: bool) -> None:
    assert (parse_exact_contract_object(text) is not None) is expected


def _contract_task(tasks: list[Any]) -> Any:
    return next(task for task in tasks if task.domain == "reconciliation")


def test_contract_missing_unknown_invalid_declared_and_confidence_semantics(
    tasks: list[Any],
) -> None:
    task = _contract_task(tasks)
    valid = dict(task.gold)
    assert validate_output_contract(task, valid) is None
    assert domain_verifier(task, valid) is True

    missing = dict(valid)
    missing.pop("verdict")
    assert validate_output_contract(task, missing).code == "missing_required_field"

    unknown = dict(valid, undeclared=True)
    violation = validate_output_contract(task, unknown)
    assert violation.code == "unknown_response_field"
    # Schema-invalid but verifier-matching: the distinction is real and load-bearing.
    assert domain_verifier(task, unknown) is True

    invalid_declared = dict(valid)
    invalid_declared["verdict"] = "NOT_A_DECLARED_VERDICT"
    assert validate_output_contract(task, invalid_declared).code == "invalid_declared_value"

    for bad_confidence in (True, "1", -0.1, 1.1):
        invalid_confidence = dict(valid, confidence=bad_confidence)
        violation = validate_output_contract(task, invalid_confidence)
        assert violation.code == "invalid_field_type"

    absent_confidence = dict(valid)
    absent_confidence.pop("confidence", None)
    assert validate_output_contract(task, absent_confidence) is None
    null_confidence = dict(valid, confidence=None)
    assert validate_output_contract(task, null_confidence) is None


def test_modal_floor_diagnostic_is_not_a_verdict_and_strictly_inequality() -> None:
    diagnostic = modal_floor_diagnostic({"arm_a": 744, "arm_b": 743}, 743)
    assert diagnostic["label"] == H1_DIAGNOSTIC
    assert diagnostic["strictly_exceeds_modal_floor"] == {"arm_a": True, "arm_b": False}
    assert diagnostic["blocking_arms"] == ["arm_b"]
    assert "verdict" not in diagnostic
    assert "not_observed" not in json.dumps(diagnostic)
    with pytest.raises(ValueError, match="later H1 gates"):
        modal_floor_diagnostic({"arm_a": 744, "arm_b": 745}, 743)


def test_canonical_h1_block_has_only_committed_verdict_and_diagnostics(
    artifact: dict[str, Any],
) -> None:
    h1 = artifact["h1_gate"]
    assert h1["committed_historical_h1"]["verdict"] == "not_observed"
    assert h1["committed_historical_h1"]["modal_floor_pass_count"] == 743
    for reading in ("raw_exact_whole_text_json_v1_posthoc", "oracle_free_contract_v1_posthoc"):
        diagnostic = h1["posthoc_gate_diagnostics"][reading]
        assert diagnostic["label"] == H1_DIAGNOSTIC
        assert diagnostic["arm_verifier_correct_counts"]["phi-4-mini-instruct-q4_k_m"] == 0
        assert diagnostic["strictly_exceeds_modal_floor"] == {
            "phi-4-mini-instruct-q4_k_m": False,
            "qwen2.5-7b-instruct-q4_k_m": True,
        }
        assert "verdict" not in diagnostic


def test_independent_aggregation_check_matches_documented_counts(
    rows: list[dict[str, Any]], tasks: list[Any], artifact: dict[str, Any]
) -> None:
    # Simple-loop recomputation over the pinned primitives. This validates only
    # aggregation/custody plumbing, not independent scientific semantics.
    by_id = {task.id: task for task in tasks}
    independent: dict[str, dict[str, int]] = {}
    for row in rows:
        task = by_id[row["task_id"]]
        arm_counts = independent.setdefault(row["arm"], {"raw": 0, "contract": 0, "admitted": 0})
        parsed = parse_exact_contract_object(row["text"])
        if parsed is not None:
            if domain_verifier(task, parsed):
                arm_counts["raw"] += 1
            if validate_output_contract(task, parsed) is None:
                arm_counts["admitted"] += 1
                if domain_verifier(task, parsed):
                    arm_counts["contract"] += 1
    for arm, counts in independent.items():
        raw = artifact["readings"]["raw_exact_whole_text_json_v1_posthoc"]["arms"][arm]
        contract = artifact["readings"]["oracle_free_contract_v1_posthoc"]["arms"][arm]
        assert raw["unschema_verifier_correct"] == counts["raw"]
        assert contract["contract_admission_count"] == counts["admitted"]
        assert contract["contract_verifier_correct"] == counts["contract"]


def test_canonical_contract_reason_counts_and_no_unauthorized_content(
    artifact: dict[str, Any],
) -> None:
    contract = artifact["readings"]["oracle_free_contract_v1_posthoc"]["arms"]
    assert contract["qwen2.5-7b-instruct-q4_k_m"]["first_contract_failure_reason_counts"] == {
        "invalid_declared_value": 11
    }
    assert contract["phi-4-mini-instruct-q4_k_m"]["exact_json_parse_failure_count"] == 3000
    forbidden_keys = {
        "loss",
        "usd",
        "bootstrap",
        "confidence_interval",
        "transition_matrix",
        "hidden_state",
        "prompt",
        "completion",
        "gold",
        "answer_vector",
        "token_cost",
        "runtime",
    }

    def walk(value: Any, path: tuple[str, ...] = ()) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                assert key not in forbidden_keys, path + (key,)
                walk(child, path + (key,))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, path + (str(index),))

    walk(artifact)


def _json_numeric_spellings(value: Any) -> set[str]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {str(value)}
    if isinstance(value, str):
        return set(re.findall(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", value))
    if isinstance(value, list):
        return set().union(*(_json_numeric_spellings(item) for item in value), set())
    if isinstance(value, dict):
        return set().union(*(_json_numeric_spellings(item) for item in value.values()), set())
    return set()


def test_generated_markdown_numbers_come_from_json_and_no_row_leakage(
    artifact: dict[str, Any], rows: list[dict[str, Any]], tasks: list[Any]
) -> None:
    markdown = markdown_text(artifact)
    permitted = _json_numeric_spellings(artifact)
    found = set(re.findall(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", markdown))
    assert found <= permitted
    assert rows[0]["text"] not in markdown
    assert tasks[0].prompt not in markdown
    assert json.dumps(tasks[0].gold, sort_keys=True) not in markdown
    assert rows[0]["task_id"] not in markdown
    assert '"verdict"' not in markdown
    for nonclaim in NONCLAIMS:
        assert f"- {nonclaim}." in markdown


def test_json_and_markdown_byte_stable_regeneration(artifact: dict[str, Any]) -> None:
    out = ROOT / "derived-artifacts/output-contract-sensitivity-seed7"
    assert (out / "output_contract_sensitivity.json").read_text(encoding="utf-8") == json_text(
        artifact
    )
    assert (out / "output_contract_sensitivity.md").read_text(encoding="utf-8") == markdown_text(
        artifact
    )


def test_check_mode_regenerates_byte_for_byte() -> None:
    assert check_outputs(ROOT) is True
