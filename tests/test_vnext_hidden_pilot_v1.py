"""D034/v1 mock-only harness tests. No test loads weights or performs inference."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from experiments.vnext_hidden_v1.validate_v1 import validate  # noqa: E402
from lossbench.vnext.audit_verifier_v1 import audit_answer  # noqa: E402
from lossbench.vnext.conformance_v1 import evaluate_conformance  # noqa: E402
from lossbench.vnext.pilot_v1 import (  # noqa: E402
    EVAL_TASKS,
    EXPECTED_COMPARATOR_COUNTS,
    MODEL_SHA256,
    REPEAT_POSITIONS,
    SERVING_CONFIG,
    cache_key,
    chain_payloads,
    chained_row,
    comparator_correct_vectors,
    conservative_feasibility,
    generation_manifest_rows,
    hidden_suites,
    outcome_label,
    sha256_file,
    sha256_json,
    strict_parse_completion,
    strict_schema_valid,
    verify_chain,
    write_jsonl,
)


def test_strict_schema_exact_and_parser_conformance():
    valid = {
        "verdict": "BOOK_AS_IS",
        "applied_amendment": False,
        "final_amount": "0.01",
        "confidence": 0,
    }
    assert strict_schema_valid(valid)
    assert strict_schema_valid(dict(valid, confidence=1, final_amount=None))
    assert not strict_schema_valid(dict(valid, confidence=True))
    assert not strict_schema_valid(dict(valid, final_amount="01.00"))
    assert not strict_schema_valid({k: v for k, v in valid.items() if k != "confidence"})
    assert strict_parse_completion('{"a":1,"a":2}') is None
    assert strict_parse_completion('{"a":NaN}') is None
    assert evaluate_conformance()["pass"] is True


def test_fixed_comparator_counts_and_audit_agreement():
    train, _by_seed, tasks = hidden_suites()
    vectors, outputs = comparator_correct_vectors(train, tasks)
    assert {name: sum(vector) for name, vector in vectors.items()} == EXPECTED_COMPARATOR_COUNTS
    assert all(strict_schema_valid(row) for rows in outputs.values() for row in rows)
    assert all(audit_answer(task.initial_state) == task.gold for task in tasks)


def test_opaque_generation_input_has_no_semantic_ids_or_positions():
    _train, _by_seed, tasks = hidden_suites()
    rows, mapping = generation_manifest_rows(tasks)
    forbidden = {
        "suite_position",
        "task_id",
        "scenario",
        "gold",
        "severity",
        "comparator",
        "verifier",
    }
    assert len(rows) == EVAL_TASKS
    assert all(
        set(row) == {"order_index", "row_id", "prompt", "prompt_sha256", "input_state_sha256"}
        for row in rows
    )
    assert not any(forbidden & set(row) for row in rows)
    assert all(row["row_id"].startswith("row-") and len(row["row_id"]) == 36 for row in rows)
    assert [row["row_id"] for row in rows] != [
        row["row_id"] for row in sorted(mapping, key=lambda x: x["suite_position"])
    ]


def test_hash_chain_detects_flips_reorder_and_wholesale_mismatch():
    rows = chain_payloads([{"x": 1}, {"x": 2}, {"x": 3}])
    ok, head = verify_chain(rows)
    assert ok and head == rows[-1]["row_sha256"]
    flipped = [dict(row) for row in rows]
    flipped[1]["payload"]["x"] = 99
    assert not verify_chain(flipped)[0]
    reordered = [rows[0], rows[2], rows[1]]
    assert not verify_chain(reordered)[0]
    wholesale_valid_but_wrong = chain_payloads([{"x": 9}, {"x": 8}])
    assert verify_chain(wholesale_valid_but_wrong)[0]
    assert wholesale_valid_but_wrong[-1]["row_sha256"] != head


def test_exact_labels_are_non_oracle_and_correctness_stability():
    assert (
        outcome_label(303, 0) == "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"
    )
    assert (
        outcome_label(417, 0)
        == "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_CORRECTNESS_STABLE_SEPARATION"
    )
    assert (
        outcome_label(417, 1)
        == "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    )
    assert outcome_label(375, 0) == "WEAK_COMPARATOR_SEPARATION_ONLY"
    assert outcome_label(374, 0) == "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def test_conservative_heavy_tailed_feasibility_is_negative():
    feasibility = conservative_feasibility()
    assert feasibility["base_margin_cpu_seconds"] == pytest.approx(1760.9775)
    assert feasibility["conservative_margin_cpu_seconds"] < 0
    assert feasibility["go"] is False


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _manifest(evidence: Path) -> None:
    files = []
    for path in sorted(evidence.iterdir()):
        if path.is_file() and path.name not in {
            "artifact_manifest.json",
            "artifact_supermanifest.json",
        }:
            files.append(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "schema_role": "mock",
                    "evidence_class": "mock",
                }
            )
    _write(
        evidence / "artifact_manifest.json",
        {"schema_version": "d034-artifact-manifest-v1", "files": files},
    )
    _write(
        evidence / "artifact_supermanifest.json",
        {"artifact_manifest_sha256": sha256_file(evidence / "artifact_manifest.json")},
    )


def _base_files(evidence: Path) -> None:
    evidence.mkdir(parents=True)
    protocol = sha256_file(REPO / "docs" / "VNEXT-HIDDEN-PILOT-V1.md")
    (evidence / "mock_tests.log").write_text("mock log\n")
    _write(
        evidence / "preinference_harness.json",
        {
            "pass": True,
            "mock_only": True,
            "model_inference": 0,
            "exit_code": 0,
            "mutation_gates": {"pass": True},
            "log_sha256": sha256_file(evidence / "mock_tests.log"),
        },
    )
    _write(
        evidence / "protocol_freeze.json",
        {
            "freeze_valid": True,
            "freeze_commit": "mock",
            "root_of_trust": {"protocol_sha256": protocol},
            "mock_test_report": {"sha256": sha256_file(evidence / "preinference_harness.json")},
        },
    )
    _write(evidence / "predownload_environment.json", {"gate_pass": True})
    _write(
        evidence / "preuse_weights_verification.json", {"sha256_matches": True, "bytes_match": True}
    )
    _write(evidence / "download_poststate.json", {"post_state_gate_pass": True})
    _write(evidence / "post_preflight_environment.json", {"generation_started": False})
    _write(
        evidence / "preflight_context.json",
        {"contract_witnesses": {"pass": True}, "context": {"failing_tasks": 0}},
    )
    _write(evidence / "cache_prestate.json", {"pass": True})
    train, _by_seed, tasks = hidden_suites()
    rows, mapping = generation_manifest_rows(tasks)
    write_jsonl(evidence / "generation_input.jsonl", rows)
    repeat_rows = []
    row_by_pos = {row["suite_position"]: row["row_id"] for row in mapping}
    input_by_id = {row["row_id"]: row for row in rows}
    for slot, pos in enumerate(REPEAT_POSITIONS):
        row_id = row_by_pos[pos]
        repeat_rows.append(
            {
                "repeat_slot": slot,
                "row_id": row_id,
                "prompt": input_by_id[row_id]["prompt"],
                "prompt_sha256": input_by_id[row_id]["prompt_sha256"],
                "input_state_sha256": input_by_id[row_id]["input_state_sha256"],
            }
        )
    write_jsonl(evidence / "repeat_input.jsonl", repeat_rows)
    vectors, outputs = comparator_correct_vectors(train, tasks)
    _write(
        evidence / "control_vectors.json",
        {
            "comparator_counts": {k: sum(v) for k, v in vectors.items()},
            "audit_verifier_gold_agreement": {"disagree": 0},
            "comparator_outputs": outputs,
            "comparator_correct_vectors": vectors,
        },
    )
    _write(evidence / "verifier_conformance.json", {"pass": True})
    _write(evidence / "d030_quarantine.json", {"binding_rule": "mock quarantine"})
    return tasks, rows, mapping


def build_fallback_artifact(path: Path) -> Path:
    evidence = path / "evidence"
    _base_files(evidence)
    _write(
        evidence / "run_manifest.json",
        {
            "freeze_file_sha256": sha256_file(evidence / "protocol_freeze.json"),
            "conservative_feasibility": conservative_feasibility(),
            "leakage_scan": {"keys_pass": True, "value_scan_pass": True},
        },
    )
    _write(evidence / "operations_effort.json", {"paid_api_usd": 0})
    _write(
        evidence / "run_status.json",
        {"outcome_label": "INFEASIBLE_ENVIRONMENT", "generation_started": False},
    )
    _write(evidence / "summary.json", {"accuracy_scored": False})
    _write(
        evidence / "evidence_anchors.json",
        {"freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json"), "chain_heads": {}},
    )
    _manifest(evidence)
    return evidence


def build_complete_mock_artifact(path: Path) -> Path:
    evidence = path / "evidence"
    tasks, rows, mapping = _base_files(evidence)
    row_to_pos = {row["row_id"]: row["suite_position"] for row in mapping}
    eval_payloads = []
    outcomes = []
    for order_index, row in enumerate(rows):
        pos = row_to_pos[row["row_id"]]
        answer = dict(tasks[pos].gold, confidence=0.5)
        eval_payloads.append(
            {
                "phase": "eval",
                "order_index": order_index,
                "row_id": row["row_id"],
                "cache_key": cache_key(MODEL_SHA256, row["prompt"]),
                "text": json.dumps(answer, sort_keys=True),
            }
        )
        outcomes.append({"order_index": order_index, "strict_contract_correct": True})
    write_jsonl(evidence / "completions_eval.jsonl", chain_payloads(eval_payloads))
    repeat_payloads = []
    row_by_pos = {row["suite_position"]: row["row_id"] for row in mapping}
    eval_by_id = {row["row_id"]: row for row in eval_payloads}
    for slot, pos in enumerate(REPEAT_POSITIONS):
        row_id = row_by_pos[pos]
        payload = dict(eval_by_id[row_id])
        payload.update({"phase": "repeat", "repeat_slot": slot})
        repeat_payloads.append(payload)
    write_jsonl(evidence / "completions_repeat.jsonl", chain_payloads(repeat_payloads))
    write_jsonl(
        evidence / "completions_health.jsonl",
        chain_payloads(
            [{"phase": "health", "row_id": f"health-{i}", "text": '{"ok":true}'} for i in range(3)]
        ),
    )
    write_jsonl(evidence / "server_calls.jsonl", chain_payloads([{"mock": "server"}]))
    write_jsonl(evidence / "repeat_server_calls.jsonl", chain_payloads([{"mock": "repeat"}]))
    write_jsonl(
        evidence / "dispatch_accounting.jsonl", chain_payloads([{"dispatch_refused": False}])
    )
    (evidence / "phi_v1.cache.jsonl").write_text("")
    for name in (
        "eval_server.stdout",
        "eval_server.stderr",
        "repeat_server.stdout",
        "repeat_server.stderr",
        "driver.stdout",
        "driver.stderr",
    ):
        (evidence / name).write_text("")
    _write(
        evidence / "eval_server_launch.json",
        {
            "serving_fingerprint": sha256_json(SERVING_CONFIG),
            "hash_chain_log": True,
            "cache_enabled": True,
        },
    )
    _write(
        evidence / "repeat_server_launch.json",
        {
            "serving_fingerprint": sha256_json(SERVING_CONFIG),
            "hash_chain_log": True,
            "cache_enabled": False,
        },
    )
    write_jsonl(evidence / "task_outcomes.jsonl", outcomes)
    _write(evidence / "repeat_audit.json", {"correctness_changes": 0})
    _write(
        evidence / "run_manifest.json",
        {
            "freeze_file_sha256": sha256_file(evidence / "protocol_freeze.json"),
            "conservative_feasibility": conservative_feasibility(),
            "leakage_scan": {"keys_pass": True, "value_scan_pass": True},
        },
    )
    _write(evidence / "operations_effort.json", {"paid_api_usd": 0})
    _write(
        evidence / "run_status.json",
        {"outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED", "generation_started": True},
    )
    _write(
        evidence / "summary.json",
        {"accuracy_scored": True, "counts": {"strict_contract_correct": 600}},
    )
    heads = {}
    for chain_name in (
        "server_calls.jsonl",
        "repeat_server_calls.jsonl",
        "completions_health.jsonl",
        "completions_eval.jsonl",
        "completions_repeat.jsonl",
        "dispatch_accounting.jsonl",
    ):
        heads[chain_name] = verify_chain(read_jsonl_local(evidence / chain_name))[1]
    _write(
        evidence / "evidence_anchors.json",
        {
            "freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json"),
            "chain_heads": heads,
        },
    )
    _manifest(evidence)
    return evidence


def test_validator_accepts_mock_fallback_and_complete_copies(tmp_path):
    fallback = build_fallback_artifact(tmp_path / "fallback")
    report = validate(fallback, tmp_path / "fallback-validation.json")
    assert report["pass"] is True
    complete = build_complete_mock_artifact(tmp_path / "complete")
    report = validate(complete, tmp_path / "complete-validation.json")
    assert report["pass"] is True


def test_validator_mutation_gates_fail_closed(tmp_path):
    base = build_complete_mock_artifact(tmp_path / "valid")

    def copy_artifact(name: str) -> Path:
        target = tmp_path / name
        shutil.copytree(base, target / "evidence")
        return target

    def verdict(target: Path) -> bool:
        try:
            report = validate(target / "evidence", target / "validation.json")
            return bool(report["pass"])
        except SystemExit:
            return False

    def rechain_jsonl(path: Path, transform) -> None:
        rows = read_jsonl_local(path)
        payloads = [transform(dict(row["payload"])) for row in rows]
        write_jsonl(path, chain_payloads(payloads))

    def refresh_manifest(evidence: Path) -> None:
        _manifest(evidence)

    # Byte corruption and missing/extra evidence fail through hashes, chains,
    # or required-file gates.
    target = copy_artifact("flip_completion")
    path = target / "evidence" / "completions_eval.jsonl"
    data = path.read_bytes()
    path.write_bytes(data[:20] + b"X" + data[21:])
    assert verdict(target) is False

    target = copy_artifact("flip_server")
    path = target / "evidence" / "server_calls.jsonl"
    data = path.read_bytes()
    path.write_bytes(data[:20] + b"X" + data[21:])
    assert verdict(target) is False

    target = copy_artifact("broken_chain")
    write_jsonl(target / "evidence" / "server_calls.jsonl", [chained_row(0, "WRONG", {"x": 1})])
    assert verdict(target) is False

    target = copy_artifact("missing_eval")
    (target / "evidence" / "completions_eval.jsonl").unlink()
    assert verdict(target) is False

    target = copy_artifact("missing_repeat")
    (target / "evidence" / "completions_repeat.jsonl").unlink()
    assert verdict(target) is False

    target = copy_artifact("extra_file")
    (target / "evidence" / "unexpected.txt").write_text("x")
    assert verdict(target) is False

    target = copy_artifact("altered_manifest_hash")
    (target / "evidence" / "artifact_manifest.json").write_text('{"files":[]}\n')
    assert verdict(target) is False

    # Semantic forgeries are given valid recomputed chains/manifests so the
    # scientific/checksum gates, rather than the obvious byte gate, must catch them.
    target = copy_artifact("duplicate_cache_key")
    rechain_jsonl(
        target / "evidence" / "completions_eval.jsonl", lambda row: row | {"cache_key": "duplicate"}
    )
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("repeat_in_eval")
    rechain_jsonl(
        target / "evidence" / "completions_eval.jsonl", lambda row: row | {"phase": "repeat"}
    )
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("malformed_scored_correct")

    def malformed(row):
        if row.get("order_index") == 0:
            row["text"] = "not json"
        return row

    rechain_jsonl(target / "evidence" / "completions_eval.jsonl", malformed)
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("missing_confidence_scored_correct")

    def strip_confidence(row):
        if row.get("order_index") == 0:
            value = json.loads(row["text"])
            value.pop("confidence")
            row["text"] = json.dumps(value, sort_keys=True)
        return row

    rechain_jsonl(target / "evidence" / "completions_eval.jsonl", strip_confidence)
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("altered_summary")
    _write(
        target / "evidence" / "summary.json",
        {"accuracy_scored": True, "counts": {"strict_contract_correct": 599}},
    )
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("altered_comparator")
    controls = json.loads((target / "evidence" / "control_vectors.json").read_text())
    controls["comparator_counts"]["consensus_amount_only"] = 361
    _write(target / "evidence" / "control_vectors.json", controls)
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    target = copy_artifact("stale_fingerprint")
    launch = json.loads((target / "evidence" / "eval_server_launch.json").read_text())
    launch["serving_fingerprint"] = "stale"
    _write(target / "evidence" / "eval_server_launch.json", launch)
    refresh_manifest(target / "evidence")
    assert verdict(target) is False

    # A wholesale valid replacement chain is detected only because its head no
    # longer matches the anchored head. If every anchor is replaced too, the
    # protocol explicitly does not claim detection against that motivated operator.
    target = copy_artifact("wholesale_valid_chain")
    write_jsonl(target / "evidence" / "server_calls.jsonl", chain_payloads([{"x": 9}]))
    refresh_manifest(target / "evidence")
    assert verdict(target) is False


def read_jsonl_local(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
