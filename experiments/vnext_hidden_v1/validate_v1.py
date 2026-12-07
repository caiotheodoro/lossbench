"""Read-only independent D034 artifact validator and rescorer."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.audit_verifier_v1 import audit_correct  # noqa: E402
from lossbench.vnext.pilot_v1 import (  # noqa: E402
    CONTROL_NAMES,
    EVAL_TASKS,
    EXPECTED_COMPARATOR_COUNTS,
    MODEL_SHA256,
    SERVING_CONFIG,
    atomic_write_json,
    cache_key,
    comparator_correct_vectors,
    conservative_feasibility,
    generation_manifest_rows,
    hidden_suites,
    read_jsonl,
    sha256_file,
    strict_parse_completion,
    sha256_json,
    strict_schema_valid,
    verify_chain,
)

FALLBACK_REQUIRED = {
    "protocol_freeze.json",
    "predownload_environment.json",
    "preuse_weights_verification.json",
    "preinference_harness.json",
    "mock_tests.log",
    "download_poststate.json",
    "post_preflight_environment.json",
    "preflight_context.json",
    "cache_prestate.json",
    "generation_input.jsonl",
    "repeat_input.jsonl",
    "control_vectors.json",
    "verifier_conformance.json",
    "d030_quarantine.json",
    "run_manifest.json",
    "operations_effort.json",
    "run_status.json",
    "summary.json",
    "evidence_anchors.json",
    "artifact_manifest.json",
    "artifact_supermanifest.json",
}
COMPLETE_REQUIRED = FALLBACK_REQUIRED | {
    "completions_health.jsonl",
    "completions_eval.jsonl",
    "completions_repeat.jsonl",
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "dispatch_accounting.jsonl",
    "phi_v1.cache.jsonl",
    "eval_server_launch.json",
    "repeat_server_launch.json",
    "eval_server.stdout",
    "eval_server.stderr",
    "repeat_server.stdout",
    "repeat_server.stderr",
    "driver.stdout",
    "driver.stderr",
    "task_outcomes.jsonl",
    "repeat_audit.json",
}


def unchain(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if rows and "payload" in rows[0] and "row_sha256" in rows[0]:
        return [row["payload"] for row in rows]
    return rows


def validate(evidence: Path, out: Path) -> dict[str, Any]:
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    evidence = evidence.resolve()
    before = {path.name: sha256_file(path) for path in sorted(evidence.iterdir()) if path.is_file()}
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks[name] = {"pass": bool(passed), "detail": detail}

    present = {path.name for path in evidence.iterdir() if path.is_file()}
    fallback = not (evidence / "completions_eval.jsonl").exists()
    required = FALLBACK_REQUIRED if fallback else COMPLETE_REQUIRED
    check("required_files", required <= present, {"missing": sorted(required - present)})
    check("unexpected_files", present <= required, {"unexpected": sorted(present - required)})

    def load(name: str) -> Any:
        return json.loads((evidence / name).read_text())

    if not checks["required_files"]["pass"]:
        report = {"pass": False, "checks": checks}
        atomic_write_json(out, report)
        raise SystemExit(1)

    manifest = load("artifact_manifest.json")
    entries = {row["path"]: row for row in manifest["files"]}
    manifest_bad = []
    for name, row in entries.items():
        path = evidence / name
        if (
            not path.exists()
            or sha256_file(path) != row["sha256"]
            or path.stat().st_size != row["bytes"]
        ):
            manifest_bad.append(name)
    check("artifact_manifest_hashes", not manifest_bad, manifest_bad)
    supermanifest = load("artifact_supermanifest.json")
    check(
        "artifact_supermanifest",
        supermanifest.get("artifact_manifest_sha256")
        == sha256_file(evidence / "artifact_manifest.json"),
        None,
    )

    freeze = load("protocol_freeze.json")
    protocol_path = ROOT / "docs" / "VNEXT-HIDDEN-PILOT-V1.md"
    check(
        "freeze_root",
        freeze.get("freeze_valid") is True
        and freeze.get("root_of_trust", {}).get("protocol_sha256") == sha256_file(protocol_path),
        {"freeze_commit": freeze.get("freeze_commit")},
    )
    check(
        "freeze_file_crosslink",
        load("run_manifest.json").get("freeze_file_sha256")
        == sha256_file(evidence / "protocol_freeze.json"),
        None,
    )
    check("quarantine_binding", load("d030_quarantine.json").get("binding_rule") is not None, None)
    harness = load("preinference_harness.json")
    check(
        "preinference_harness_proof",
        harness.get("pass") is True
        and harness.get("mock_only") is True
        and harness.get("model_inference") == 0
        and harness.get("exit_code") == 0
        and harness.get("mutation_gates", {}).get("pass") is True
        and harness.get("log_sha256") == sha256_file(evidence / "mock_tests.log")
        and freeze.get("mock_test_report", {}).get("sha256") == sha256_file(evidence / "preinference_harness.json"),
        {
            "pass": harness.get("pass"),
            "exit_code": harness.get("exit_code"),
            "freeze_binds_report": freeze.get("mock_test_report", {}).get("sha256")
            == sha256_file(evidence / "preinference_harness.json"),
        },
    )

    controls = load("control_vectors.json")
    check(
        "comparator_counts",
        controls.get("comparator_counts") == EXPECTED_COMPARATOR_COUNTS,
        controls.get("comparator_counts"),
    )
    check(
        "audit_verifier_agreement",
        controls.get("audit_verifier_gold_agreement", {}).get("disagree") == 0,
        controls.get("audit_verifier_gold_agreement"),
    )
    check("conformance", load("verifier_conformance.json").get("pass") is True, None)

    rows = read_jsonl(evidence / "generation_input.jsonl")
    forbidden = {
        "suite_position",
        "task_id",
        "scenario",
        "gold",
        "severity",
        "verifier",
        "comparator",
    }
    check(
        "generation_input_blinding_schema",
        len(rows) == EVAL_TASKS
        and all(
            set(row) == {"order_index", "row_id", "prompt", "prompt_sha256", "input_state_sha256"}
            for row in rows
        )
        and not any(forbidden & set(row) for row in rows)
        and len({row["row_id"] for row in rows}) == EVAL_TASKS,
        None,
    )
    train, _by_seed, tasks = hidden_suites()
    expected_rows, mapping = generation_manifest_rows(tasks)
    check("generation_input_regenerates", rows == expected_rows, None)
    leakage_scan = load("run_manifest.json").get("leakage_scan", {})
    check(
        "generation_input_value_scan",
        leakage_scan.get("keys_pass") is True and leakage_scan.get("value_scan_pass") is True,
        leakage_scan,
    )
    check(
        "opaque_ids_do_not_encode_position",
        all(row["row_id"].startswith("row-") and len(row["row_id"]) == 36 for row in rows),
        {"note": "procedural blinding; prompts themselves remain visible evidence"},
    )

    cache_pre = load("cache_prestate.json")
    check("cache_prestate", cache_pre.get("pass") is True, cache_pre)
    context = load("preflight_context.json")
    check(
        "context_contract",
        context.get("contract_witnesses", {}).get("pass") is True
        and context.get("context", {}).get("failing_tasks") == 0,
        {
            "witness": context.get("contract_witnesses"),
            "failing_tasks": context.get("context", {}).get("failing_tasks"),
        },
    )

    status = load("run_status.json")
    summary = load("summary.json")
    feasibility = conservative_feasibility()
    if fallback:
        check(
            "fallback_label",
            status.get("generation_started") is False
            and status.get("outcome_label") in {"INSTRUMENT_INVALID", "INFEASIBLE_ENVIRONMENT"}
            and summary.get("accuracy_scored") is False,
            status,
        )
        check(
            "feasibility_accounting",
            load("run_manifest.json")
            .get("conservative_feasibility", {})
            .get("conservative_generation_cpu_seconds")
            == feasibility["conservative_generation_cpu_seconds"],
            feasibility,
        )
        check("no_model_evidence_files", not (evidence / "task_outcomes.jsonl").exists(), None)
    else:
        chain_results = {}
        for name in (
            "server_calls.jsonl",
            "repeat_server_calls.jsonl",
            "completions_health.jsonl",
            "completions_eval.jsonl",
            "completions_repeat.jsonl",
            "dispatch_accounting.jsonl",
        ):
            ok, detail = verify_chain(read_jsonl(evidence / name))
            chain_results[name] = {"pass": ok, "head_or_error": detail}
        check("hash_chains", all(row["pass"] for row in chain_results.values()), chain_results)
        anchors = load("evidence_anchors.json")
        check(
            "anchor_chain_heads",
            anchors.get("freeze_object_sha256") == sha256_file(evidence / "protocol_freeze.json")
            and all(
                anchors.get("chain_heads", {}).get(name) == chain_results[name]["head_or_error"]
                for name in chain_results
            ),
            anchors.get("chain_heads"),
        )
        eval_rows = unchain(evidence / "completions_eval.jsonl")
        repeat_rows = unchain(evidence / "completions_repeat.jsonl")
        health_rows = unchain(evidence / "completions_health.jsonl")
        check(
            "completion_counts_order_and_phases",
            len(eval_rows) == EVAL_TASKS
            and len(repeat_rows) == 60
            and len(health_rows) == 3
            and [row.get("order_index") for row in eval_rows] == list(range(EVAL_TASKS))
            and all(row.get("phase") == "eval" for row in eval_rows)
            and all(row.get("phase") == "repeat" for row in repeat_rows),
            {"eval": len(eval_rows), "repeat": len(repeat_rows), "health": len(health_rows)},
        )
        completion_ids = [row.get("row_id") for row in eval_rows]
        cache_keys = [row.get("cache_key") for row in eval_rows if row.get("cache_key")]
        check(
            "duplicate_completion_or_cache_keys",
            len(completion_ids) == len(set(completion_ids))
            and len(cache_keys) == len(set(cache_keys)),
            None,
        )
        expected_fingerprint = sha256_json(SERVING_CONFIG)
        launches = {}
        for launch_name in ("eval_server_launch.json", "repeat_server_launch.json"):
            try:
                launches[launch_name] = json.loads((evidence / launch_name).read_text())
            except Exception:
                launches[launch_name] = {}
        check(
            "serving_fingerprint",
            all(row.get("serving_fingerprint") == expected_fingerprint for row in launches.values())
            and launches["eval_server_launch.json"].get("hash_chain_log") is True
            and launches["repeat_server_launch.json"].get("hash_chain_log") is True
            and launches["repeat_server_launch.json"].get("cache_enabled") is False,
            {"expected": expected_fingerprint},
        )
        outcomes = read_jsonl(evidence / "task_outcomes.jsonl")
        strict_count = 0
        mismatch = []
        cache_key_mismatches = []
        for order_index, completion in enumerate(eval_rows):
            row_id = completion.get("row_id")
            position = next(
                (row["suite_position"] for row in mapping if row["row_id"] == row_id), None
            )
            if position is None:
                mismatch.append({"order_index": order_index, "reason": "unknown row_id"})
                continue
            if completion.get("cache_key") != cache_key(MODEL_SHA256, rows[order_index]["prompt"]):
                cache_key_mismatches.append(order_index)
            text = completion.get("text")
            parsed = strict_parse_completion(text) if isinstance(text, str) else None
            schema = strict_schema_valid(parsed)
            correct = bool(schema and audit_correct(tasks[position].initial_state, parsed))
            strict_count += int(correct)
            outcome = next((row for row in outcomes if row.get("order_index") == order_index), None)
            if outcome is None or outcome.get("strict_contract_correct") != correct:
                mismatch.append({"order_index": order_index, "reason": "outcome mismatch"})
        check("cache_key_binding", not cache_key_mismatches, cache_key_mismatches[:10])
        check(
            "independent_rescore",
            not mismatch
            and strict_count == summary.get("counts", {}).get("strict_contract_correct"),
            {"mismatches": mismatch[:5], "independent_strict_count": strict_count},
        )
        check(
            "complete_label",
            status.get("outcome_label") == "ALL_GENERATIONS_COMPLETE_BLINDED"
            and summary.get("accuracy_scored") is True,
            status.get("outcome_label"),
        )

    after = {path.name: sha256_file(path) for path in sorted(evidence.iterdir()) if path.is_file()}
    check(
        "validator_read_only",
        before == after,
        {"before_after_changed": sorted(k for k in before if before.get(k) != after.get(k))},
    )
    passed = all(row["pass"] for row in checks.values())
    evidence_superhash = sha256_file(evidence / "artifact_supermanifest.json")
    report = {
        "schema_version": "d034-validation-report-v1",
        "pass": passed,
        "evidence_directory": str(evidence),
        "evidence_supermanifest_sha256": evidence_superhash,
        "checks": checks,
        "cost": {
            "validation_wall_seconds": time.perf_counter() - wall0,
            "validation_cpu_seconds": time.process_time() - cpu0,
            "model_calls": 0,
        },
        "crosslink": {"artifact_supermanifest_sha256": evidence_superhash},
        "limitations": "independent implementation audit, not independent human truth; hash chains are anchored procedural tamper evidence, not cryptographic protection against a motivated pre-anchor operator",
    }
    atomic_write_json(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if str(out).startswith(str(args.evidence.resolve())):
        raise SystemExit("validation output must be outside the evidence directory")
    report = validate(args.evidence, out)
    print(json.dumps({"pass": report["pass"]}, sort_keys=True))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
