"""HSR-micro/v1 mock-only harness tests. No test loads weights or performs inference."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from experiments.hsr_micro_v1.close_costs import close_costs  # noqa: E402
from experiments.hsr_micro_v1.generate_hsr import (  # noqa: E402
    process_tree_cpu_seconds,
    terminate_and_capture_final_cpu,
)
from experiments.hsr_micro_v1.preflight_hsr import (  # noqa: E402
    build_manifest,
    quarantine_manifest,
)
from experiments.hsr_micro_v1.score_hsr import score  # noqa: E402
from experiments.hsr_micro_v1.validate_hsr import validate  # noqa: E402
from lossbench.vnext.hsr_micro import (  # noqa: E402
    EVAL_TASKS,
    EXPECTED_COMPARATOR_COUNTS,
    HEALTH_PROMPTS,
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
from lossbench.vnext.hsr_micro_audit import (  # noqa: E402
    audit_answer,
    audit_correct,
    audit_strict_parse_completion,
    audit_strict_schema_valid,
)
from lossbench.vnext.hsr_micro_conformance import evaluate_conformance  # noqa: E402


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
        outcome_label(90, 0, 1) == "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"  # noqa: E501
    )
    assert (
        outcome_label(126, 0, 1)
        == "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABLE"
    )
    assert (
        outcome_label(126, 1, 1)
        == "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    )
    assert outcome_label(125, 0, 1) == "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"
    assert outcome_label(125, 0, 0) == "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def test_separate_prefill_decode_cost_model_and_consistent_caps():
    feasibility = conservative_feasibility()
    basis = feasibility["one_consistent_cost_basis"]
    assert basis["calls"] == 114
    assert basis["filter"] == "cache=miss, exact model, exact low-thread session only"
    assert basis["cpu_per_prompt_token"] != basis["cpu_per_completion_token"]
    assert basis["wall_per_prompt_token"] != basis["wall_per_completion_token"]
    assert "not_an_upper_bound" in feasibility["uncertainty"]
    assert feasibility["stress_cpu_seconds"] == pytest.approx(12647.206148452646)
    assert feasibility["stress_wall_seconds"] == pytest.approx(14571.38569318443)
    assert feasibility["go"] is True
    assert feasibility["positive_feasibility_wording"].startswith("feasibility uncertain")


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _manifest(evidence: Path) -> None:
    manifest = build_manifest(evidence)
    _write(evidence / "artifact_manifest.json", manifest)
    _write(
        evidence / "artifact_supermanifest.json",
        {
            "artifact_manifest_sha256": sha256_file(evidence / "artifact_manifest.json"),
            "evidence_anchors_sha256": sha256_file(evidence / "evidence_anchors.json"),
        },
    )


def _cost_block(preflight_wall: float = 0.1, preflight_cpu: float = 0.1) -> dict:
    zero = {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0}
    return {
        "schema_version": "hsr-micro-summary-cost-v1",
        "download": dict(zero),
        "preflight": {
            "wall_seconds": preflight_wall,
            "cpu_seconds": preflight_cpu,
            "tokens": 0,
            "bytes": 0,
        },
        "health": dict(zero),
        "eval": dict(zero),
        "repeat": dict(zero),
        "cache_hit": dict(zero),
        "scoring": dict(zero),
        "validation": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "finalization": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
        "human_labels": 0,
        "closure_semantics": (
            "validation/finalization are completed in the external post-seal cost closure; "
            "this sealed summary is not mutated after sealing"
        ),
    }


def _operations() -> dict:
    zero = {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0}
    return {
        "schema_version": "hsr-micro-operations-effort-v2",
        "measurement_t0_unix": time.time(),
        "preflight_wall_seconds": 0.1,
        "preflight_cpu_seconds": 0.1,
        "download": dict(zero),
        "health": dict(zero),
        "eval": dict(zero),
        "repeat": dict(zero),
        "cache_hit": dict(zero),
        "generation": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "model_calls": 0, "tokens": 0},
        "scoring": dict(zero),
        "validation": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "finalization": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
        "human_labels": 0,
    }


def _base_files(evidence: Path) -> None:
    evidence.mkdir(parents=True)
    protocol = sha256_file(REPO / "docs" / "HSR-MICRO-V1.md")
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
    audit_comparator_agreement = {}
    for name, output_rows in outputs.items():
        audit_vector = [
            bool(audit_strict_schema_valid(output) and audit_correct(task.initial_state, output))
            for task, output in zip(tasks, output_rows, strict=True)
        ]
        audit_comparator_agreement[name] = {
            "positions": len(audit_vector),
            "agree": sum(audit_vector[i] == bool(vectors[name][i]) for i in range(len(tasks))),
            "disagree": sum(audit_vector[i] != bool(vectors[name][i]) for i in range(len(tasks))),
            "mismatch_positions": [
                i for i in range(len(tasks)) if audit_vector[i] != bool(vectors[name][i])
            ],
        }
    _write(
        evidence / "control_vectors.json",
        {
            "comparator_counts": {k: sum(v) for k, v in vectors.items()},
            "audit_verifier_gold_agreement": {"disagree": 0},
            "audit_comparator_outcome_agreement": audit_comparator_agreement,
            "comparator_outputs": outputs,
            "comparator_correct_vectors": vectors,
        },
    )
    conformance = evaluate_conformance()
    mismatches = []
    for row in conformance["cases"]:
        if "text" not in row:
            row["audit_reference_agrees"] = True
            continue
        parsed = audit_strict_parse_completion(row["text"])
        row["audit_observed_parse"] = parsed is not None
        row["audit_observed_schema"] = audit_strict_schema_valid(parsed)
        row["audit_reference_agrees"] = (
            row["audit_observed_parse"] == row["observed_parse"]
            and row["audit_observed_schema"] == row["observed_schema"]
        )
        if not row["audit_reference_agrees"]:
            mismatches.append(row["id"])
    conformance["audit_reference_agreement"] = {
        "agree": len(conformance["cases"]) - len(mismatches),
        "disagree": len(mismatches),
        "mismatch_ids": mismatches,
    }
    conformance["pass"] = conformance["pass"] and not mismatches
    _write(evidence / "verifier_conformance.json", conformance)
    _write(evidence / "d030_d034_quarantine.json", quarantine_manifest())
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
    _write(evidence / "operations_effort.json", _operations())
    _write(
        evidence / "run_status.json",
        {"outcome_label": "INFEASIBLE_ENVIRONMENT", "generation_started": False},
    )
    _write(evidence / "summary.json", {"accuracy_scored": False, "cost": _cost_block()})
    _write(
        evidence / "evidence_anchors.json",
        {"freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json"), "chain_heads": {}},
    )
    _manifest(evidence)
    return evidence


def build_complete_mock_artifact(path: Path) -> Path:
    """Build a realistic synthetic complete artifact with no model inference.

    The completions are oracle/schema fixtures generated locally for mutation
    testing only. They include schema-valid errors, strict/lenient parse
    differences, cache/server/dispatch operational rows, and a repeat
    correctness change so validation exercises real endpoint arithmetic.
    """

    evidence = path / "evidence"
    tasks, rows, mapping = _base_files(evidence)
    row_to_pos = {row["row_id"]: row["suite_position"] for row in mapping}
    row_by_pos = {row["suite_position"]: row["row_id"] for row in mapping}
    eval_session = "20261208T000000Z-pid4101"
    repeat_session = "20261208T000100Z-pid4202"
    eval_started = time.time() - 2000.0

    def response_for(text: str, prompt_tokens: int, completion_tokens: int):
        response = {
            "id": "mock-local",
            "object": "chat.completion",
            "created": int(eval_started),
            "model": "qwen2.5-1.5b-instruct-q4_k_m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        raw = json.dumps(response).encode()
        return response, hashlib.sha256(raw).hexdigest(), len(raw)

    def make_completion(
        *,
        phase: str,
        row: dict,
        text: str,
        session: str,
        cache_state: str,
        key: str | None,
        order_index=None,
        repeat_slot=None,
        health_index=None,
        request_index: int,
    ) -> tuple[dict, dict, dict]:
        prompt_tokens = 100 + (request_index % 17)
        completion_tokens = max(1, len(text) // 4)
        response, wire_hash, wire_bytes = response_for(text, prompt_tokens, completion_tokens)
        completion = {
            "phase": phase,
            "order_index": order_index,
            "repeat_slot": repeat_slot,
            "row_id": row["row_id"],
            "health_index": health_index,
            "prompt_sha256": row.get("prompt_sha256"),
            "input_state_sha256": row.get("input_state_sha256"),
            "cache_key": key,
            "cache": cache_state,
            "wire_response_sha256": wire_hash,
            "wire_response_bytes": wire_bytes,
            "text": text,
            "finish_reason": "stop",
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            "session": session,
            "request_wall_seconds": 0.25,
            "request_cpu_seconds": 0.2,
            "loadavg_1m": 1.0,
            "cap_terminal_row": False,
        }
        server_payload = {
            "model": "qwen2.5-1.5b-instruct-q4_k_m",
            "session": session,
            "at": eval_started + 1.0 + request_index,
            "cache": cache_state,
            "key": key,
            "wall_s": 0.25,
            "cpu_s": 0.2,
            "usage": response["usage"],
            "temperature": 0.0,
            "max_tokens": 64,
            "loadavg_1m": 1.0,
            "threads": 2,
            "wire_response_sha256": wire_hash,
            "wire_response_bytes": wire_bytes,
        }
        cache_row = None
        if cache_state == "miss":
            cache_row = {
                "key": key,
                "model": "qwen2.5-1.5b-instruct-q4_k_m",
                "weights_sha256": MODEL_SHA256,
                "serving_fingerprint": sha256_json(SERVING_CONFIG),
                "session": session,
                "generated_at": eval_started + 1.0 + request_index,
                "response": response,
                "wire_response_sha256": wire_hash,
                "wire_response_bytes": wire_bytes,
            }
        return completion, server_payload, cache_row

    eval_payloads = []
    eval_server_payloads = []
    cache_rows = []
    dispatch_payloads = []
    request_index = 0

    # Three fixed health rows, then 180 eval rows in opaque generation order.
    for health_index, prompt in enumerate(HEALTH_PROMPTS):
        key = cache_key(MODEL_SHA256, prompt)
        completion, server_payload, cache_row = make_completion(
            phase="health",
            row={"row_id": f"health-{health_index}"},
            text='{"ok":true}',
            session=eval_session,
            cache_state="miss",
            key=key,
            health_index=health_index,
            request_index=request_index,
        )
        eval_payloads.append(completion)
        eval_server_payloads.append(server_payload)
        cache_rows.append(cache_row)
        request_index += 1
    health_payloads = eval_payloads
    eval_payloads = []

    bad_strict_lenient_order = 7
    missing_confidence_order = 13
    for order_index, row in enumerate(rows):
        pos = row_to_pos[row["row_id"]]
        answer = dict(tasks[pos].gold, confidence=0.5)
        if order_index % 10 == 0 and order_index != 0:
            answer["verdict"] = (
                "HOLD_REVIEW" if answer["verdict"] != "HOLD_REVIEW" else "BOOK_AS_IS"
            )
        if order_index == missing_confidence_order:
            answer.pop("confidence")
        text = json.dumps(answer, sort_keys=True)
        if order_index == bad_strict_lenient_order:
            text += "\ntrailing prose outside the object"
        key = cache_key(MODEL_SHA256, row["prompt"])
        completion, server_payload, cache_row = make_completion(
            phase="eval",
            row=row,
            text=text,
            session=eval_session,
            cache_state="miss",
            key=key,
            order_index=order_index,
            request_index=request_index,
        )
        eval_payloads.append(completion)
        eval_server_payloads.append(server_payload)
        cache_rows.append(cache_row)
        request_index += 1

    repeat_payloads = []
    repeat_server_payloads = []
    eval_by_id = {row["row_id"]: row for row in eval_payloads}
    eval_order_by_id = {row["row_id"]: row["order_index"] for row in eval_payloads}
    structurally_bad_orders = {bad_strict_lenient_order, missing_confidence_order}
    for slot, pos in enumerate(REPEAT_POSITIONS):
        row_id = row_by_pos[pos]
        first = eval_by_id[row_id]
        text = first["text"]
        first_order = eval_order_by_id[row_id]
        if slot == 0 and first_order not in structurally_bad_orders and first_order % 10 != 0:
            answer = json.loads(text)
            answer["verdict"] = (
                "HOLD_REVIEW" if answer["verdict"] != "HOLD_REVIEW" else "BOOK_AS_IS"
            )
            text = json.dumps(answer, sort_keys=True)
        source_input = {
            "row_id": row_id,
            "prompt_sha256": first["prompt_sha256"],
            "input_state_sha256": first["input_state_sha256"],
        }
        completion, server_payload, _cache_row = make_completion(
            phase="repeat",
            row=source_input,
            text=text,
            session=repeat_session,
            cache_state="off",
            key=None,
            order_index=first_order,
            repeat_slot=slot,
            request_index=request_index,
        )
        repeat_payloads.append(completion)
        repeat_server_payloads.append(server_payload)
        request_index += 1

    write_jsonl(evidence / "completions_health.jsonl", chain_payloads(health_payloads))
    write_jsonl(evidence / "completions_eval.jsonl", chain_payloads(eval_payloads))
    write_jsonl(evidence / "completions_repeat.jsonl", chain_payloads(repeat_payloads))
    write_jsonl(evidence / "server_calls.jsonl", chain_payloads(eval_server_payloads))
    write_jsonl(evidence / "repeat_server_calls.jsonl", chain_payloads(repeat_server_payloads))
    write_jsonl(evidence / "qwen15_hsr_micro.cache.jsonl", cache_rows)

    ordered_completions = health_payloads + eval_payloads + repeat_payloads
    for index, completion in enumerate(ordered_completions):
        cpu = 1.0 + index * 0.2
        wall = 1.0 + index * 0.25
        dispatch_payloads.append(
            {
                "phase": completion["phase"],
                "row_id": completion["row_id"],
                "request_index": index,
                "server_process_cpu_seconds_including_model_load_and_idle": cpu - 0.1,
                "client_process_cpu_seconds": 0.1,
                "generation_cpu_seconds": cpu,
                "generation_wall_seconds": wall,
                "aggregate_measurement_cpu_seconds_before_scoring": cpu + 0.2,
                "absolute_measurement_wall_seconds": wall,
                "cpu_cap_seconds": 21600.0,
                "wall_cap_seconds": 18000.0,
                "aggregate_cpu_cap_seconds": 24000.0,
                "absolute_wall_cap_seconds": 28800.0,
                "admission_cpu_reserve_seconds": 1260.0,
                "admission_wall_reserve_seconds": 610.0,
                "dispatch_refused": False,
            }
        )
    write_jsonl(evidence / "dispatch_accounting.jsonl", chain_payloads(dispatch_payloads))

    for name in (
        "eval_server.stdout",
        "eval_server.stderr",
        "repeat_server.stdout",
        "repeat_server.stderr",
        "driver.stdout",
        "driver.stderr",
    ):
        (evidence / name).write_text("")
    eval_exit = eval_started + 1000.0
    repeat_start = eval_exit + 1.0
    _write(
        evidence / "eval_server_launch.json",
        {
            "serving_fingerprint": sha256_json(SERVING_CONFIG),
            "hash_chain_log": True,
            "cache_enabled": True,
            "cache_paths": [str(evidence / "qwen15_hsr_micro.cache.jsonl")],
            "session": eval_session,
            "pid": 4101,
            "started_at": eval_started,
            "process_exited_at": eval_exit,
            "process_exit_status": -15,
            "final_process_tree_cpu_seconds_captured_before_reap": 120.0,
        },
    )
    # Repeat rows are timestamped after this launch in their operational
    # session; only ordering relative to eval exit is scientifically material.
    for row in repeat_server_payloads:
        row["at"] = repeat_start + row["at"] - eval_started
    write_jsonl(evidence / "repeat_server_calls.jsonl", chain_payloads(repeat_server_payloads))
    _write(
        evidence / "repeat_server_launch.json",
        {
            "serving_fingerprint": sha256_json(SERVING_CONFIG),
            "hash_chain_log": True,
            "cache_enabled": False,
            "cache_paths": [],
            "session": repeat_session,
            "pid": 4202,
            "started_at": repeat_start,
            "process_exited_at": repeat_start + 100.0,
            "process_exit_status": -15,
            "final_process_tree_cpu_seconds_captured_before_reap": 12.0,
        },
    )
    _write(
        evidence / "run_manifest.json",
        {
            "freeze_file_sha256": sha256_file(evidence / "protocol_freeze.json"),
            "conservative_feasibility": conservative_feasibility(),
            "leakage_scan": {"keys_pass": True, "value_scan_pass": True},
        },
    )
    operations = _operations()
    for phase, phase_rows in (
        ("health", health_payloads),
        ("eval", eval_payloads),
        ("repeat", repeat_payloads),
    ):
        operations[phase] = {
            "wall_seconds": sum(row["request_wall_seconds"] for row in phase_rows),
            "cpu_seconds": sum(row["request_cpu_seconds"] for row in phase_rows),
            "tokens": sum(row["token_usage"]["completion_tokens"] for row in phase_rows),
            "bytes": sum(row["wire_response_bytes"] for row in phase_rows),
        }
    operations["generation"] = {
        "wall_seconds": 180.0,
        "cpu_seconds": 140.0,
        "model_calls": 219,
        "tokens": sum(
            row["token_usage"]["completion_tokens"] for row in ordered_completions
        ),
    }
    _write(evidence / "operations_effort.json", operations)
    _write(
        evidence / "run_status.json",
        {
            "outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED",
            "generation_started": True,
            "generation_completed": True,
            "generation_wall_seconds": 180.0,
            "generation_cpu_seconds_including_model_load_idle_and_client": 140.0,
        },
    )
    # The primary scorer is used once here only to construct realistic mock
    # artifacts. Validation still reparses/rescores independently and mutation
    # tests alter copies of these synthetic rows.
    score(evidence)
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


def test_server_final_cpu_is_captured_before_reap():
    proc = subprocess.Popen(
        [sys.executable, "-c", "x=0\nwhile True:\n x+=1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        time.sleep(0.05)
        before = process_tree_cpu_seconds(proc.pid)
        final = terminate_and_capture_final_cpu(proc, timeout=5)
        assert before > 0
        assert final >= before
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_cost_closure_accounts_through_validation_bundle_sealing(tmp_path):
    evidence = build_fallback_artifact(tmp_path / "fallback")
    report_path = tmp_path / "validation_report.json"
    report = validate(evidence, report_path)
    assert report["pass"] is True
    evidence_seal_cost = tmp_path / "evidence-seal-cost.json"
    validation_seal_cost = tmp_path / "validation-seal-cost.json"
    now = time.time()
    _write(
        evidence_seal_cost,
        {"wall_seconds": 0.2, "cpu_seconds": 0.1, "ended_at_unix": now - 0.2},
    )
    _write(
        validation_seal_cost,
        {"wall_seconds": 0.3, "cpu_seconds": 0.2, "ended_at_unix": now},
    )
    before = {path.name: sha256_file(path) for path in evidence.iterdir() if path.is_file()}
    closure = close_costs(
        evidence,
        report_path,
        evidence_seal_cost,
        validation_seal_cost,
        tmp_path / "cost_closure.json",
    )
    after = {path.name: sha256_file(path) for path in evidence.iterdir() if path.is_file()}
    assert before == after
    assert closure["pass"] is True
    assert closure["categories"]["validation"]["cpu_seconds"] > 0
    assert closure["categories"]["finalization"]["cpu_seconds"] == pytest.approx(0.3)
    assert closure["cache_hit_is_subaccounting_not_additive"] is True
    assert closure["aggregate_measurement_cpu_seconds"] > 0
    assert closure["absolute_measurement_wall_seconds"] >= 0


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

    def refresh_manifest(evidence: Path, refresh_anchors: bool = False) -> None:
        if refresh_anchors:
            anchors = json.loads((evidence / "evidence_anchors.json").read_text())
            for chain_name in (
                "server_calls.jsonl",
                "repeat_server_calls.jsonl",
                "completions_health.jsonl",
                "completions_eval.jsonl",
                "completions_repeat.jsonl",
                "dispatch_accounting.jsonl",
                "cap_terminal_rows.jsonl",
            ):
                if not (evidence / chain_name).exists():
                    continue
                anchors["chain_heads"][chain_name] = verify_chain(
                    read_jsonl_local(evidence / chain_name)
                )[1]
            _write(evidence / "evidence_anchors.json", anchors)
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
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("repeat_in_eval")
    rechain_jsonl(
        target / "evidence" / "completions_eval.jsonl", lambda row: row | {"phase": "repeat"}
    )
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("malformed_scored_correct")

    def malformed(row):
        if row.get("order_index") == 0:
            row["text"] = "not json"
        return row

    rechain_jsonl(target / "evidence" / "completions_eval.jsonl", malformed)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("missing_confidence_scored_correct")

    def strip_confidence(row):
        if row.get("order_index") == 0:
            value = json.loads(row["text"])
            value.pop("confidence")
            row["text"] = json.dumps(value, sort_keys=True)
        return row

    rechain_jsonl(target / "evidence" / "completions_eval.jsonl", strip_confidence)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("altered_summary")
    _write(
        target / "evidence" / "summary.json",
        {"accuracy_scored": True, "counts": {"strict_contract_correct": 599}},
    )
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("altered_comparator")
    controls = json.loads((target / "evidence" / "control_vectors.json").read_text())
    controls["comparator_counts"]["consensus_amount_only"] = 361
    _write(target / "evidence" / "control_vectors.json", controls)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("stale_fingerprint")
    launch = json.loads((target / "evidence" / "eval_server_launch.json").read_text())
    launch["serving_fingerprint"] = "stale"
    _write(target / "evidence" / "eval_server_launch.json", launch)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("repeat_slot_zero_forgery")
    rechain_jsonl(
        target / "evidence" / "completions_repeat.jsonl", lambda row: row | {"repeat_slot": 0}
    )
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("repeat_order_forgery")

    def swap_repeat_identity(row):
        if row.get("repeat_slot") == 0:
            row["row_id"] = "row-" + "0" * 32
        return row

    rechain_jsonl(target / "evidence" / "completions_repeat.jsonl", swap_repeat_identity)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("wrong_health_row")
    rechain_jsonl(
        target / "evidence" / "completions_health.jsonl",
        lambda row: row | {"row_id": "health-forged"},
    )
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("false_endpoint")
    forged = json.loads((target / "evidence" / "summary.json").read_text())
    forged["endpoints"]["consensus_amount_only"]["model_minus_comparator_count"] += 1
    _write(target / "evidence" / "summary.json", forged)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("false_calibration")
    forged = json.loads((target / "evidence" / "summary.json").read_text())
    forged["calibration"]["mean_confidence"] = 0.99
    _write(target / "evidence" / "summary.json", forged)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("false_severity")
    forged = json.loads((target / "evidence" / "summary.json").read_text())
    forged["severity_cost"]["incorrect_weighted_mass"] = 0.0
    _write(target / "evidence" / "summary.json", forged)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("false_repeat_audit")
    forged = json.loads((target / "evidence" / "repeat_audit.json").read_text())
    forged["correctness_changes"] = 0
    _write(target / "evidence" / "repeat_audit.json", forged)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("wrong_cap_accounting")

    def inflate_cpu(row):
        if row.get("request_index") == 10:
            row["generation_cpu_seconds"] = row["cpu_cap_seconds"] + 1.0
        return row

    rechain_jsonl(target / "evidence" / "dispatch_accounting.jsonl", inflate_cpu)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("missing_cache_binding")
    (target / "evidence" / "qwen15_hsr_micro.cache.jsonl").write_text("")
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("corrupted_quarantine_inventory")
    quarantine = json.loads((target / "evidence" / "d030_d034_quarantine.json").read_text())
    quarantine["files"][0]["sha256"] = "0" * 64
    _write(target / "evidence" / "d030_d034_quarantine.json", quarantine)
    refresh_manifest(target / "evidence", refresh_anchors=True)
    assert verdict(target) is False

    target = copy_artifact("incorrect_manifest_expectations")
    manifest = json.loads((target / "evidence" / "artifact_manifest.json").read_text())
    manifest["artifact_expectations"]["always_required_fallback_or_complete"].append(
        "completions_eval.jsonl"
    )
    _write(target / "evidence" / "artifact_manifest.json", manifest)
    # Refreshing here would erase the mutation, so only repair the supermanifest
    # link to isolate the semantic expectation-matrix gate.
    _write(
        target / "evidence" / "artifact_supermanifest.json",
        {"artifact_manifest_sha256": sha256_file(target / "evidence" / "artifact_manifest.json")},
    )
    assert verdict(target) is False

    target = copy_artifact("terminal_row_incomplete")
    rows = read_jsonl_local(target / "evidence" / "completions_eval.jsonl")
    terminal_payload = dict(rows[-1]["payload"])
    write_jsonl(target / "evidence" / "cap_terminal_rows.jsonl", chain_payloads([terminal_payload]))
    write_jsonl(target / "evidence" / "completions_eval.jsonl", rows[:-1])
    refresh_manifest(target / "evidence", refresh_anchors=True)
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
