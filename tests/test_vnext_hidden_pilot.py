"""D030 pilot harness validation using synthetic/mock completions only.

No test in this file loads model weights or makes model inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments.vnext_hidden import (  # noqa: E402
    fetch_phi,
    render_pilot_card,
    score_pilot,
    validate_pilot,
)
from experiments.vnext_hidden.incomplete_forensics import (  # noqa: E402
    audit_incomplete_artifact,
    build_incomplete_cost_block,
)
from lossbench.vnext.hidden_state import (  # noqa: E402
    answer_from_evidence,
    generate_hidden_suite,
    state_signature,
)
from lossbench.vnext.pilot import (  # noqa: E402
    EVAL_SUITE_SHA256,
    HEALTH_PROMPTS,
    MODEL_SHA256,
    REPEAT_POSITIONS,
    answered_strict,
    cache_key,
    outcome_label,
    sha256_file,
    strict_parse_completion,
    write_jsonl,
)


def test_strict_json_rejects_repairs_duplicates_and_nonstandard_constants():
    assert strict_parse_completion('{"verdict":"BOOK_AS_IS"}') == {"verdict": "BOOK_AS_IS"}
    assert strict_parse_completion('{"a":1,"a":2}') is None
    assert strict_parse_completion('{"a":NaN}') is None
    assert strict_parse_completion('```json\n{"a":1}\n```') is None
    assert strict_parse_completion('noise {"a":1}') is None
    assert strict_parse_completion('[{"a":1}]') is None
    assert answered_strict({"verdict": "BOOK_AS_IS"}) is True
    assert answered_strict({"verdict": None}) is False
    assert answered_strict({"verdict": 1}) is False


def test_fixed_artifact_label_gates_are_absolute_and_repeat_sensitive():
    base = {
        "strict_parse_count": 600,
        "strict_correct_count": 400,
        "strict_parseable_correct": 400,
        "differences_count": {"explicit_lookup": 228, "naive_latest": 82},
    }
    assert (
        outcome_label(**base, repeat_correctness_changed=0)
        == "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
    )
    assert (
        outcome_label(**base, repeat_correctness_changed=1)
        == "FIXED_SUITE_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    )
    low_margin = dict(base, differences_count={"explicit_lookup": 228, "naive_latest": 56})
    assert (
        outcome_label(**low_margin, repeat_correctness_changed=0)
        == "EXPLICIT_LOOKUP_SEPARATION_ONLY"
    )
    below = dict(base, differences_count={"explicit_lookup": 228, "naive_latest": -57})
    assert outcome_label(**below, repeat_correctness_changed=0) == "BELOW_COMPARATOR_FIXED_ARTIFACT"
    absolute_gate_failure_both_margins_pass = dict(
        base,
        strict_correct_count=374,
        strict_parseable_correct=374,
        differences_count={"explicit_lookup": 57, "naive_latest": 57},
    )
    assert (
        outcome_label(**absolute_gate_failure_both_margins_pass, repeat_correctness_changed=0)
        == "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"
    )


def _mock_suites(monkeypatch):
    source = generate_hidden_suite(9101, 1)[0]
    tasks = []
    for index in range(600):
        task = source.model_copy(update={"id": f"mock:{index}", "seed": 7001 + index // 200})
        tasks.append(task)
    monkeypatch.setattr(
        score_pilot, "hidden_suites", lambda: ([source], {7001: tasks[:200]}, tasks)
    )
    monkeypatch.setattr(
        score_pilot,
        "suite_integrity",
        lambda _train, _eval: {
            "explicit_answer_key_tasks": 0,
            "train_eval_state_signature_overlap": 0,
            "train_eval_prompt_hash_overlap": 0,
            "unique_eval_state_signatures": 600,
            "unique_eval_prompt_hashes": 600,
            "eval_suite_sha256": EVAL_SUITE_SHA256,
            "train_suite_sha256": "train",
        },
    )
    explicit = [position < 172 for position in range(600)]
    naive = [position < 318 for position in range(600)]
    vectors = {
        "schema_only": [False] * 600,
        "modal_constant": [False] * 600,
        "explicit_lookup": explicit,
        "naive_latest": naive,
        "evidence_oracle": [True] * 600,
    }
    monkeypatch.setattr(score_pilot, "control_vectors", lambda _train, _eval: vectors)
    monkeypatch.setattr(score_pilot, "bootstrap_difference", lambda _m, _c: [0.0, 0.0])
    return tasks


def _completion(position: int, prompt: str, text: str, session: str) -> dict:
    key = cache_key(MODEL_SHA256, prompt)
    return {
        "arm": "phi-4-mini-instruct-q4_k_m",
        "suite_position": position,
        "task_id": f"mock:{position}",
        "prompt_sha256": "ph",
        "input_state_sha256": "ih",
        "cache_key": key,
        "expected_cache_key": key,
        "cache": "miss",
        "text": text,
        "finish_reason": "stop",
        "provider_model": "phi-4-mini-instruct-q4_k_m",
        "usage_reported": True,
        "token_usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "error": None,
        "session": session,
        "wall_seconds": 0.1,
        "cpu_seconds": 0.2,
    }


def _build_complete_mock_artifact(tmp_path: Path, monkeypatch):
    tasks = _mock_suites(monkeypatch)
    manifest_dir = tmp_path / "manifest"
    out = tmp_path / "artifact"
    manifest_dir.mkdir()
    out.mkdir()
    manifest_tasks = []
    eval_rows = []
    session = "eval-session"
    for position, task in enumerate(tasks):
        prompt = f"mock unique prompt {position}"
        prompt_hash = f"ph{position}"
        state_hash = state_signature(task.initial_state)
        manifest_tasks.append(
            {
                "suite_position": position,
                "task_id": task.id,
                "prompt": prompt,
                "prompt_sha256": prompt_hash,
                "input_state_sha256": state_hash,
            }
        )
        if position < 400:
            answer = answer_from_evidence(task.initial_state)
            text = json.dumps({**answer, "confidence": 0.9}, sort_keys=True)
        else:
            text = "{}"
        row = _completion(position, prompt, text, session)
        row["prompt_sha256"] = prompt_hash
        row["input_state_sha256"] = state_hash
        eval_rows.append(row)
    write_jsonl(manifest_dir / "tasks.jsonl", manifest_tasks)
    protocol_sha = sha256_file(REPO / "docs" / "VNEXT-HIDDEN-PILOT.md")
    manifest = {
        "protocol": {"sha256": protocol_sha},
        "generator": {"eval_suite_sha256": EVAL_SUITE_SHA256},
    }
    (manifest_dir / "manifest.json").write_text(json.dumps(manifest))
    write_jsonl(out / "completions_eval.jsonl", eval_rows)
    repeat_rows = []
    for position in REPEAT_POSITIONS:
        row = dict(eval_rows[position])
        row["session"] = "repeat-session"
        repeat_rows.append(row)
    write_jsonl(out / "completions_repeat.jsonl", repeat_rows)
    health_rows = []
    for index, prompt in enumerate(HEALTH_PROMPTS):
        row = _completion(None, prompt, '{"ok":true}', session)
        row["health_index"] = index
        health_rows.append(row)
    write_jsonl(out / "completions_health.jsonl", health_rows)
    (out / "run_status.json").write_text(
        json.dumps(
            {
                "outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED",
                "requests_completed": 663,
                "wall_seconds": 60.0,
                "server_cpu_seconds_observed": 120.0,
            }
        )
    )
    return tasks, manifest_dir, out, eval_rows, repeat_rows, health_rows


def test_score_once_and_render_card_on_mock_positive_artifact(tmp_path, monkeypatch):
    _, manifest_dir, out, *_ = _build_complete_mock_artifact(tmp_path, monkeypatch)
    summary = score_pilot.score(manifest_dir, out)
    assert summary["primary_outcome_label"] == "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
    assert summary["format"]["strict_correct_count"] == 400
    assert summary["repeat_audit"]["correctness_changed"] == 0
    assert summary["endpoints"]["naive_latest"]["difference_count"] == 82
    assert summary["power_table_planning_only"]["table"]["n_tasks"] == 600
    assert (
        summary["format"]["lenient_outcome_label_recompute"]["label"]
        == "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
    )
    card, machine = render_pilot_card.render(out)
    text = card.read_text()
    assert "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE" in text
    assert json.loads(machine.read_text())["outcome_label"].startswith(
        "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
    )


def test_format_limited_includes_lenient_label_change_trigger(tmp_path, monkeypatch):
    tasks, manifest_dir, out, eval_rows, _repeat_rows, _health_rows = _build_complete_mock_artifact(
        tmp_path, monkeypatch
    )
    for position in range(374, 400):
        eval_rows[position]["text"] = "{}"
    write_jsonl(out / "completions_eval.jsonl", eval_rows)
    answer = answer_from_evidence(tasks[0].initial_state)
    monkeypatch.setattr(score_pilot, "parse_outcome", lambda _text: dict(answer))
    summary = score_pilot.score(manifest_dir, out)
    assert summary["primary_outcome_label"] == "EXPLICIT_LOOKUP_SEPARATION_ONLY"
    recompute = summary["format"]["lenient_outcome_label_recompute"]
    assert recompute["label"] == "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
    assert recompute["would_change_primary_label"] is True
    assert summary["format_modifier"] == "FORMAT_LIMITED"
    assert summary["outcome_label"] == "EXPLICIT_LOOKUP_SEPARATION_ONLY+FORMAT_LIMITED"


def test_incomplete_artifact_validates_as_honest_no_evidence(tmp_path, monkeypatch):
    out = tmp_path / "incomplete"
    out.mkdir()
    protocol_sha = sha256_file(REPO / "docs" / "VNEXT-HIDDEN-PILOT.md")
    committed_manifest = json.loads(
        (
            REPO
            / "experiments"
            / "vnext_hidden"
            / "results"
            / "model_pilot_v0_phi4mini"
            / "run_manifest.json"
        ).read_text()
    )
    (out / "run_manifest.json").write_text(
        json.dumps(
            {
                "protocol": {"sha256": protocol_sha},
                "generator": {"eval_suite_sha256": EVAL_SUITE_SHA256},
                "code_provenance": committed_manifest["code_provenance"],
            }
        )
    )
    cost = build_incomplete_cost_block(
        out, recording_wall_seconds=0.001, recording_cpu_seconds=0.001
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "vnext-hidden-pilot-summary-v1.0",
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "accuracy_scored": False,
                "failure_interpretation": "synthetic stop-rule test",
                "cost": cost,
            }
        )
    )
    (out / "run_status.json").write_text(
        json.dumps(
            {
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "no_resume": True,
                "server_cpu_seconds_observed": 0.0,
            }
        )
    )
    (out / "predownload_disk_provenance.json").write_text(
        json.dumps({"direct_measurement_available": False, "unrecoverable_post_hoc": True})
    )
    (out / "preinference_mock_test_provenance.json").write_text(
        json.dumps({"direct_log_available": False, "unrecoverable_post_hoc": True})
    )
    monkeypatch.setattr(sys, "argv", ["validate_pilot.py", str(out), "--require-zero-model-calls"])
    validate_pilot.main()
    validation = json.loads((out / "validation.json").read_text())
    assert validation["pass"] is True
    card, _machine = render_pilot_card.render(out)
    assert "No accuracy claim" in card.read_text()


def test_fetch_phi_writes_direct_predownload_disk_artifact_and_stops(tmp_path, monkeypatch):
    out = tmp_path / "weights.gguf"
    record = tmp_path / "download_phi.json"
    monkeypatch.setattr(
        fetch_phi.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=100, used=99, free=1),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["fetch_phi.py", "--out", str(out), "--record", str(record)],
    )
    with pytest.raises(SystemExit) as excinfo:
        fetch_phi.main()
    assert excinfo.value.code == 1
    predownload = json.loads((tmp_path / "download_phi_predownload_disk.json").read_text())
    assert predownload["free_bytes"] == 1
    assert predownload["gate_pass"] is False
    download = json.loads(record.read_text())
    assert download["error"] == "pre-download disk gate failed"
    assert not out.exists()


def test_committed_d030_audit_classifies_terminal_row_and_cpu_deviation():
    artifact = REPO / "experiments" / "vnext_hidden" / "results" / "model_pilot_v0_phi4mini"
    result = audit_incomplete_artifact(artifact, REPO)
    assert result["counts"]["eval_rows"] == 402
    assert result["counts"]["server_rows"] == 406
    assert result["counts"]["terminal_unmirrored_rows"] == 1
    assert result["checks"]["server_log_order_terminal_aware"]["pass"] is True
    assert result["artifact_integrity_pass"] is True
    assert result["protocol_exact_pass"] is False
    assert result["pass"] is False
    summary = json.loads((artifact / "summary.json").read_text())
    assert summary["outcome_label"] == "INCOMPLETE_NO_MODEL_EVIDENCE"
    assert summary["accuracy_scored"] is False
    assert "endpoints" not in summary
    assert "format" not in summary
    assert not (artifact / "task_outcomes.jsonl").exists()
    cpu = result["checks"]["generation_cpu_cap_exact"]["detail"]
    assert cpu["observed_cpu_seconds"] == 41457.790000000015
    assert cpu["cpu_seconds_over_cap"] == 57.790000000015425


def test_committed_card_discloses_audit_failure_and_terminal_row_exactly():
    artifact = REPO / "experiments" / "vnext_hidden" / "results" / "model_pilot_v0_phi4mini"
    text = (artifact / "pilot_card.md").read_text()
    assert "Supplementary operational audit pass: `False`" in text
    assert "Audit artifact integrity / protocol exactness: `True` / `False`" in text
    assert "57.790000000015425" in text
    assert "suite position `402`" in text
    assert "never scored" in text
    machine = json.loads((artifact / "pilot_card.json").read_text())
    assert machine["outcome_label"] == "INCOMPLETE_NO_MODEL_EVIDENCE"
    assert machine["operational_audit_pass"] is False
    assert machine["cpu_seconds_over_cap"] == 57.790000000015425


def test_eval_complete_repeat_incomplete_is_registered_incomplete(tmp_path, monkeypatch):
    out = tmp_path / "incomplete"
    out.mkdir()
    (out / "run_manifest.json").write_text(json.dumps({"protocol": {"sha256": "x"}}))
    (out / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "vnext-hidden-pilot-summary-v1.0",
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "accuracy_scored": False,
                "failure_interpretation": "synthetic repeat interruption",
            }
        )
    )
    (out / "run_status.json").write_text(
        json.dumps({"outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE", "no_resume": True})
    )
    write_jsonl(out / "completions_eval.jsonl", [{"suite_position": i} for i in range(600)])
    forensic_pass = {
        "checks": {},
        "artifact_integrity_pass": True,
        "protocol_exact_pass": True,
        "protocol_deviations": [],
        "counts": {"eval_rows": 600, "repeat_rows": 0},
    }
    monkeypatch.setattr(validate_pilot, "audit_incomplete_artifact", lambda *_args: forensic_pass)
    monkeypatch.setattr(sys, "argv", ["validate_pilot.py", str(out), "--require-zero-model-calls"])
    validate_pilot.main()
    validation = json.loads((out / "validation.json").read_text())
    assert validation["checks"]["incomplete_not_scored"]["pass"] is True
    assert validation["pass"] is True


def test_mock_artifact_passes_repeat_and_cache_interlock_validation(tmp_path, monkeypatch):
    tasks, manifest_dir, out, eval_rows, repeat_rows, health_rows = _build_complete_mock_artifact(
        tmp_path, monkeypatch
    )
    score_pilot.score(manifest_dir, out)
    # Manifest copied by scoring; add the registered suite key expected by validation.
    manifest = json.loads((out / "run_manifest.json").read_text())
    manifest["generator"] = {"eval_suite_sha256": EVAL_SUITE_SHA256}
    (out / "run_manifest.json").write_text(json.dumps(manifest))

    server_rows = []
    cache_rows = []
    for index, row in enumerate(health_rows + eval_rows):
        server_rows.append(
            {
                "session": "eval-session",
                "cache": "miss",
                "key": row["cache_key"],
                "wall_s": 0.1,
                "cpu_s": 0.2,
                "at": 1000 + index,
            }
        )
        cache_rows.append(
            {
                "key": row["cache_key"],
                "serving_fingerprint": "fp",
                "session": "eval-session",
                "response": {
                    "model": "phi-4-mini-instruct-q4_k_m",
                    "choices": [{"message": {"content": row["text"]}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            }
        )
    write_jsonl(out / "server_calls.jsonl", server_rows)
    write_jsonl(out / "phi.cache.jsonl", cache_rows)
    write_jsonl(
        out / "repeat_server_calls.jsonl",
        [
            {
                "session": "repeat-session",
                "cache": "miss",
                "key": row["cache_key"],
                "wall_s": 0.1,
                "cpu_s": 0.2,
                "at": 2000 + index,
            }
            for index, row in enumerate(repeat_rows)
        ],
    )
    (out / "eval_server_launch.json").write_text(
        json.dumps(
            {
                "session": "eval-session",
                "pid": 10,
                "started_at": 900,
                "cache_enabled": True,
                "cache_initially_empty": True,
                "cache_bound_to_serving_config": True,
                "n_ctx": 2048,
                "threads": 4,
                "argv": ["serve.py", "--cache", "phi.cache.jsonl"],
            }
        )
    )
    (out / "repeat_server_launch.json").write_text(
        json.dumps(
            {
                "session": "repeat-session",
                "pid": 20,
                "started_at": 1900,
                "cache_enabled": False,
                "cache_bound_to_serving_config": True,
                "cache_paths": [],
                "argv": ["serve.py"],
            }
        )
    )
    (out / "preflight.json").write_text(
        json.dumps(
            {
                "outcome_label": "PREFLIGHT_PASS",
                "context": {"tasks": 600, "failing_tasks": 0},
                "environment_fingerprint": {
                    "python": "3.11",
                    "platform": "linux",
                    "cpu": {"model_name": "mock"},
                    "llama_cpp_version": "0.3.38",
                    "llama_shared_libraries": {"libllama.so": {"sha256": "x"}},
                    "pip_freeze": "llama-cpp-python==0.3.38",
                },
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["validate_pilot.py", str(out), "--require-zero-model-calls"])
    validate_pilot.main()
    validation = json.loads((out / "validation.json").read_text())
    assert validation["pass"] is True
    assert validation["cost"]["model_calls"] == 0
