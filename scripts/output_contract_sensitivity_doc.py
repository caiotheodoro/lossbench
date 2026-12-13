# ruff: noqa: E402, E501
"""Generate the bounded zero-inference output-contract sensitivity document.

The canonical command is ``python scripts/output_contract_sensitivity_doc.py``.
``--check`` regenerates both derived files in a temporary directory and compares
bytes without rewriting them. This script performs no inference and never
mutates its stored inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# The documented validation command invokes ``python`` directly. On this
# repository the development interpreter/dependencies are managed by uv, so a
# bare system Python re-enters the local environment when one already exists.
# Focused tests and make targets create that environment through uv; this branch
# never installs or downloads anything.
_THIS_PYTHON = Path(sys.executable).resolve()
_VENV_PYTHON = (ROOT / ".venv" / "bin" / "python").resolve()
if (
    os.environ.get("LOSSBENCH_OCS_BOOTSTRAPPED") != "1"
    and _VENV_PYTHON.exists()
    and _THIS_PYTHON != _VENV_PYTHON
):
    try:
        import lossbench  # noqa: F401
    except ModuleNotFoundError:
        os.environ["LOSSBENCH_OCS_BOOTSTRAPPED"] = "1"
        venv_link = ROOT / ".venv" / "bin" / "python"
        os.execv(str(venv_link), [str(venv_link), str(Path(__file__).resolve()), *sys.argv[1:]])

from lossbench.eval.harness import domain_verifier, is_answer, is_blank_completion, parse_outcome
from lossbench.eval.oracle_free_harness import parse_exact_contract_object, validate_output_contract
from lossbench.generate import DOMAINS
from lossbench.scoring.h1_validity import load_suite_tasks
from lossbench.util.strict_json import strict_json_loads

SCHEMA = "lossbench.output-contract-sensitivity-doc.v1"
RUN_DIR = Path("artifacts/2026-12-05T003713-openai_compat-seed7-steps1")
OUT_DIR = Path("derived-artifacts/output-contract-sensitivity-seed7")
BASE_COMMIT = "cbbfc4742e003912fd4d90376744028a9fc363a4"
DECISION_ID = "D081"
H1_DIAGNOSTIC = "diagnostic_ineligible_at_modal_floor_no_h1_test"

EXPECTED_INPUTS = {
    "completions.jsonl": (
        "d8f7c002849a4f3c404030e640617000413ddd0d10f854f51e8dc00600cf677f",
        3_401_798,
    ),
    "h1_validity.json": (
        "411163292934ee1aa53ee4d422b1723a44402c492ea759e6e156ff9526a552c8",
        5_333,
    ),
    "format_audit.json": (
        "7c703f8e14585740f38867667b7fc1a976e743ea50d39e2caae8a7be29a400c7",
        728,
    ),
    "intervals.json": (
        "ebe3d5e1cd2edce50398b83de405e1f90fff451464bc485eba2384dd7b4968e4",
        45_439,
    ),
    "runconfig.json": (
        "f1bfdf04b77feb188bcbca5ed42c541ceb7cc58d05ca9c62f9f93619c3644c24",
        1_944,
    ),
    "server_calls.jsonl": (
        "7d8843520b23a12145d565a07aaa8e082f1cd3c6dafd5693c90dc15d222a6279",
        4_644_722,
    ),
    "artifact_manifest.json": (
        "d14816f0a17d13448728418b0ae7fbe190d0cfee551be4a72c8a2db972159553",
        2_820,
    ),
}

EXPECTED_MODULES = {
    "src/lossbench/eval/harness.py": "d4b58448ca31d1d6a3cf798aa0e22a1ad864055a21687f640a9e230e90e9a8ae",
    "src/lossbench/eval/oracle_free_harness.py": "55d537e233411b197f66005be4cfeae52a203bfd1d3eda1220909f324afe5e7d",
    "src/lossbench/util/strict_json.py": "80ecf83ab75981eedc820820b2a11f9604ee5914fcab9138f7c557c1cd4af619",
    "src/lossbench/generate/__init__.py": "4854dfa45896d2e3d63de4ee2b30906b8af36b91b52a942b0d8a239607fdc7a6",
    "src/lossbench/generate/prompt.py": "f029ca81364e4ba58cc9b14d46cd77ef6d65f29521823cc69165fc1b85cf7be8",
    "src/lossbench/generate/reconciliation.py": "4b18b8624941a4b19aaaadb7f11c101081ea25f648c085d9877b4dad7fbdd24e",
    "src/lossbench/generate/payment_repair.py": "2f978df489f8382f2f24e4a826ad53a0a5d591dca9c7fd78fbc1762077967fae",
    "src/lossbench/generate/settlement.py": "02d29e9e60bec9749bcdb8b14138d448af6be67fbd27bc701e46285b1d1ced68",
    "src/lossbench/extensions.py": "8116b998b88a7a731fc48ffabaf38dd76742056bbc1d195a41b273294ed1c669",
    "src/lossbench/schema.py": "64886c58eecbb17801f7e1ef5f3b2fa6bbcbe9c0f1f04f4aab01c22e6b000b75",
    "src/lossbench/metrics/h1.py": "fe29f10c052f915c1a2d9958da56ed34c7faff616951b578ae93deb1f6ede284",
    "src/lossbench/scoring/format_audit.py": "9461a39eea530c5c20abec957d8dab3a1bbd48e3f4280adbecf59ab5e1fbcf11",
    "src/lossbench/scoring/h1_validity.py": "21b00148e3991bc28f7e4e58d3e095822d89a629196f7a98b6a7dd0e440cba24",
}

EXPECTED_ROW_KEYS = [
    "arm",
    "cost",
    "error",
    "failed_attempt_charge",
    "finish_reason",
    "prompt_sha256",
    "provider_model",
    "seed",
    "step",
    "task_id",
    "text",
    "text_was_string",
    "token_usage",
    "usage_reported",
]

NONCLAIMS = [
    "not robustness, perturbation, paraphrase, adversarial-transform, repetition, hidden-signal, severity-tail, or hidden-state evidence",
    "not new inference, a fresh generation, an endpoint measurement, a model rerun, or endpoint-byte custody analysis",
    "not raw HTTP response-byte analysis",
    "not a new H1 verdict, H1 regrade, H1 rescue, bootstrap, statistical test, or confirmatory measurement",
    "not current-regime pass@1 or headline evidence",
    "not proof that either model generally can or cannot emit valid JSON",
    "not evidence about strong models, model-family ordering, external finance validity, production readiness, human/expert agreement, calibrated USD, or economically useful deployment",
    "not prompt-v3 exact-byte admission evidence",
    "not a justification for retry, repair, schema recovery, parser replacement, output-admission integration, or robustness-lane substitution",
    "not a mutation, weakening, or reinterpretation of frozen evidence",
    "lenient extraction never upgrades strict evidence",
    "raw strict admission never erases the historical protocol context",
    "parser sensitivity never restamps immutable legacy evidence",
]

READING_NAMES = (
    "historical_extraction_v2",
    "raw_exact_whole_text_json_v1_posthoc",
    "oracle_free_contract_v1_posthoc",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fail(message: str) -> None:
    raise ValueError(f"output-contract sensitivity input validation failed: {message}")


def verify_input_files(run_dir: Path = RUN_DIR) -> list[dict[str, Any]]:
    records = []
    for name, (expected_hash, expected_bytes) in EXPECTED_INPUTS.items():
        path = run_dir / name
        data = path.read_bytes()
        actual_hash = sha256_bytes(data)
        if actual_hash != expected_hash:
            fail(f"{name} sha256 {actual_hash} != pinned {expected_hash}")
        if len(data) != expected_bytes:
            fail(f"{name} byte count {len(data)} != pinned {expected_bytes}")
        records.append({"path": str(RUN_DIR / name), "sha256": actual_hash, "bytes": len(data)})
    return records


def verify_module_files() -> list[dict[str, Any]]:
    records = []
    for name, expected_hash in EXPECTED_MODULES.items():
        path = ROOT / name
        data = path.read_bytes()
        actual_hash = sha256_bytes(data)
        if actual_hash != expected_hash:
            fail(f"{name} sha256 {actual_hash} != pinned {expected_hash}")
        records.append({"path": name, "sha256": actual_hash, "bytes": len(data)})
    return records


def load_json_lines(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(strict_json_loads(line))
    return rows


def regenerated_tasks(runconfig: dict[str, Any]) -> list[Any]:
    return load_suite_tasks(runconfig)


def validate_rows(
    rows: list[dict[str, Any]], tasks: list[Any]
) -> dict[str, Any]:
    expected_keys = set(EXPECTED_ROW_KEYS)
    tasks_by_id = {task.id: task for task in tasks}
    task_ids = set(tasks_by_id)
    pairs: set[tuple[str, str]] = set()
    prompt_mismatches = 0
    bad_rows = []
    for index, row in enumerate(rows):
        if set(row) != expected_keys:
            bad_rows.append((index, "key inventory"))
            continue
        if row["seed"] != 1 or row["step"] != 0:
            bad_rows.append((index, "seed/step"))
        pair = (row["arm"], row["task_id"])
        if pair in pairs:
            bad_rows.append((index, "duplicate arm/task row"))
        pairs.add(pair)
        task = tasks_by_id.get(row["task_id"])
        if task is None:
            bad_rows.append((index, "unknown task"))
        elif sha256_text(task.prompt) != row["prompt_sha256"]:
            prompt_mismatches += 1
    if bad_rows:
        fail(f"completion row inventory/coverage errors at rows {bad_rows[:5]}")
    if prompt_mismatches:
        fail(f"{prompt_mismatches} completion rows do not bind to regenerated prompt hashes")
    counts = Counter(row["arm"] for row in rows)
    if len(rows) != 6_000 or sorted(counts.values()) != [3_000, 3_000] or len(counts) != 2:
        fail(f"completion row coverage {len(rows)} rows / {dict(counts)} is not 2 x 3000")
    missing = len(counts) * len(task_ids) - len(pairs)
    if missing:
        fail(f"completion rows missing {missing} arm/task pairs")
    unknown_pairs = sum(1 for _, task_id in pairs if task_id not in task_ids)
    if unknown_pairs:
        fail(f"completion rows contain {unknown_pairs} unknown arm/task pairs")
    return {
        "completion_rows": len(rows),
        "rows_per_arm": dict(sorted(counts.items())),
        "unique_arm_task_pairs": len(pairs),
        "duplicate_arm_task_rows": len(rows) - len(pairs),
        "missing_arm_task_rows": missing,
        "unknown_task_rows": unknown_pairs,
        "prompt_hash_mismatches": prompt_mismatches,
        "expected_row_keys": EXPECTED_ROW_KEYS,
        "all_rows_seed": 1,
        "all_rows_step": 0,
        "one_row_per_arm_task": True,
        "all_tasks_in_regenerated_manifest": True,
        "prompt_sha256_binding": "all_rows_match_regenerated_prompt_v2",
    }


def server_call_inventory(path: Path) -> dict[str, Any]:
    rows = load_json_lines(path)
    keys = sorted({key for row in rows for key in row})
    forbidden = sorted(set(keys) & {"body", "content", "response", "response_body", "text"})
    if forbidden:
        fail(f"server_calls contains response-content fields {forbidden}; stopping at custody boundary")
    return {
        "rows": len(rows),
        "top_level_keys": keys,
        "response_content_byte_fields_present": False,
        "use": "row count and top-level key inventory only; no endpoint-byte custody analysis",
    }


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def historical_pass(task: Any, row: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (extracted, answer_admitted, verifier_correct) for historical reading."""

    text = row.get("text") if row.get("text_was_string", True) else None
    if row.get("error") is not None or is_blank_completion(text) or not isinstance(text, str):
        return False, False, False
    parsed = parse_outcome(text)
    if not isinstance(parsed, dict):
        return False, False, False
    if not is_answer(parsed):
        return True, False, False
    return True, True, bool(domain_verifier(task, parsed))


def raw_exact_pass(task: Any, row: dict[str, Any]) -> tuple[bool, bool]:
    """Return (whole_text_object, verifier_correct) for raw exact reading."""

    text = row.get("text")
    if row.get("error") is not None or not isinstance(text, str):
        return False, False
    parsed = parse_exact_contract_object(text)
    if parsed is None:
        return False, False
    return True, bool(domain_verifier(task, parsed))


def contract_pass(task: Any, row: dict[str, Any]) -> tuple[bool, bool, bool, str | None]:
    """Return (parsed, admitted, verifier_correct, first_violation_code)."""

    text = row.get("text")
    if row.get("error") is not None or not isinstance(text, str):
        return False, False, False, None
    parsed = parse_exact_contract_object(text)
    if parsed is None:
        return False, False, False, None
    violation = validate_output_contract(task, parsed)
    if violation is not None:
        return True, False, False, violation.code
    return True, True, bool(domain_verifier(task, parsed)), None


def aggregate_readings(rows: list[dict[str, Any]], tasks: list[Any]) -> dict[str, Any]:
    by_id = {task.id: task for task in tasks}
    arms = sorted({row["arm"] for row in rows})
    readings: dict[str, Any] = {}
    for reading in READING_NAMES:
        readings[reading] = {"arms": {arm: {"rows": 0} for arm in arms}}

    contract_failures: dict[str, Counter[str]] = {arm: Counter() for arm in arms}
    for row in rows:
        task = by_id[row["task_id"]]
        arm = row["arm"]
        hist = readings["historical_extraction_v2"]["arms"][arm]
        raw = readings["raw_exact_whole_text_json_v1_posthoc"]["arms"][arm]
        contract = readings["oracle_free_contract_v1_posthoc"]["arms"][arm]
        for item in (hist, raw, contract):
            item["rows"] += 1

        extracted, answer_admitted, hist_correct = historical_pass(task, row)
        hist["parse_count"] = hist.get("parse_count", 0) + int(extracted)
        hist["answer_admission_count"] = hist.get("answer_admission_count", 0) + int(answer_admitted)
        hist["historical_extraction_verifier_correct"] = hist.get(
            "historical_extraction_verifier_correct", 0
        ) + int(hist_correct)

        raw_parsed, raw_correct = raw_exact_pass(task, row)
        raw["parse_count"] = raw.get("parse_count", 0) + int(raw_parsed)
        raw["admission_count"] = raw.get("admission_count", 0) + int(raw_parsed)
        raw["unschema_verifier_correct"] = raw.get("unschema_verifier_correct", 0) + int(
            raw_correct
        )

        parsed, admitted, contract_correct, reason = contract_pass(task, row)
        contract["parse_count"] = contract.get("parse_count", 0) + int(parsed)
        contract["contract_admission_count"] = contract.get("contract_admission_count", 0) + int(
            admitted
        )
        contract["contract_verifier_correct"] = contract.get("contract_verifier_correct", 0) + int(
            contract_correct
        )
        if reason is not None:
            contract_failures[arm][reason] += 1

    for arm in arms:
        hist = readings["historical_extraction_v2"]["arms"][arm]
        raw = readings["raw_exact_whole_text_json_v1_posthoc"]["arms"][arm]
        contract = readings["oracle_free_contract_v1_posthoc"]["arms"][arm]
        for item, count_keys in (
            (hist, ("parse_count", "answer_admission_count", "historical_extraction_verifier_correct")),
            (raw, ("parse_count", "admission_count", "unschema_verifier_correct")),
            (
                contract,
                ("parse_count", "contract_admission_count", "contract_verifier_correct"),
            ),
        ):
            for key in count_keys:
                item.setdefault(key, 0)
                item[f"{key}_rate"] = rate(item[key], item["rows"])
        contract["first_contract_failure_reason_counts"] = dict(sorted(contract_failures[arm].items()))
        contract["exact_json_parse_failure_count"] = contract["rows"] - contract["parse_count"]

    readings["historical_extraction_v2"]["reading"] = (
        "frozen extraction parser plus D008 answer predicate, scored by the existing domain verifier"
    )
    readings["raw_exact_whole_text_json_v1_posthoc"]["reading"] = (
        "duplicate-key/nonfinite-rejecting strict JSON over the entire stored logical text; "
        "root object required; no schema admission"
    )
    readings["oracle_free_contract_v1_posthoc"]["reading"] = (
        "raw exact parse followed by the existing canonical oracle-free output contract; "
        "post hoc arithmetic only"
    )
    return readings


def modal_floor_count(intervals: dict[str, Any]) -> int:
    h1 = intervals["h1"]
    modal = h1["arms"]["modal_constant"]
    count = round(float(modal["pass_rate"]) * int(h1["n_tasks"]))
    if count <= 0 or count >= int(h1["n_tasks"]):
        fail("committed modal-floor provenance does not yield an interior pass count")
    return count


def modal_floor_diagnostic(
    correct_counts: dict[str, int], floor_count: int
) -> dict[str, Any]:
    """The only authorized post hoc H1 gate diagnostic; never a verdict."""

    strict_clearance = {arm: count > floor_count for arm, count in correct_counts.items()}
    if all(strict_clearance.values()):
        fail("post hoc counts do not block at modal floor; later H1 gates are unauthorized")
    blocking = sorted(arm for arm, clear in strict_clearance.items() if not clear)
    return {
        "label": H1_DIAGNOSTIC,
        "arm_verifier_correct_counts": dict(sorted(correct_counts.items())),
        "modal_floor_pass_count": floor_count,
        "strictly_exceeds_modal_floor": dict(sorted(strict_clearance.items())),
        "blocking_arms": blocking,
        "basis": "first dispositive modal-floor gate only; strict pass-count inequality; no H1 test performed",
    }


def build_h1_block(
    intervals: dict[str, Any], readings: dict[str, Any]
) -> dict[str, Any]:
    h1 = intervals["h1"]
    pair = h1["pairs"][0]
    floor_count = modal_floor_count(intervals)
    raw_counts = {
        arm: values["unschema_verifier_correct"]
        for arm, values in readings["raw_exact_whole_text_json_v1_posthoc"]["arms"].items()
    }
    contract_counts = {
        arm: values["contract_verifier_correct"]
        for arm, values in readings["oracle_free_contract_v1_posthoc"]["arms"].items()
    }
    return {
        "committed_historical_h1": {
            "source_file": str(RUN_DIR / "intervals.json"),
            "source_sha256": EXPECTED_INPUTS["intervals.json"][0],
            "status": h1["status"],
            "pair": [pair["arm_a"], pair["arm_b"]],
            "verdict": pair["verdict"],
            "verdict_reason": pair["verdict_reason"],
            "modal_floor_reference_arm": "modal_constant",
            "modal_floor_pass_rate": h1["modal_floor_pass_rate"],
            "modal_floor_pass_count": floor_count,
            "provenance": "copied committed intervals.json values; the only actual H1 result",
        },
        "posthoc_gate_diagnostics": {
            "raw_exact_whole_text_json_v1_posthoc": modal_floor_diagnostic(raw_counts, floor_count),
            "oracle_free_contract_v1_posthoc": modal_floor_diagnostic(contract_counts, floor_count),
        },
    }


def lenient_crosscheck(h1_validity: dict[str, Any], format_audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_files": [str(RUN_DIR / "h1_validity.json"), str(RUN_DIR / "format_audit.json")],
        "source_sha256": [
            EXPECTED_INPUTS["h1_validity.json"][0],
            EXPECTED_INPUTS["format_audit.json"][0],
        ],
        "format_only_rescued": h1_validity["format_only_rescued"],
        "format_robust": h1_validity["format_robust"],
        "strict_lenient_pass_rates_equal_in_committed_annex_by_arm": {
            arm: bool(
                h1_validity["strict"]["arms"][arm]["pass_rate"]
                == h1_validity["lenient"]["arms"][arm]["pass_rate"]
            )
            for arm in sorted(format_audit["arms"])
        },
        "format_audit_pass_counts_equal_lenient_by_arm": {
            arm: bool(
                format_audit["arms"][arm]["pass_strict"]
                + format_audit["arms"][arm]["format_only"]
                == round(format_audit["arms"][arm]["lenient_pass_rate"] * format_audit["arms"][arm]["n"])
            )
            for arm in sorted(format_audit["arms"])
        },
        "no_answer_counts": {
            arm: format_audit["arms"][arm]["no_answer"] for arm in sorted(format_audit["arms"])
        },
        "note": "committed D011 representation-lenient diagnostic agreement copied as a cross-check only",
    }


def build_artifact(root: Path = ROOT) -> dict[str, Any]:
    run_dir = root / RUN_DIR
    input_records = verify_input_files(run_dir)
    module_records = verify_module_files()
    config = strict_json_loads((run_dir / "runconfig.json").read_text(encoding="utf-8"))
    if config.get("seed") != 7 or config.get("prompt_version") != 2 or config.get("n_tasks") != 3000:
        fail("runconfig is not the pinned finance-v1 seed-7 prompt-v2 3000-task suite")
    tasks = regenerated_tasks(config)
    rows = load_json_lines(run_dir / "completions.jsonl")
    coverage = validate_rows(rows, tasks)
    coverage["server_calls"] = server_call_inventory(run_dir / "server_calls.jsonl")
    h1_validity = strict_json_loads((run_dir / "h1_validity.json").read_text(encoding="utf-8"))
    format_audit = strict_json_loads((run_dir / "format_audit.json").read_text(encoding="utf-8"))
    intervals = strict_json_loads((run_dir / "intervals.json").read_text(encoding="utf-8"))
    readings = aggregate_readings(rows, tasks)
    readings["historical_extraction_v2"]["d011_representation_lenient_crosscheck"] = (
        lenient_crosscheck(h1_validity, format_audit)
    )

    manifest_dump = canonical_json([task.model_dump(mode="json") for task in tasks])
    order_dump = canonical_json([task.id for task in tasks])
    artifact = {
        "schema": SCHEMA,
        "status": "generated_zero_inference_documentation_only",
        "decision": DECISION_ID,
        "source": {
            "implementation_base_commit": BASE_COMMIT,
            "source_artifact_path": str(RUN_DIR),
            "input_files": input_records,
            "scientific_module_files": module_records,
        },
        "suite": {
            "suite_identity": "finance-v1",
            "seed": config["seed"],
            "prompt_version": config["prompt_version"],
            "n_tasks": len(tasks),
            "domains": list(DOMAINS),
            "task_manifest_sha256": sha256_text(manifest_dump),
            "task_manifest_hash_definition": "SHA-256 of UTF-8 canonical JSON for regenerated task objects in generation order",
            "task_order_sha256": sha256_text(order_dump),
            "task_order_hash_definition": "SHA-256 of UTF-8 canonical JSON list of regenerated task ids in generation order",
        },
        "coverage": coverage,
        "readings": readings,
        "h1_gate": build_h1_block(intervals, readings),
        "legacy_regime": {
            "measurement_status": "legacy_understamped_replay",
            "pass1_eligible": False,
            "headline_eligible": False,
            "basis": "immutable finance-v1 seed-7 legacy replay; parser sensitivity cannot restamp it",
        },
        "custody_boundary": {
            "custody_unit": "stored logical decoded completion text",
            "raw_output_meaning": "raw exact whole-text JSON admission of stored logical completion text only",
            "endpoint_response_bytes_available": False,
            "server_calls_use": "schema inventory only",
        },
        "nonclaims": NONCLAIMS,
        "provenance": {
            "zero_inference": True,
            "deterministic_documentation": True,
            "model_or_endpoint_contacted": False,
            "stored_inputs_mutated": False,
            "generated_markdown_source": "this JSON object only",
            "measurement_tuning_use": "forbidden",
        },
    }
    return artifact


def json_text(artifact: dict[str, Any]) -> str:
    return json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def cell(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def markdown_text(artifact: dict[str, Any]) -> str:
    """Render compact markdown exclusively from the supplied JSON object."""

    lines = [
        "# Output-contract sensitivity documentation",
        "",
        "Generated deterministically from the companion JSON. This document is legacy parser-sensitivity documentation over stored logical completion text, not a measurement.",
        "",
        "## Arm-by-reading aggregate table",
        "",
        "| arm | reading | rows | parse/admission | correctness count | correctness rate | correctness label |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    reading_order = READING_NAMES
    specs = {
        "historical_extraction_v2": (
            "parse_count",
            "answer_admission_count",
            "historical_extraction_verifier_correct",
        ),
        "raw_exact_whole_text_json_v1_posthoc": (
            "parse_count",
            "admission_count",
            "unschema_verifier_correct",
        ),
        "oracle_free_contract_v1_posthoc": (
            "parse_count",
            "contract_admission_count",
            "contract_verifier_correct",
        ),
    }
    for reading in reading_order:
        parse_key, admission_key, correct_key = specs[reading]
        for arm in sorted(artifact["readings"][reading]["arms"]):
            values = artifact["readings"][reading]["arms"][arm]
            pair_text = f"{values[parse_key]}/{values[admission_key]}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        arm,
                        reading,
                        cell(values["rows"]),
                        pair_text,
                        cell(values[correct_key]),
                        cell(values[f"{correct_key}_rate"]),
                        correct_key,
                    ]
                )
                + " |"
            )
    h1 = artifact["h1_gate"]
    historical = h1["committed_historical_h1"]
    lines.extend(
        [
            "",
            "## H1 gate table",
            "",
            "| item | pair | count facts | result/provenance |",
            "|---|---|---|---|",
            "| committed historical H1 | "
            + "/".join(historical["pair"])
            + " | modal floor pass count "
            + cell(historical["modal_floor_pass_count"])
            + " | copied historical verdict `"
            + historical["verdict"]
            + "`; "
            + historical["verdict_reason"]
            + " |",
        ]
    )
    for reading in ("raw_exact_whole_text_json_v1_posthoc", "oracle_free_contract_v1_posthoc"):
        diagnostic = h1["posthoc_gate_diagnostics"][reading]
        counts = diagnostic["arm_verifier_correct_counts"]
        count_text = ", ".join(f"{arm}: {count}" for arm, count in counts.items())
        lines.append(
            "| "
            + reading
            + " | "
            + "/".join(historical["pair"])
            + " | "
            + count_text
            + "; modal floor pass count "
            + cell(diagnostic["modal_floor_pass_count"])
            + " | `"
            + diagnostic["label"]
            + "`; no H1 test performed |"
        )
    lines.extend(
        [
            "",
            "## Custody and legacy warnings",
            "",
            "- Custody unit: `" + artifact["custody_boundary"]["custody_unit"] + "`.",
            "- Raw-output meaning: `" + artifact["custody_boundary"]["raw_output_meaning"] + "`.",
            "- Legacy regime: `" + artifact["legacy_regime"]["measurement_status"] + "`; pass@1 and headline eligibility are false.",
            "- Endpoint response bytes are not available and are not analyzed.",
            "",
            "## Mandatory nonclaims",
            "",
        ]
    )
    lines.extend(f"- {item}." for item in artifact["nonclaims"])
    lines.append("")
    return "\n".join(lines)


def write_outputs(output_dir: Path, artifact: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "output_contract_sensitivity.json").write_text(json_text(artifact), encoding="utf-8")
    (output_dir / "output_contract_sensitivity.md").write_text(
        markdown_text(artifact), encoding="utf-8"
    )


def check_outputs(root: Path = ROOT) -> bool:
    artifact = build_artifact(root)
    with tempfile.TemporaryDirectory(prefix="lossbench-ocs-check-") as temp:
        temp_dir = Path(temp)
        write_outputs(temp_dir, artifact)
        ok = True
        for name in ("output_contract_sensitivity.json", "output_contract_sensitivity.md"):
            expected = (temp_dir / name).read_bytes()
            actual = (root / OUT_DIR / name).read_bytes()
            if actual != expected:
                print(f"{OUT_DIR / name}: DIFFER")
                ok = False
            else:
                print(f"{OUT_DIR / name}: reproduced")
        return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify byte-stable regeneration")
    args = parser.parse_args(argv)
    if args.check:
        return 0 if check_outputs(ROOT) else 1
    write_outputs(ROOT / OUT_DIR, build_artifact(ROOT))
    print(f"wrote {OUT_DIR / 'output_contract_sensitivity.json'}")
    print(f"wrote {OUT_DIR / 'output_contract_sensitivity.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
