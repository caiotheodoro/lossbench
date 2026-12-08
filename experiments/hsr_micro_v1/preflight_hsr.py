"""HSR-micro direct pre-download/pre-inference gates. Never performs generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.hsr_micro_audit import (  # noqa: E402
    audit_answer,
    audit_correct,
    audit_strict_parse_completion,
    audit_strict_schema_valid,
    audit_beneficiary_overlap,
)
from lossbench.vnext.hsr_micro_conformance import evaluate_conformance  # noqa: E402
from lossbench.vnext.hsr_micro import (  # noqa: E402
    CONTRACT_WITNESS_TOKEN_LIMIT,
    CONTRACT_WITNESSES,
    CONTROL_NAMES,
    DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
    DISK_FREE_BEFORE_DOWNLOAD_BYTES,
    EVAL_SUITE_SHA256,
    EXPECTED_COMPARATOR_COUNTS,
    MAX_TOKENS,
    MODEL_BYTES,
    MODEL_FILE,
    MODEL_LICENSE,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    MODEL_SHA256,
    MODEL_URL,
    N_CTX,
    PREFLIGHT_WALL_CAP_SECONDS,
    PROMPT_TOKEN_CEILING,
    REPEAT_POSITIONS,
    SCENARIOS,
    SERVER_ADDRESS_SPACE_RLIMIT_BYTES,
    SERVING_CONFIG,
    TRAIN_SUITE_SHA256,
    atomic_write_json,
    comparator_correct_vectors,
    conservative_feasibility,
    file_manifest_entry,
    generation_manifest_rows,
    hidden_suites,
    incomplete_summary,
    sha256_file,
    sha256_json,
    suite_integrity,
    utc_now,
    write_jsonl,
)

QUARANTINE_RESULT_DIRS = [
    Path("experiments/vnext_hidden/results/model_pilot_v0_phi4mini"),
    Path("experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini"),
    Path("experiments/vnext_hidden_v1/validation/model_pilot_v1_phi4mini"),
]

# Filename classes are metadata, not file content. Every class is included only
# because its schema can carry the binding-language categories: completion text,
# correctness outcomes, lenient parses, finish reasons, output-content
# diagnostics, or content-adjacent diagnostics. Hashing bytes for integrity is
# permitted; semantic inspection remains forbidden.
QUARANTINE_EXACT_FILENAMES = {
    "completions_eval.jsonl": "completion text and finish/output evidence",
    "completions_health.jsonl": "completion text and finish/output evidence",
    "completions_repeat.jsonl": "completion text and finish/output evidence",
    "phi.cache.jsonl": "cached raw completions",
    "server_calls.jsonl": "raw response/finish/output-adjacent evidence",
    "repeat_server_calls.jsonl": "raw response/finish/output-adjacent evidence",
    "cap_crossing_row.json": "terminal completion/output-adjacent evidence",
    "cap_terminal_rows.jsonl": "terminal completion/output-adjacent evidence",
    "validation.json": "correctness outcomes and output diagnostics",
    "validation_report.json": "correctness outcomes and output diagnostics",
    "validation_manifest.json": "validation outcome/provenance diagnostics",
    "pilot_card.md": "correctness outcomes and output diagnostics",
    "pilot_card.json": "correctness outcomes and output diagnostics",
    "summary.json": "correctness outcomes and lenient diagnostics",
    "task_outcomes.jsonl": "correctness outcomes and lenient diagnostics",
    "repeat_audit.json": "correctness/repeat outcome diagnostics",
    "operational_audit.json": "content-adjacent operational diagnostics",
    "final_checks.json": "content-adjacent operational diagnostics",
    "orchestrator_result.json": "content-adjacent operational diagnostics",
}
QUARANTINE_SUFFIXES = {
    ".stdout": "output-content-adjacent diagnostic log",
    ".stderr": "output-content-adjacent diagnostic log",
    ".log": "output-content-adjacent diagnostic log",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def command_text(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        return None


def environment_fingerprint() -> dict[str, Any]:
    import llama_cpp

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "llama_cpp_version": llama_cpp.__version__,
        "llama_cpp_file": llama_cpp.__file__,
        "gcc_version": command_text(["gcc", "--version"]),
        "gxx_version": command_text(["g++", "--version"]),
        "cmake_version": command_text(["cmake", "--version"]),
    }


def memory_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def audit_conformance_cases(conformance: dict[str, Any]) -> list[str]:
    """Independently audit parser/schema and overlap conformance rows.

    Overlap rows deliberately have no ``text`` key. They are arithmetic vectors,
    not completions, and are recomputed with the audit-side implementation rather
    than trusted through a marker.
    """

    mismatches = []
    for row in conformance["cases"]:
        if "expected_overlap" in row:
            audit_overlap = audit_beneficiary_overlap(row["overlap_left"], row["overlap_right"])
            row["audit_observed_overlap"] = audit_overlap
            row["audit_reference_agrees"] = (
                audit_overlap == row["expected_overlap"] == row["observed_overlap"]
            )
        else:
            audit_parsed = audit_strict_parse_completion(row["text"])
            row["audit_observed_parse"] = audit_parsed is not None
            row["audit_observed_schema"] = audit_strict_schema_valid(audit_parsed)
            row["audit_reference_agrees"] = (
                row["audit_observed_parse"] == row["observed_parse"]
                and row["audit_observed_schema"] == row["observed_schema"]
            )
        if not row["audit_reference_agrees"]:
            mismatches.append(row["id"])
    return mismatches


def suite_integrity_gate_failures(integrity: dict[str, Any]) -> list[str]:
    """Explicit independent gates for every registered fixed-suite integrity fact."""

    failures = []
    if (
        integrity.get("eval_state_sha256") != EVAL_SUITE_SHA256
        or integrity.get("train_state_sha256") != TRAIN_SUITE_SHA256
    ):
        failures.append("fixed suite hash mismatch")
    for key in (
        "train_eval_state_signature_overlap",
        "train_eval_prompt_hash_overlap",
        "train_eval_case_reference_overlap",
    ):
        if integrity.get(key) != 0:
            failures.append(f"{key} is nonzero")
    for key in (
        "unique_eval_case_references",
        "unique_eval_state_signatures",
        "unique_eval_prompt_hashes",
        "unique_eval_witness_multiset_signatures",
    ):
        if integrity.get(key) != 180:
            failures.append(f"{key} is not 180")
    if integrity.get("explicit_answer_key_tasks") != 0:
        failures.append("explicit answer-key material count is nonzero")
    return failures


def child_rlimit_proof() -> dict[str, Any]:
    """Prove the server address-space rlimit can be set in an unprivileged child."""

    program = (
        "import resource,json;"
        f"resource.setrlimit(resource.RLIMIT_AS,({SERVER_ADDRESS_SPACE_RLIMIT_BYTES},"
        f"{SERVER_ADDRESS_SPACE_RLIMIT_BYTES}));"
        "print(json.dumps(resource.getrlimit(resource.RLIMIT_AS)))"
    )
    try:
        output = subprocess.check_output(
            [sys.executable, "-c", program], text=True, timeout=10
        ).strip()
        soft, hard = json.loads(output)
        return {
            "cap_bytes": SERVER_ADDRESS_SPACE_RLIMIT_BYTES,
            "child_soft_bytes": soft,
            "child_hard_bytes": hard,
            "pass": soft == SERVER_ADDRESS_SPACE_RLIMIT_BYTES
            and hard == SERVER_ADDRESS_SPACE_RLIMIT_BYTES,
        }
    except (subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
        return {
            "cap_bytes": SERVER_ADDRESS_SPACE_RLIMIT_BYTES,
            "pass": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def tokenized_counts(
    weights: Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any], list[int]]:
    """Tokenize exact chat input while intercepting before any forward evaluation."""

    from llama_cpp import Llama

    class Capture(RuntimeError):
        def __init__(self, tokens: list[int]) -> None:
            self.tokens = tokens
            super().__init__("captured before model forward evaluation")

    llm = Llama(
        model_path=str(weights),
        n_ctx=N_CTX,
        n_threads=2,
        n_threads_batch=2,
        verbose=False,
        seed=0,
    )
    original = llm.create_completion

    def capture(prompt, **_kwargs):  # noqa: ANN001, ANN202
        tokens = (
            llm.tokenize(prompt.encode("utf-8"), special=True)
            if isinstance(prompt, str)
            else list(prompt)
        )
        raise Capture(tokens)

    counts = []
    llm.create_completion = capture
    try:
        for row in rows:
            try:
                llm.create_chat_completion(
                    messages=[{"role": "user", "content": row["prompt"]}],
                    temperature=0.0,
                    max_tokens=1,
                )
            except Capture as caught:
                tokens = caught.tokens
            else:
                raise RuntimeError("token interception failed; refusing to continue")
            counts.append(
                {
                    "row_id": row["row_id"],
                    "order_index": row["order_index"],
                    "prompt_sha256": row["prompt_sha256"],
                    "prompt_tokens": len(tokens),
                    "total_with_completion_budget": len(tokens) + MAX_TOKENS,
                    "fits_n_ctx": len(tokens) + MAX_TOKENS <= N_CTX,
                }
            )
    finally:
        llm.create_completion = original
    witness_counts = [
        len(llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))
        for text in CONTRACT_WITNESSES
    ]
    template = llm.metadata.get("tokenizer.chat_template", "")
    metadata = {
        "chat_format_selected_by_llama": llm.chat_format,
        "template_sha256": sha256_text(template),
        "eos_token_id": llm.token_eos(),
        "bos_token_id": llm.token_bos(),
        "method": "exact chat preprocessing with create_completion intercepted before any forward evaluation",
    }
    return counts, metadata, witness_counts


def quarantine_manifest() -> dict[str, Any]:
    """Inventory the full D030/D034 binding-language surface without semantic inspection."""

    entries = {}
    for relative_dir in QUARANTINE_RESULT_DIRS:
        base = ROOT / relative_dir
        names = set(QUARANTINE_EXACT_FILENAMES)
        if base.exists():
            for path in base.iterdir():
                if not path.is_file():
                    continue
                if path.name in QUARANTINE_EXACT_FILENAMES or any(
                    path.name.endswith(suffix) for suffix in QUARANTINE_SUFFIXES
                ):
                    names.add(path.name)
        for name in sorted(names):
            path = base / name
            reason = QUARANTINE_EXACT_FILENAMES.get(name)
            if reason is None:
                reason = next(
                    (why for suffix, why in QUARANTINE_SUFFIXES.items() if name.endswith(suffix)),
                    "binding-language output/correctness diagnostic surface",
                )
            exists = path.exists() and path.is_file()
            entries[str(path.relative_to(ROOT))] = {
                "path": str(path.relative_to(ROOT)),
                "measurement": "D030" if "vnext_hidden/results" in str(path) else "D034",
                "binding_category": reason,
                "exists": exists,
                "bytes": path.stat().st_size if exists else None,
                "sha256": sha256_file(path) if exists else None,
                "content_inspected": False,
            }
    files = [entries[key] for key in sorted(entries)]
    return {
        "schema_version": "d030-d034-quarantine-v2",
        "binding_rule": (
            "D030/D034 completion text, correctness outcomes, lenient parses, finish reasons, "
            "output-content diagnostics, and content-adjacent diagnostics may not be inspected or used "
            "for HSR-micro design, implementation, debugging, mock fixtures, prompt/parser/comparator/cap "
            "selection, or outcome-dependent tuning. Only pre-enumerated operational facts are allowed."
        ),
        "inventory_method": (
            "directory-entry filename classification plus byte count and SHA-256 integrity hashing only; "
            "no completion, outcome, parse, finish, diagnostic, or semantic content was inspected"
        ),
        "attestation": "HSR-micro mock completions are synthetic and are not paraphrases of D030/D034 outputs.",
        "files": files,
        "created_at": utc_now(),
    }


PREINFERENCE_IMMUTABLE_FILES = [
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
    "d030_d034_quarantine.json",
    "run_manifest.json",
    "run_status_preinference.json",
    "summary_preinference.json",
    "operations_effort_preinference.json",
    "evidence_anchors_preinference.json",
    "artifact_manifest_preinference.json",
    "artifact_supermanifest_preinference.json",
]
GENERATION_RAW_MUTABLE_FILES = [
    "completions_health.jsonl",
    "completions_eval.jsonl",
    "completions_repeat.jsonl",
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "dispatch_accounting.jsonl",
    "qwen15_hsr_micro.cache.jsonl",
    "operations_effort_working.json",
    "eval_server_launch.json",
    "repeat_server_launch.json",
    "eval_server.stdout",
    "eval_server.stderr",
    "repeat_server.stdout",
    "repeat_server.stderr",
    "driver.stdout",
    "driver.stderr",
]
TERMINAL_ROW_CONDITIONAL = ["cap_terminal_rows.jsonl"]
POSTRUN_COMPLETION_FILES = [
    "run_status.json",
    "operations_effort.json",
    "summary.json",
    "task_outcomes.jsonl",
    "repeat_audit.json",
]
FINAL_SEALED_FILES = [
    "evidence_anchors.json",
    "artifact_manifest.json",
    "artifact_supermanifest.json",
]
VALIDATION_BUNDLE_FILES = ["validation_report.json", "validation_manifest.json"]
EXPECTED_ARTIFACT_MATRIX = {
    "immutable_preinference_required_always": PREINFERENCE_IMMUTABLE_FILES,
    "raw_mutable_only_after_generation_start": GENERATION_RAW_MUTABLE_FILES,
    "required_only_when_terminal_cap_row_occurred": TERMINAL_ROW_CONDITIONAL,
    "postrun_completion_files": POSTRUN_COMPLETION_FILES,
    "final_sealed_once_after_scoring_before_validation": FINAL_SEALED_FILES,
    "fallback_terminal_no_generation": {
        "required_exactly": PREINFERENCE_IMMUTABLE_FILES,
        "forbidden": GENERATION_RAW_MUTABLE_FILES
        + TERMINAL_ROW_CONDITIONAL
        + POSTRUN_COMPLETION_FILES
        + FINAL_SEALED_FILES,
    },
    "complete_terminal_after_sealing": {
        "required": PREINFERENCE_IMMUTABLE_FILES
        + GENERATION_RAW_MUTABLE_FILES
        + POSTRUN_COMPLETION_FILES
        + FINAL_SEALED_FILES,
        "conditional": TERMINAL_ROW_CONDITIONAL,
    },
    "separate_validation_bundle_not_inside_evidence": VALIDATION_BUNDLE_FILES,
    "absence_semantics": (
        "a terminal pre-inference fallback contains exactly the immutable pre-inference files; "
        "postrun/final names are absent rather than duplicated or mutated. Generation-start files "
        "are absent because zero generation was authorized. In a complete sealed artifact, immutable "
        "pre-inference files coexist with postrun files and final sealed manifests; preinference "
        "files are never rewritten."
    ),
}
ALLOWED_EVIDENCE_CLASSES = {"raw evidence", "derived evidence", "operational provenance"}


def build_manifest(evidence: Path) -> dict[str, Any]:
    roles = {
        "protocol_freeze.json": ("freeze-root-copy", "operational provenance"),
        "predownload_environment.json": ("direct predownload gate", "raw evidence"),
        "preuse_weights_verification.json": (
            "direct weights verification",
            "raw evidence",
        ),
        "preinference_harness.json": (
            "pre-inference harness proof",
            "operational provenance",
        ),
        "mock_tests.log": ("raw mock-only test log", "raw evidence"),
        "download_poststate.json": ("download/post-verification state", "raw evidence"),
        "post_preflight_environment.json": (
            "post-preflight machine/cache state",
            "raw evidence",
        ),
        "preflight_context.json": (
            "tokenizer-only context and contract audit",
            "operational provenance",
        ),
        "cache_prestate.json": ("cache prestate attestation", "raw evidence"),
        "generation_input.jsonl": ("opaque generation input", "raw evidence"),
        "repeat_input.jsonl": ("opaque repeat input", "raw evidence"),
        "control_vectors.json": ("fixed comparator vectors", "derived evidence"),
        "verifier_conformance.json": ("parser/schema conformance", "derived evidence"),
        "d030_d034_quarantine.json": ("binding quarantine attestation", "operational provenance"),
        "evidence_anchors.json": ("freeze-root and chain-head anchors", "operational provenance"),
        "run_manifest.json": ("run configuration and freeze binding", "operational provenance"),
        "operations_effort.json": ("effort accounting", "operational provenance"),
        "run_status.json": ("run status", "operational provenance"),
        "summary.json": ("scientific/fallback summary", "derived evidence"),
        "completions_health.jsonl": ("hash-chained raw health completions", "raw evidence"),
        "completions_eval.jsonl": ("hash-chained raw eval completions", "raw evidence"),
        "completions_repeat.jsonl": ("hash-chained raw repeat completions", "raw evidence"),
        "server_calls.jsonl": ("hash-chained eval server call log", "raw evidence"),
        "repeat_server_calls.jsonl": (
            "hash-chained repeat server call log",
            "raw evidence",
        ),
        "dispatch_accounting.jsonl": (
            "pre-dispatch cap accounting snapshots",
            "raw evidence",
        ),
        "cap_terminal_rows.jsonl": ("classified cap-terminal rows", "raw evidence"),
        "qwen15_hsr_micro.cache.jsonl": ("first-response cache", "raw evidence"),
        "eval_server_launch.json": ("eval server launch manifest", "operational provenance"),
        "repeat_server_launch.json": ("repeat server launch manifest", "operational provenance"),
        "eval_server.stdout": ("eval server stdout", "raw evidence"),
        "eval_server.stderr": ("eval server stderr", "raw evidence"),
        "repeat_server.stdout": ("repeat server stdout", "raw evidence"),
        "repeat_server.stderr": ("repeat server stderr", "raw evidence"),
        "driver.stdout": ("driver stdout", "raw evidence"),
        "driver.stderr": ("driver stderr", "raw evidence"),
        "task_outcomes.jsonl": ("primary scored task outcomes", "derived evidence"),
        "repeat_audit.json": ("repeat stability audit", "derived evidence"),
    }
    roles.update(
        {
            "run_status_preinference.json": (
                "immutable pre-inference authorization/failure status",
                "operational provenance",
            ),
            "summary_preinference.json": (
                "immutable provisional pre-inference summary",
                "derived evidence",
            ),
            "operations_effort_preinference.json": (
                "immutable pre-inference effort accounting",
                "operational provenance",
            ),
            "operations_effort_working.json": (
                "mutable generation-phase effort accounting",
                "operational provenance",
            ),
            "evidence_anchors_preinference.json": (
                "immutable pre-inference freeze anchor",
                "operational provenance",
            ),
            "artifact_manifest_preinference.json": (
                "immutable pre-inference artifact manifest",
                "operational provenance",
            ),
            "artifact_supermanifest_preinference.json": (
                "immutable pre-inference artifact supermanifest",
                "operational provenance",
            ),
            "artifact_manifest.json": ("final artifact manifest", "operational provenance"),
            "artifact_supermanifest.json": (
                "final artifact supermanifest",
                "operational provenance",
            ),
        }
    )
    rows = []
    for path in sorted(evidence.iterdir()):
        if not path.is_file() or path.name in {
            "artifact_manifest.json",
            "artifact_supermanifest.json",
        }:
            continue
        role, cls = roles.get(path.name, ("unclassified", "unexpected"))
        rows.append(file_manifest_entry(path, evidence, role, cls))
    expectations = json.loads(json.dumps(EXPECTED_ARTIFACT_MATRIX))
    return {
        "schema_version": "hsr-micro-artifact-manifest-v1",
        "created_at": utc_now(),
        "self_hash_excluded": True,
        "artifact_expectations": expectations,
        "files": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--freeze-file", type=Path, required=True)
    parser.add_argument("--harness-report", type=Path, required=True)
    parser.add_argument("--mock-test-log", type=Path, required=True)
    parser.add_argument("--no-inference", action="store_true", required=True)
    args = parser.parse_args()
    measurement_t0_unix = time.time()
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    evidence = args.evidence_dir
    evidence.mkdir(parents=True, exist_ok=True)
    if any(evidence.iterdir()):
        raise SystemExit("evidence directory must start empty")

    failure = None
    label = None
    disk = shutil.disk_usage(ROOT)
    mem = memory_available()
    exists = args.weights.exists()
    download_required = not exists
    predownload = {
        "schema_version": "hsr-micro-predownload-environment-v1",
        "created_at": utc_now(),
        "weight_path": str(args.weights),
        "weight_path_exists": exists,
        "download_required": download_required,
        "disk_free_bytes": disk.free,
        "memory_available_bytes": mem,
        "disk_gate": "6 GiB required before download and 2 GiB after; existing hash-valid file is never copied",
        "memory_gate_bytes": 6 * 1024**3,
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
        "gate_pass": mem >= 6 * 1024**3 and (exists or disk.free >= DISK_FREE_BEFORE_DOWNLOAD_BYTES),
    }
    atomic_write_json(evidence / "predownload_environment.json", predownload)
    if not predownload["gate_pass"]:
        failure, label = "predownload disk/memory gate failed", "INFEASIBLE_ENVIRONMENT"

    verification = {
        "schema_version": "hsr-micro-preuse-weights-verification-v1",
        "created_at": utc_now(),
        "path": str(args.weights),
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "file": MODEL_FILE,
        "exact_resolve_url": MODEL_URL,
        "retrieval_mode": "pre-existing local path" if exists else "required file absent; no fallback model",
        "exists": exists,
        "sha256": None,
        "bytes": None,
        "sha256_matches": False,
        "bytes_match": False,
        "download_performed": False,
        "license": {
            "spdx_id_as_published_with_repository": MODEL_LICENSE,
            "source": "license identity frozen in the protocol/model-repository publication metadata",
            "local_license_file_available": False,
            "local_license_file_sha256": None,
            "verification_boundary": (
                "no license text/file was locally available to hash; provenance is the frozen "
                "repository/license identity rather than an independently refetched license document"
            ),
        },
    }
    if exists:
        verification["sha256"] = sha256_file(args.weights)
        verification["bytes"] = args.weights.stat().st_size
        verification["sha256_matches"] = verification["sha256"] == MODEL_SHA256
        verification["bytes_match"] = verification["bytes"] == MODEL_BYTES
    atomic_write_json(evidence / "preuse_weights_verification.json", verification)
    postdownload = {
        "schema_version": "hsr-micro-download-poststate-v1",
        "created_at": utc_now(),
        "download_required": download_required,
        "download_performed": False,
        "weight_path_exists": exists,
        "weight_sha256": verification["sha256"],
        "weight_bytes": verification["bytes"],
        "disk_free_bytes_after": shutil.disk_usage(ROOT).free,
        "memory_available_bytes_after": memory_available(),
        "post_state_gate_pass": exists
        and verification["sha256_matches"]
        and verification["bytes_match"]
        and shutil.disk_usage(ROOT).free >= DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
    }
    atomic_write_json(evidence / "download_poststate.json", postdownload)
    if failure is None and not postdownload["post_state_gate_pass"]:
        failure, label = (
            "pinned weights hash/bytes or post-weights disk gate verification failed"
        ), "INFEASIBLE_ENVIRONMENT"

    freeze_copy = evidence / "protocol_freeze.json"
    freeze_doc: dict[str, Any] | None = None
    harness_doc: dict[str, Any] | None = None
    if not args.freeze_file.exists():
        if failure is None:
            failure, label = "external protocol freeze file is missing", "INSTRUMENT_INVALID"
    else:
        freeze_copy.write_bytes(args.freeze_file.read_bytes())
        try:
            freeze_doc = json.loads(args.freeze_file.read_text())
        except json.JSONDecodeError:
            if failure is None:
                failure, label = "external protocol freeze file is malformed", "INSTRUMENT_INVALID"
    if not args.harness_report.exists():
        if failure is None:
            failure, label = "pre-inference harness report is missing", "INSTRUMENT_INVALID"
    else:
        (evidence / "preinference_harness.json").write_bytes(args.harness_report.read_bytes())
        try:
            harness_doc = json.loads(args.harness_report.read_text())
        except json.JSONDecodeError:
            if failure is None:
                failure, label = "pre-inference harness report is malformed", "INSTRUMENT_INVALID"
    if not args.mock_test_log.exists():
        if failure is None:
            failure, label = "pre-inference mock-test log is missing", "INSTRUMENT_INVALID"
    else:
        (evidence / "mock_tests.log").write_bytes(args.mock_test_log.read_bytes())

    if failure is None:
        freeze_problems = []
        if freeze_doc is None:
            freeze_problems.append("freeze JSON unavailable")
        else:
            try:
                current_head = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip()
            except (FileNotFoundError, subprocess.CalledProcessError):
                current_head = ""
            if freeze_doc.get("freeze_valid") is not True:
                freeze_problems.append("freeze_valid is not true")
            if freeze_doc.get("freeze_commit") != current_head:
                freeze_problems.append("freeze commit does not equal current HEAD")
            if freeze_doc.get("clean_tree_at_freeze_write") is not True:
                freeze_problems.append("freeze tree was not clean")
            if freeze_doc.get("missing_harness_files"):
                freeze_problems.append("freeze harness files are missing")
            protocol_sha = sha256_file(ROOT / "docs" / "HSR-MICRO-V1.md")
            if freeze_doc.get("root_of_trust", {}).get("protocol_sha256") != protocol_sha:
                freeze_problems.append("protocol hash mismatch")
            for relative, expected in freeze_doc.get("harness_files", {}).items():
                path = ROOT / relative
                if (
                    not path.exists()
                    or sha256_file(path) != expected.get("sha256")
                    or path.stat().st_size != expected.get("bytes")
                ):
                    freeze_problems.append(f"harness file mismatch: {relative}")
            if freeze_doc.get("mock_test_report", {}).get("sha256") != sha256_file(
                args.harness_report
            ):
                freeze_problems.append("freeze does not bind the supplied mock-test report")
        if harness_doc is None:
            freeze_problems.append("harness report JSON unavailable")
        else:
            if harness_doc.get("pass") is not True:
                freeze_problems.append("mock-only harness report did not pass")
            if harness_doc.get("mock_only") is not True:
                freeze_problems.append("harness report is not marked mock-only")
            if harness_doc.get("model_inference") != 0:
                freeze_problems.append("harness report model inference count is nonzero")
            if harness_doc.get("exit_code") != 0:
                freeze_problems.append("mock test command exit code is nonzero")
            if harness_doc.get("mutation_gates", {}).get("pass") is not True:
                freeze_problems.append("mutation gates did not pass")
            if args.mock_test_log.exists() and harness_doc.get("log_sha256") != sha256_file(
                args.mock_test_log
            ):
                freeze_problems.append("mock-test log hash mismatch")
        if args.mock_test_log.exists() and args.mock_test_log.stat().st_size == 0:
            freeze_problems.append("mock-test log is empty")
        if freeze_problems:
            failure, label = "; ".join(freeze_problems), "INSTRUMENT_INVALID"

    train, _by_seed, eval_tasks = hidden_suites()
    integrity = suite_integrity(train, eval_tasks)
    comparator_wall0 = time.perf_counter()
    comparator_cpu0 = time.process_time()
    vectors, outputs = comparator_correct_vectors(train, eval_tasks)
    comparator_wall_cpu = {
        "wall_seconds": time.perf_counter() - comparator_wall0,
        "cpu_seconds": time.process_time() - comparator_cpu0,
        "model_calls": 0,
        "note": "deterministic comparator cost measured inside preflight before any generation",
    }
    counts = {name: sum(vector) for name, vector in vectors.items()}
    audit_gold_mismatches = [
        index
        for index, task in enumerate(eval_tasks)
        if audit_answer(task.initial_state) != task.gold
    ]
    audit_comparator_agreement = {}
    for name in CONTROL_NAMES:
        output_rows = outputs.get(name, [])
        audit_vector = [
            bool(
                index < len(output_rows)
                and audit_strict_schema_valid(output_rows[index])
                and audit_correct(task.initial_state, output_rows[index])
            )
            for index, task in enumerate(eval_tasks)
        ]
        audit_comparator_agreement[name] = {
            "positions": len(audit_vector),
            "agree": sum(
                audit_vector[index] == bool(vectors[name][index])
                for index in range(len(eval_tasks))
            ),
            "disagree": sum(
                audit_vector[index] != bool(vectors[name][index])
                for index in range(len(eval_tasks))
            ),
            "mismatch_positions": [
                index
                for index in range(len(eval_tasks))
                if audit_vector[index] != bool(vectors[name][index])
            ],
        }
    conformance = evaluate_conformance()
    conformance_mismatches = audit_conformance_cases(conformance)
    conformance["audit_reference_agreement"] = {
        "agree": len(conformance["cases"]) - len(conformance_mismatches),
        "disagree": len(conformance_mismatches),
        "mismatch_ids": conformance_mismatches,
    }
    conformance["pass"] = conformance["pass"] and not conformance_mismatches
    atomic_write_json(evidence / "verifier_conformance.json", conformance)
    control_doc = {
        "schema_version": "hsr-micro-control-vectors-v1",
        "created_at": utc_now(),
        "integrity": integrity,
        "comparator_counts": counts,
        "expected_comparator_counts": EXPECTED_COMPARATOR_COUNTS,
        "comparator_outputs": outputs,
        "comparator_correct_vectors": vectors,
        "audit_verifier_gold_agreement": {
            "agree": 180 - len(audit_gold_mismatches),
            "disagree": len(audit_gold_mismatches),
            "mismatch_positions": audit_gold_mismatches,
        },
        "audit_comparator_outcome_agreement": audit_comparator_agreement,
        "comparator_runtime": comparator_wall_cpu,
        "construct_limitations": [
            "consensus_amount_only is a non-oracle partial programmatic floor, not the strongest possible program",
            "evidence_oracle is circular as validation but dominates accuracy and marginal dollar cost",
            "comparator implementation/runtime cost is reported descriptively and is not a positive gate",
            "the suite is self-oracled and synthetic; exact disjointness is not semantic decontamination",
        ],
    }
    atomic_write_json(evidence / "control_vectors.json", control_doc)
    instrument_failures = suite_integrity_gate_failures(integrity)
    if counts != EXPECTED_COMPARATOR_COUNTS:
        instrument_failures.append("comparator count mismatch")
    if audit_gold_mismatches:
        instrument_failures.append("audit verifier/reference gold disagreement")
    if any(row["disagree"] for row in audit_comparator_agreement.values()):
        instrument_failures.append("audit verifier/reference comparator disagreement")
    if not conformance["pass"]:
        instrument_failures.append("verifier conformance corpus failure")
    if failure is None and instrument_failures:
        failure, label = "; ".join(instrument_failures), "INSTRUMENT_INVALID"

    rows, mapping = generation_manifest_rows(eval_tasks)
    write_jsonl(evidence / "generation_input.jsonl", rows)
    by_position = {row["suite_position"]: row for row in mapping}
    generation_by_id = {row["row_id"]: row for row in rows}
    repeat_rows = []
    for repeat_slot, position in enumerate(REPEAT_POSITIONS):
        row_id = by_position[position]["row_id"]
        source = generation_by_id[row_id]
        repeat_rows.append(
            {
                "repeat_slot": repeat_slot,
                "row_id": row_id,
                "prompt": source["prompt"],
                "prompt_sha256": source["prompt_sha256"],
                "input_state_sha256": source["input_state_sha256"],
            }
        )
    write_jsonl(evidence / "repeat_input.jsonl", repeat_rows)
    forbidden_keys = {
        "suite_position",
        "task_id",
        "scenario",
        "gold",
        "severity",
        "verifier",
        "comparator",
    }
    forbidden_value_substrings = ["hidden_reconciliation_v0", *SCENARIOS]
    serialized_rows = [json.dumps(row, sort_keys=True) for row in rows]
    leakage_scan = {
        "keys_pass": not any(forbidden_keys & set(row) for row in rows),
        "value_scan_pass": not any(
            forbidden in serialized
            for serialized in serialized_rows
            for forbidden in forbidden_value_substrings
        ),
        "forbidden_value_substrings": forbidden_value_substrings,
        "note": (
            "positions and semantic task ids are absent; row ids are opaque hashes and order is a fixed "
            "keyed permutation. Decimal substrings inside opaque hexadecimal ids are coincidence, not "
            "semantic encoding, so the value scan targets semantic task/scenario strings rather than digits."
        ),
        "generation_input_sha256_rows": sha256_json(rows),
        "position_mapping_sha256_not_shipped_to_driver": sha256_json(mapping),
    }
    if failure is None and not (
        leakage_scan["keys_pass"] and leakage_scan["value_scan_pass"]
    ):
        failure, label = "generation-input key/value answer-key leakage scan failed", "INSTRUMENT_INVALID"

    cache_path = evidence / "qwen15_hsr_micro.cache.jsonl"
    cache_prestate = {
        "schema_version": "hsr-micro-cache-prestate-v1",
        "created_at": utc_now(),
        "cache_path": str(cache_path),
        "exists": cache_path.exists(),
        "bytes": cache_path.stat().st_size if cache_path.exists() else 0,
        "directory_listing_sha256": sha256_text(
            "\n".join(sorted(p.name for p in evidence.iterdir()))
        ),
        "pass": not cache_path.exists() or cache_path.stat().st_size == 0,
        "eval_cache_enabled": True,
        "repeat_cache_enabled": False,
    }
    atomic_write_json(evidence / "cache_prestate.json", cache_prestate)
    if failure is None and not cache_prestate["pass"]:
        failure, label = "eval cache prestate is not empty", "INSTRUMENT_INVALID"

    rlimit_proof = child_rlimit_proof()
    context = {
        "schema_version": "hsr-micro-preflight-context-v1",
        "created_at": utc_now(),
        "not_run_reason": None,
        "serving_config": SERVING_CONFIG,
        "server_address_space_rlimit_child_proof": rlimit_proof,
        "ram_enforcement_boundary": (
            "RLIMIT_AS is a hard child address-space cap; RSS tripwires are one-second "
            "polling measurements, not hard containment"
        ),
        "environment_fingerprint": environment_fingerprint() if failure is None else None,
    }
    if failure is None and not rlimit_proof["pass"]:
        failure, label = "server address-space rlimit child proof failed", "INFEASIBLE_ENVIRONMENT"
    if failure is None:
        try:
            counts_rows, template, witness_counts = tokenized_counts(args.weights, rows)
            context.update(
                {
                    "chat_template": template,
                    "contract_witnesses": {
                        "token_counts": witness_counts,
                        "limit_each": CONTRACT_WITNESS_TOKEN_LIMIT,
                        "pass": all(
                            count <= CONTRACT_WITNESS_TOKEN_LIMIT for count in witness_counts
                        ),
                        "exact_sha256": [sha256_text(text) for text in CONTRACT_WITNESSES],
                    },
                    "context": {
                        "n_ctx": N_CTX,
                        "completion_budget_tokens": MAX_TOKENS,
                        "tasks": len(counts_rows),
                        "prompt_token_sum": sum(row["prompt_tokens"] for row in counts_rows),
                        "max_prompt_tokens": max(row["prompt_tokens"] for row in counts_rows),
                        "max_total_with_completion_budget": max(
                            row["total_with_completion_budget"] for row in counts_rows
                        ),
                        "failing_tasks": sum(not row["fits_n_ctx"] for row in counts_rows),
                        "rows": counts_rows,
                    },
                }
            )
            if not context["contract_witnesses"]["pass"]:
                failure, label = "contract witness exceeds 56 tokens", "INSTRUMENT_INVALID"
            elif context["context"]["failing_tasks"]:
                failure, label = "prompt plus 64 tokens exceeds n_ctx", "INFEASIBLE_ENVIRONMENT"
        except Exception as exc:  # fail closed; preflight is measurement evidence
            context["environment_fingerprint"] = None
            context["not_run_reason"] = (
                f"tokenizer-only preflight exception: {type(exc).__name__}: {exc}"
            )
            failure, label = "tokenizer-only preflight failed", "INFEASIBLE_ENVIRONMENT"
    else:
        context["not_run_reason"] = failure
    atomic_write_json(evidence / "preflight_context.json", context)

    measured_max_prompt_tokens = int(
        context.get("context", {}).get("max_prompt_tokens") or PROMPT_TOKEN_CEILING
    )
    feasibility = conservative_feasibility(measured_max_prompt_tokens)
    feasibility["machine_at_preflight"] = {
        "logical_cpus": os.cpu_count(),
        "memory_available_bytes": mem,
        "disk_free_bytes": disk.free,
        "loadavg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    }
    post_preflight_disk_free = shutil.disk_usage(ROOT).free
    post_preflight_memory_available = memory_available()
    if failure is None and post_preflight_disk_free < DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES:
        failure = "post-preflight disk free gate failed"
        label = "INFEASIBLE_ENVIRONMENT"
    if time.perf_counter() - wall0 > PREFLIGHT_WALL_CAP_SECONDS:
        failure = "preflight wall cap exceeded"
        label = "INFEASIBLE_ENVIRONMENT"
    if failure is None and not feasibility["go"]:
        failure = "conservative heavy-tailed CPU feasibility gate failed"
        label = "INFEASIBLE_ENVIRONMENT"

    atomic_write_json(evidence / "d030_d034_quarantine.json", quarantine_manifest())
    run_manifest = {
        "schema_version": "hsr-micro-run-manifest-v1",
        "created_at": utc_now(),
        "protocol": {"path": "docs/HSR-MICRO-V1.md"},
        "freeze_file_sha256": sha256_file(args.freeze_file) if args.freeze_file.exists() else None,
        "model": {"id": "qwen2.5-1.5b-instruct-q4_k_m", "sha256": MODEL_SHA256, "bytes": MODEL_BYTES},
        "suite": {"eval_sha256": EVAL_SUITE_SHA256, "train_sha256": TRAIN_SUITE_SHA256},
        "leakage_scan": leakage_scan,
        "conservative_feasibility": feasibility,
        "quarantine_binding": True,
    }
    atomic_write_json(evidence / "run_manifest.json", run_manifest)

    if label is None:
        label = "PREFLIGHT_PASS_GENERATION_AUTHORIZED"
        reason = "all pre-inference gates pass"
    else:
        reason = failure or label
    status = {
        "schema_version": "hsr-micro-run-status-v1",
        "outcome_label": label,
        "reason": reason,
        "generation_started": False,
        "generation_authorized": label == "PREFLIGHT_PASS_GENERATION_AUTHORIZED",
        "created_at": utc_now(),
    }
    atomic_write_json(evidence / "run_status_preinference.json", status)
    summary = incomplete_summary(
        reason,
        label
        if label != "PREFLIGHT_PASS_GENERATION_AUTHORIZED"
        else "PREFLIGHT_PASS_GENERATION_AUTHORIZED",
    )
    summary["conservative_feasibility"] = feasibility
    summary["construct_limitations"] = control_doc["construct_limitations"]
    summary["cost"] = {
        "schema_version": "hsr-micro-summary-cost-v1",
        "download": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "preflight": {
            "wall_seconds": time.perf_counter() - wall0,
            "cpu_seconds": time.process_time() - cpu0,
            "tokens": 0,
            "bytes": 0,
        },
        "health": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "eval": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "repeat": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "cache_hit": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "scoring": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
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
    atomic_write_json(evidence / "summary_preinference.json", summary)
    operations = {
        "schema_version": "hsr-micro-operations-effort-v2",
        "measurement_t0_unix": measurement_t0_unix,
        "measurement_t0_note": "absolute measurement wall clock starts at the first preflight execution after freeze",
        "preflight_wall_seconds": time.perf_counter() - wall0,
        "preflight_cpu_seconds": time.process_time() - cpu0,
        "download": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "health": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "eval": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "repeat": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "cache_hit": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "tokens": 0, "bytes": 0},
        "generation": {"wall_seconds": 0.0, "cpu_seconds": 0.0, "model_calls": 0, "tokens": 0},
        "scoring": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "validation": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "finalization": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
        "cost_closure": "measured externally after final validation-bundle sealing; see close_costs.py",
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
        "human_labels": 0,
        "operator_implementation_effort": "not represented by process time; reported qualitatively in implementation documentation",
    }
    # Immutable pre-inference lifecycle copy: this file is never rewritten after
    # generation starts. The final operations_effort.json is a distinct postrun
    # sealed artifact, so the two lifecycle phases never share a mutable file.
    atomic_write_json(evidence / "operations_effort_preinference.json", operations)
    atomic_write_json(
        evidence / "post_preflight_environment.json",
        {
            "schema_version": "hsr-micro-post-preflight-environment-v1",
            "created_at": utc_now(),
            "disk_free_bytes": post_preflight_disk_free,
            "disk_free_after_weights_preflight_gate_bytes": DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
            "disk_free_after_weights_preflight_gate_pass": post_preflight_disk_free
            >= DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
            "memory_available_bytes": post_preflight_memory_available,
            "loadavg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
            "generation_started": False,
            "cache_path_exists_at_poststate": cache_path.exists(),
            "cache_path_bytes_at_poststate": cache_path.stat().st_size
            if cache_path.exists()
            else 0,
        },
    )
    anchors = {
        "schema_version": "hsr-micro-evidence-anchors-v1",
        "created_at": utc_now(),
        "freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json")
        if (evidence / "protocol_freeze.json").exists()
        else None,
        "chain_heads": {},
        "anchor_meaning": "procedural checkpoint anchored to the external freeze object; not protection against a motivated pre-anchor operator",
    }
    atomic_write_json(evidence / "evidence_anchors_preinference.json", anchors)
    manifest = build_manifest(evidence)
    atomic_write_json(evidence / "artifact_manifest_preinference.json", manifest)
    supermanifest = {
        "schema_version": "hsr-micro-artifact-supermanifest-v1",
        "artifact_manifest_sha256": sha256_file(evidence / "artifact_manifest_preinference.json"),
        "evidence_anchors_sha256": sha256_file(evidence / "evidence_anchors_preinference.json"),
        "evidence_file_count": len(manifest["files"]),
        "created_at": utc_now(),
    }
    atomic_write_json(evidence / "artifact_supermanifest_preinference.json", supermanifest)
    print(
        json.dumps(
            {"outcome_label": label, "reason": reason, "feasibility_go": feasibility["go"]},
            sort_keys=True,
        )
    )
    if label != "PREFLIGHT_PASS_GENERATION_AUTHORIZED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
