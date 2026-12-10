"""Build/check the gold-independent contamination signature audit.

    uv run python scripts/contamination_input_only_audit.py          write the audit
    uv run python scripts/contamination_input_only_audit.py --check  fail when stale

Zero model calls and zero network access. The audit regenerates the public
synthetic train seed-101/eval seed-7 pair, measures input-only overlap with
the gold-independent signature, and runs altered/absent-gold negative controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lossbench.contamination import monitor_report
from lossbench.generate import DOMAINS, generate_suite
from lossbench.run.common import CERT_TRAIN_TASKS_PER_DOMAIN, TRAIN_SEED
from lossbench.schema import Task

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
OUT = ROOT / "derived-artifacts/contamination-input-only-seed7"
EVAL_SEED = 7
CONTROL_TASKS_PER_DOMAIN = 5


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signature_set_digest(signatures: list[str]) -> str:
    """Order-independent digest of a signature set (duplicates collapse)."""
    return _sha256_text("".join(f"{sig}\n" for sig in sorted(set(signatures))))


def _task_signature_digests(tasks: list[Task]) -> dict[str, str]:
    from lossbench.contamination import (
        answer_inclusive_signature,
        input_signature,
        task_signature,
    )

    return {
        "exact_task_signature_set_sha256": _signature_set_digest(
            [task_signature(task) for task in tasks]
        ),
        "answer_inclusive_signature_set_sha256": _signature_set_digest(
            [answer_inclusive_signature(task) for task in tasks]
        ),
        "input_signature_set_sha256": _signature_set_digest(
            [input_signature(task) for task in tasks]
        ),
    }


def _alter_answer_value(value: Any) -> Any:
    """Deterministically change every scalar answer value, preserving structure."""
    if isinstance(value, dict):
        return {str(key): _alter_answer_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_alter_answer_value(item) for item in value]
    if isinstance(value, bool):
        return not value
    if value is None:
        return "ALTERED_NONE_CONTROL"
    if isinstance(value, str):
        return f"ALTERED_{value}_CONTROL"
    if isinstance(value, (int, float)):
        return value + 1
    return f"ALTERED_{value}_CONTROL"


def _copy_with_gold(
    source: Task,
    index: int,
    control: str,
    gold_update: Callable[[Task], dict[str, Any]],
) -> Task:
    return source.model_copy(
        update={
            "id": f"{control}-{index:02d}",
            "seed": 910_000 + index,
            "gold": gold_update(source),
        }
    )


def _negative_control(
    name: str,
    train: list[Task],
    eval_sources: list[Task],
    eval_set: list[Task],
    gold_update: Callable[[Task], dict[str, Any]],
    mutation: str,
    expected: dict[str, float],
) -> dict[str, Any]:
    copies = [
        _copy_with_gold(task, index, name, gold_update)
        for index, task in enumerate(eval_sources)
    ]
    report = monitor_report(train + copies, eval_set, eval_sources)
    measured = {
        "exact_detection": report["detection_exact"],
        "answer_inclusive_detection": report["detection"],
        "input_detection": report["detection_input"],
    }
    return {
        "name": name,
        "mutation": mutation,
        "n_source_eval_tasks": len(eval_sources),
        "n_copied_training_rows": len(copies),
        "measured": measured,
        "overlap_shares": {
            "exact_share_of_train": report["overlap"],
            "answer_inclusive_share_of_eval": report["answer_inclusive_overlap"],
            "input_share_of_eval": report["input_overlap"],
        },
        "historical_clean_meaning": report["clean"],
        "input_clean": report["input_clean"],
        "expected": expected,
        "measured_matches_expected": measured == expected,
    }


def build_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    """Build the deterministic audit document from regenerated synthetic tasks."""
    run_dir = repo_root / RUN.relative_to(ROOT)
    certificate_path = run_dir / "contamination_certificate.json"
    runconfig_path = run_dir / "runconfig.json"
    certificate = json.loads(certificate_path.read_text())
    runconfig = json.loads(runconfig_path.read_text())
    eval_n_tasks = int(runconfig["n_tasks"])
    per_domain_eval = eval_n_tasks // len(DOMAINS)

    train: list[Task] = []
    eval_set: list[Task] = []
    eval_by_domain: dict[str, list[Task]] = {}
    for domain in DOMAINS:
        train += generate_suite(domain, seed=TRAIN_SEED, n_tasks=CERT_TRAIN_TASKS_PER_DOMAIN)
        domain_eval = generate_suite(domain, seed=EVAL_SEED, n_tasks=per_domain_eval)
        eval_by_domain[domain] = domain_eval
        eval_set += domain_eval

    canonical_report = monitor_report(train, eval_set)
    historical = {
        "signature_overlap": canonical_report["overlap"],
        "content_overlap": canonical_report["content_overlap"],
        "template_twin_rate": canonical_report["template_twin_rate"],
        "clean": canonical_report["clean"],
    }
    if any(certificate[key] != value for key, value in historical.items()):
        raise SystemExit(
            "regenerated historical contamination values do not match the committed "
            "certificate; refusing to write a substituted audit"
        )

    control_sources = [
        task
        for domain in DOMAINS
        for task in eval_by_domain[domain][:CONTROL_TASKS_PER_DOMAIN]
    ]
    controls = [
        _negative_control(
            "verbatim_answer_present",
            train,
            control_sources,
            eval_set,
            lambda task: dict(task.gold),
            "training rows copy the input and answer exactly; only metadata ids/seeds differ",
            {
                "exact_detection": 1.0,
                "answer_inclusive_detection": 1.0,
                "input_detection": 1.0,
            },
        ),
        _negative_control(
            "altered_gold",
            train,
            control_sources,
            eval_set,
            lambda task: _alter_answer_value(task.gold),
            (
                "training rows copy the input but every scalar answer value is "
                "deterministically altered"
            ),
            {
                "exact_detection": 0.0,
                "answer_inclusive_detection": 0.0,
                "input_detection": 1.0,
            },
        ),
        _negative_control(
            "absent_gold_empty_mapping",
            train,
            control_sources,
            eval_set,
            lambda task: {},
            "training rows copy the input while answer content is absent (empty gold mapping)",
            {
                "exact_detection": 0.0,
                "answer_inclusive_detection": 0.0,
                "input_detection": 1.0,
            },
        ),
    ]
    if not all(control["measured_matches_expected"] for control in controls):
        raise SystemExit("a contamination negative control did not produce its required result")

    return {
        "schema_version": "lossbench.contamination-input-only-audit/v1",
        "analysis_type": (
            "post hoc structural audit of the public synthetic train/eval seed pair; "
            "zero inference, zero network access, and no mutation of historical certificates"
        ),
        "signature_ontology": {
            "exact_task_signature": (
                "every content field including prompt and gold; metadata fields id, seed "
                "and signature excluded"
            ),
            "answer_inclusive_signature": (
                "domain plus whitespace-normalised initial_state plus whitespace-normalised "
                "gold; identical to the historical content_signature"
            ),
            "input_signature": (
                "domain plus whitespace-normalised initial_state only; prompt, metadata "
                "and gold excluded"
            ),
            "template_signature": (
                "historical digit-masked answer-inclusive content signature; descriptive "
                "template-twin evidence only"
            ),
        },
        "historical_compatibility": {
            "content_signature_still_includes_gold": True,
            "clean_still_means_zero_exact_and_zero_answer_inclusive_overlap": True,
            "old_certificates_are_not_rewritten_or_regraded": True,
            "future_input_overlap_use": (
                "input_overlap/input_clean are explicit new measurements; a future "
                "certificate schema must opt into them rather than relying on retroactive "
                "semantic change"
            ),
        },
        "canonical_pair": {
            "source_run": str(RUN.relative_to(ROOT)),
            "train_seed": TRAIN_SEED,
            "eval_seed": EVAL_SEED,
            "domains": list(DOMAINS),
            "train_tasks_per_domain": CERT_TRAIN_TASKS_PER_DOMAIN,
            "eval_tasks_per_domain": per_domain_eval,
            "train_tasks": len(train),
            "eval_tasks": len(eval_set),
            "historical_certificate_values": historical,
            "input_overlap": canonical_report["input_overlap"],
            "input_clean": canonical_report["input_clean"],
            "train_signature_digests": _task_signature_digests(train),
            "eval_signature_digests": _task_signature_digests(eval_set),
        },
        "negative_controls": controls,
        "negative_control_note": (
            "The leaked argument is the public eval source task, while the dirty training "
            "set contains the corresponding mutated copy. This asks whether the original "
            "eval case is detectable in training. Passing the mutated copies themselves "
            "as leaked would make exact matching true by construction and would not be a "
            "negative control."
        ),
        "interpretation": {
            "canonical_pair_result": (
                "No state/input overlap was detected in the regenerated seed-101/seed-7 "
                "pair under this exact signature."
            ),
            "blind_spot_closed": (
                "Altered-gold and absent-gold copied inputs are invisible to the historical "
                "exact and answer-inclusive signatures and are detected by the input "
                "signature."
            ),
            "not_semantic_decontamination": (
                "Zero exact input overlap is not proof of semantic novelty, domain-level "
                "independence, or absence of paraphrase leakage. Input overlap is broader "
                "than answer-bearing copying and can flag shared inputs even when answers "
                "differ legitimately."
            ),
        },
        "provenance": {
            "script_sha256": _file_sha256(Path(__file__).resolve()),
            "monitor_sha256": _file_sha256(
                repo_root / "src/lossbench/contamination/monitor.py"
            ),
            "source_certificate_sha256": _file_sha256(certificate_path),
            "source_runconfig_sha256": _file_sha256(runconfig_path),
        },
    }


def render(repo_root: Path = ROOT) -> str:
    """Canonical audit JSON bytes as text."""
    return json.dumps(build_audit(repo_root), indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    out = args.out if args.out.is_absolute() else repo_root / args.out
    expected = render(repo_root)
    target = out / "contamination_input_only.json"
    if args.check:
        if not target.exists():
            print(
                f"missing {target}; run scripts/contamination_input_only_audit.py",
                file=sys.stderr,
            )
            return 1
        if target.read_text() != expected:
            print(
                f"stale {target}; run scripts/contamination_input_only_audit.py",
                file=sys.stderr,
            )
            return 1
        print(f"{target} regenerates byte-identically")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(expected)
    print(f"wrote {target}")
    print(
        "input overlap "
        f"{json.loads(expected)['canonical_pair']['input_overlap']}; "
        "altered/absent-gold controls detected by input signature"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
