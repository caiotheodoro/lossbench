"""Build/check the committed MinHash input near-duplication audit.

    uv run python scripts/contamination_minhash_audit.py          write the audit
    uv run python scripts/contamination_minhash_audit.py --check  fail when stale

Zero model calls and zero network access. The canonical audit regenerates the
shipped public split (train seed 101 at 500/domain, eval seed 7 at
1,000/domain), measures input-state nearest neighbours with the registered
stdlib MinHash configuration, and evaluates clean/perturbed synthetic probes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
    audit_summary_only,
    audit_task_inputs,
    canonical_input_text,
)
from lossbench.generate import DOMAINS, generate_suite
from lossbench.schema import Severity, Task

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "derived-artifacts/contamination-minhash-shipped-seed7"
TRAIN_SEED = 101
EVAL_SEED = 7
TRAIN_PER_DOMAIN = 500
EVAL_PER_DOMAIN = 1000
CONTROL_TRAIN_ROWS = 72
CONTROL_PROBES = 36

_NUMERIC_STRING = re.compile(r"[+-]?\d+(?:\.\d+)?")
_SYNONYM_PAIRS = (
    ("ledger", "journal"),
    ("payment", "transfer"),
    ("statement", "message"),
    ("counterparty", "bank"),
    ("amount", "value"),
    ("currency", "money"),
    ("reference", "token"),
    ("booking", "posting"),
    ("value", "worth"),
    ("date", "day"),
    ("match", "agreement"),
    ("exception", "mismatch"),
    ("review", "inspection"),
    ("repair", "correction"),
    ("settlement", "clearing"),
    ("exposure", "risk"),
)
_SYNONYM_MAP = dict(_SYNONYM_PAIRS)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_hashes(tasks: list[Task]) -> list[str]:
    return [_sha256_text(canonical_input_text(task)) for task in tasks]


def _ordered_rows_digest(tasks: list[Task]) -> str:
    return _sha256_text("".join(f"{row_hash}\n" for row_hash in _row_hashes(tasks)))


def _set_rows_digest(tasks: list[Task]) -> str:
    return _sha256_text("".join(f"{row_hash}\n" for row_hash in sorted(set(_row_hashes(tasks)))))


def _domain_counts(tasks: list[Task]) -> dict[str, int]:
    return {domain: sum(1 for task in tasks if task.domain == domain) for domain in DOMAINS}


def _control_narrative(rng: random.Random, words: int = 24) -> str:
    # Controls intentionally use the first member of each synonym pair. The
    # paraphrase perturbation can then replace a deterministic subset with its
    # paired wording without relying on a model or external corpus.
    return " ".join(rng.choice(_SYNONYM_PAIRS)[0] for _ in range(words))


def _control_task(index: int, split: str) -> Task:
    rng = random.Random(970_031 + index * 131 + (0 if split == "train" else 10_000))
    amount = 900.0 + rng.random() * 85_000.0
    state = {
        "case": {
            "amount": f"{amount:.2f}",
            "currency": rng.choice(("USD", "EUR", "GBP", "BRL")),
            "reference": f"CTL-{rng.randrange(100_000, 999_999)}",
            "narrative": _control_narrative(rng),
        },
        "message": {
            "channel": rng.choice(("ISO20022", "MT", "INTERNAL")),
            "detail": _control_narrative(rng, words=12),
        },
    }
    return Task(
        id=f"contamination-control-{split}-{index:03d}",
        domain="contamination_control",
        prompt=(
            "Synthetic contamination-control probe; prompt text is outside the "
            "input-state audit."
        ),
        initial_state=state,
        available_tools=[],
        policy_id="contamination-control",
        gold={"control": True},
        severity=Severity.LOW,
        verifier="contamination-control",
        cost_model_ref="flat",
        difficulty=0.0,
        seed=970_031 + index,
    )


def _jitter_numeric_string(text: str, index: int) -> str:
    if not _NUMERIC_STRING.fullmatch(text):
        return text
    if "." in text:
        digits = len(text.rsplit(".", 1)[1])
        factor = 1.0 + (0.003 + (index % 5) * 0.001)
        return f"{float(text) * factor:.{digits}f}"
    return str(int(text) + 1 + (index % 3))


def _numeric_jitter(value: Any, index: int = 0) -> Any:
    if isinstance(value, dict):
        return {
            key: _numeric_jitter(item, index + offset)
            for offset, (key, item) in enumerate(value.items())
        }
    if isinstance(value, list):
        return [_numeric_jitter(item, index + offset) for offset, item in enumerate(value)]
    if isinstance(value, str):
        return _jitter_numeric_string(value, index)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value + 1 + (index % 3)
    if isinstance(value, float):
        return value * 1.004
    return value


def _partial_paraphrase_text(text: str) -> str:
    words = text.split(" ")
    return " ".join(
        _SYNONYM_MAP.get(word, word) if position % 3 == 0 else word
        for position, word in enumerate(words)
    )


def _partial_paraphrase(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _partial_paraphrase(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_partial_paraphrase(item) for item in value]
    if isinstance(value, str) and not _NUMERIC_STRING.fullmatch(value):
        return _partial_paraphrase_text(value)
    return value


def _mutated_copy(task: Task, name: str, mutation: str) -> Task:
    if mutation == "exact":
        state = task.initial_state
    elif mutation == "numeric_jitter":
        state = _numeric_jitter(task.initial_state)
    elif mutation == "partial_paraphrase":
        state = _partial_paraphrase(task.initial_state)
    elif mutation == "combined":
        state = _partial_paraphrase(_numeric_jitter(task.initial_state))
    else:
        raise ValueError(f"unknown mutation {mutation}")
    return task.model_copy(
        update={
            "id": f"{task.id}-{name}",
            "seed": task.seed + 50_000,
            "initial_state": state,
        }
    )


def _rate_for(train: list[Task], probes: list[Task]) -> dict[str, Any]:
    audit = audit_task_inputs(train, probes, workers=1)
    return {
        "near_duplicate_probe_rows": audit["near_duplicate_eval_rows"],
        "rate": audit["near_duplicate_eval_rate"],
        "max_nearest_similarity": audit["max_nearest_similarity"],
        "nearest_similarity_histogram": audit["nearest_similarity_histogram"],
    }


def _controls() -> dict[str, Any]:
    train = [_control_task(index, "train") for index in range(CONTROL_TRAIN_ROWS)]
    probes = [_control_task(index, "probe") for index in range(CONTROL_PROBES)]
    false_fire = _rate_for(train, probes)
    mutations = [
        (
            "exact_input_copy",
            "exact",
            "training rows copy the input state exactly; only metadata differs",
        ),
        (
            "numeric_jitter",
            "numeric_jitter",
            (
                "numeric scalar values in the copied input state are shifted by "
                "small deterministic amounts"
            ),
        ),
        (
            "partial_paraphrase",
            "partial_paraphrase",
            "every third synonym-mapped narrative token in the copied input state is replaced",
        ),
        (
            "combined_paraphrase_numeric_jitter",
            "combined",
            "the copied input state receives both numeric jitter and partial synonym replacement",
        ),
    ]
    rows = []
    for name, mutation, description in mutations:
        copies = [_mutated_copy(task, name, mutation) for task in probes]
        measured = _rate_for(train + copies, probes)
        rows.append(
            {
                "name": name,
                "mutation": description,
                "n_injected_training_rows": len(copies),
                "measured_detection": measured,
                "injected_rows_digest": _ordered_rows_digest(copies),
            }
        )
    return {
        "design": (
            "Synthetic control tasks have long variable input-state narratives. Clean probes "
            "are generated independently and are never copied into the clean training pool; "
            "the false-fire rate is the fraction of those non-leaked probes whose nearest "
            "training input reaches the 0.8 MinHash threshold. For detection controls, every "
            "probe is copied into training under the named input-state perturbation and the "
            "original public probe is then searched for in the dirty training pool. Detection "
            "rates are raw monitor rates, not net of the measured false-fire rate."
        ),
        "n_clean_training_rows": len(train),
        "n_probes": len(probes),
        "clean_training_rows_digest": _ordered_rows_digest(train),
        "probe_rows_digest": _ordered_rows_digest(probes),
        "false_fire": false_fire,
        "perturbed_leak_detection": rows,
    }


def build_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    """Build the deterministic audit document from regenerated synthetic tasks."""
    train: list[Task] = []
    eval_set: list[Task] = []
    for domain in DOMAINS:
        train.extend(generate_suite(domain, seed=TRAIN_SEED, n_tasks=TRAIN_PER_DOMAIN))
        eval_set.extend(generate_suite(domain, seed=EVAL_SEED, n_tasks=EVAL_PER_DOMAIN))

    measured = audit_task_inputs(train, eval_set)
    canonical = audit_summary_only(measured)
    # Row-level nearest objects are useful internally but are not committed:
    # the histogram and count are the report, while exact row identities are
    # reproducible from seeds and code. This keeps the artifact compact and
    # avoids turning a variance/diagnostic unit into a reporting unit.
    return {
        "schema_version": "lossbench.contamination-minhash-audit/v1",
        "analysis_type": (
            "post hoc bounded input-state near-duplicate audit of the shipped public "
            "synthetic train/eval splits; zero inference and zero network access"
        ),
        "method": {
            "name": MINHASH_METHOD,
            "shingle_width": MINHASH_SHINGLE_WIDTH,
            "permutations": MINHASH_PERMUTATIONS,
            "threshold": MINHASH_THRESHOLD,
            "seed": MINHASH_SEED,
            "document": canonical["parameters"]["document"],
            "implementation": (
                "independent universal-hash permutations over stable SHA-256-derived "
                "64-bit shingle ids; exact maximum matching-permutation count over the "
                "finite train split, not an LSH approximation"
            ),
        },
        "canonical_pair": {
            "train_seed": TRAIN_SEED,
            "eval_seed": EVAL_SEED,
            "train_tasks_per_domain": TRAIN_PER_DOMAIN,
            "eval_tasks_per_domain": EVAL_PER_DOMAIN,
            "domains": list(DOMAINS),
            "train_domain_counts": _domain_counts(train),
            "eval_domain_counts": _domain_counts(eval_set),
            "train_tasks": len(train),
            "eval_tasks": len(eval_set),
            "input_hashes": {
                "hash_input": "sha256 of canonical_input_text for each row",
                "train_ordered_rows_sha256": _ordered_rows_digest(train),
                "train_row_set_sha256": _set_rows_digest(train),
                "eval_ordered_rows_sha256": _ordered_rows_digest(eval_set),
                "eval_row_set_sha256": _set_rows_digest(eval_set),
            },
            "measurement": canonical,
        },
        "controls": _controls(),
        "interpretation": {
            "what_is_measured": (
                "The fraction of shipped eval rows whose nearest train input-state "
                "MinHash similarity is at least 0.8, plus the distribution of each "
                "eval row's nearest train similarity."
            ),
            "what_is_not_measured": (
                "This is not semantic decontamination, not proof of independent task "
                "construction, not base-model pretraining contamination evidence, and "
                "not a verdict that every high-similarity pair is a copied leak. Shared "
                "generator schema and finance templates can produce legitimate high input "
                "similarity; the controls report the instrument's own false-fire rate."
            ),
            "boundary": (
                "The audit bounds this dataset's generated train/eval boundary only. "
                "It says nothing about text outside LossBench, downstream training data "
                "assembled by a user, or semantic paraphrases outside the measured "
                "input-state representation."
            ),
        },
        "provenance": {
            "script_sha256": _file_sha256(Path(__file__).resolve()),
            "minhash_sha256": _file_sha256(
                repo_root / "src/lossbench/contamination/minhash.py"
            ),
            "generator_note": (
                "inputs are regenerated locally from committed LossBench generator code; "
                "no upstream corpus is downloaded"
            ),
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
    target = out / "contamination_minhash.json"
    if args.check:
        if not target.exists():
            print(
                f"missing {target}; run scripts/contamination_minhash_audit.py",
                file=sys.stderr,
            )
            return 1
        if target.read_text() != expected:
            print(
                f"stale {target}; run scripts/contamination_minhash_audit.py",
                file=sys.stderr,
            )
            return 1
        print(f"{target} regenerates byte-identically")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(expected)
    doc = json.loads(expected)
    measurement = doc["canonical_pair"]["measurement"]
    print(f"wrote {target}")
    print(
        "near-duplicate eval rows "
        f"{measurement['near_duplicate_eval_rows']}/{measurement['eval_rows']} "
        f"({measurement['near_duplicate_eval_rate']:.6f}); "
        f"control false-fire rate {doc['controls']['false_fire']['rate']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
