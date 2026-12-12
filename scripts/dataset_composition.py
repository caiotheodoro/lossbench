"""Generate the finance-v1 domain-by-severity composition artifact.

The suites are regenerated from their pinned seeds. No model inference,
network access, paid API, or stored outcome reinterpretation is involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lossbench.canonical_hf_artifact import CANONICAL_HF_PROMPT_VERSION
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import pinned_prompt_version
from lossbench.metrics.dataset_composition import (
    critical_outcome_evidence,
    dataset_composition_document,
    render_composition_markdown,
)
from lossbench.publish.hf import EVAL_PER_DOMAIN, EVAL_SEED, TRAIN_PER_DOMAIN, TRAIN_SEED
from lossbench.schema import Task
from lossbench.util.strict_json import strict_json_loads


def _suite(seed: int, per_domain: int) -> list[Task]:
    # The composition artifact describes the immutable canonical public rows,
    # whose prompt condition remains v2 even when future runs default to v3.
    with pinned_prompt_version(CANONICAL_HF_PROMPT_VERSION):
        return [
            task
            for domain in DOMAINS
            for task in generate_suite(domain, seed=seed, n_tasks=per_domain)
        ]


def build_document(repo_root: Path) -> dict:
    cost_risk_path = repo_root / "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.json"
    critical_outcome = critical_outcome_evidence(strict_json_loads(cost_risk_path.read_text()))
    return dataset_composition_document(
        {
            "eval": (EVAL_SEED, _suite(EVAL_SEED, EVAL_PER_DOMAIN)),
            "train": (TRAIN_SEED, _suite(TRAIN_SEED, TRAIN_PER_DOMAIN)),
        },
        critical_outcome=critical_outcome,
    )


def write_outputs(document: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_composition.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "dataset_composition.md").write_text(
        render_composition_markdown(document), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("derived-artifacts/dataset-composition-finance-v1")
    )
    parser.add_argument(
        "--check", action="store_true", help="verify committed outputs rebuild byte-exactly"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    repo_root = Path(__file__).resolve().parent.parent
    document = build_document(repo_root)
    if args.check:
        ok = (
            (out / "dataset_composition.json").read_text(encoding="utf-8")
            == json.dumps(document, indent=2, sort_keys=True) + "\n"
            and (out / "dataset_composition.md").read_text(encoding="utf-8")
            == render_composition_markdown(document)
        )
        print(f"{out}: {'reproduced' if ok else 'DIFFER'}")
        raise SystemExit(0 if ok else 1)
    write_outputs(document, out)
    print(f"dataset composition evidence written to {out}")


if __name__ == "__main__":
    main()
