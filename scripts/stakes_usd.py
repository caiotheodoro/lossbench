"""Price picking by accuracy instead of by loss, in USD, on committed completions.

    uv run python scripts/stakes_usd.py           write derived-artifacts/stakes-usd-seed7/
    uv run python scripts/stakes_usd.py --check   exit 1 if the committed files are stale

Zero model calls. Post hoc and descriptive; not H1 evidence (D016, D037).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from lossbench.costs.usd import load_usd_profile
from lossbench.metrics.bootstrap import paired_task_bootstrap, resample_indices
from lossbench.metrics.severity_construct import (
    EXPOSURE_ALIGNED_SENSITIVITY,
    FROZEN_V1_SEVERITY,
    effective_severity,
)
from lossbench.runners.floors import FLOOR_ARMS
from lossbench.schema import Task
from lossbench.scoring.h1_validity import (
    load_suite_tasks,
    reference_errors,
    strict_pass,
)
from lossbench.util.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
OUT = ROOT / "derived-artifacts/stakes-usd-seed7"
PROFILES = ("usd_back_office_v1", "usd_back_office_v1_low", "usd_back_office_v1_high")
BOOTSTRAP_SEED = 20261209
N_RESAMPLES = 10000


def load_seed7_tasks(run_dir: Path = RUN) -> tuple[dict[str, Any], list[Task]]:
    config = strict_json_loads((run_dir / "runconfig.json").read_text())
    return config, load_suite_tasks(config)


def load_model_errors(tasks: list[Task], run_dir: Path = RUN) -> dict[str, np.ndarray]:
    config = strict_json_loads((run_dir / "runconfig.json").read_text())
    by_id = {t.id: i for i, t in enumerate(tasks)}
    rows: dict[str, list[dict[str, Any] | None]] = {
        arm: [None] * len(tasks) for arm in config["model_ids"]
    }
    for line in (run_dir / "completions.jsonl").read_text().splitlines():
        if line.strip():
            row = strict_json_loads(line)
            rows[row["arm"]][by_id[row["task_id"]]] = row
    missing = {arm: sum(r is None for r in arm_rows) for arm, arm_rows in rows.items()}
    if any(missing.values()):
        raise ValueError(f"completions missing for tasks: {missing}")
    return {
        arm: np.array(
            [not strict_pass(t, row)[0] for t, row in zip(tasks, arm_rows, strict=True)],
            dtype=float,
        )
        for arm, arm_rows in rows.items()
    }


def load_all_errors(tasks: list[Task]) -> dict[str, np.ndarray]:
    arms = load_model_errors(tasks)
    for arm in ("cheap_lookup", *FLOOR_ARMS):
        arms[arm] = np.array(reference_errors(arm, tasks), dtype=float)
    return arms


def _cost_vector(tasks: list[Task], profile, semantics: str) -> np.ndarray:
    return np.array(
        [profile.cost(effective_severity(t, semantics)) for t in tasks], dtype=float
    )


def _pick_by_accuracy(errors: dict[str, np.ndarray], candidates: list[str]) -> str:
    return sorted(candidates, key=lambda a: (-float(1.0 - errors[a].mean()), a))[0]


def _pick_by_loss(loss: dict[str, np.ndarray], candidates: list[str]) -> str:
    return sorted(candidates, key=lambda a: (float(loss[a].mean()), a))[0]


def _comparison_block(
    tasks: list[Task],
    errors: dict[str, np.ndarray],
    profile,
    candidates: list[str],
    indices: np.ndarray,
    semantics: str,
) -> dict[str, Any]:
    costs = _cost_vector(tasks, profile, semantics)
    loss = {arm: errors[arm] * costs for arm in errors}
    acc_pick = _pick_by_accuracy(errors, candidates)
    loss_pick = _pick_by_loss(loss, candidates)
    boot = paired_task_bootstrap(
        loss[acc_pick],
        loss[loss_pick],
        errors[acc_pick],
        errors[loss_pick],
        strata=[t.domain for t in tasks],
        n_resamples=N_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        indices=indices,
    )
    n = len(tasks)
    ci = [round(float(x) / n * 1000.0, 2) for x in boot["loss_diff_ci"]]
    diff = round(float((loss[acc_pick] - loss[loss_pick]).mean() * 1000.0), 2)
    return {
        "usd_per_1000_tasks": {
            arm: round(float(v.mean() * 1000.0), 2) for arm, v in loss.items()
        },
        "pick_by_accuracy": acc_pick,
        "pick_by_loss": loss_pick,
        "pick_by_accuracy_vs_loss": {
            "usd_per_1000_tasks": diff,
            "ci95_per_1000_tasks": ci,
            "interval_includes_zero": bool(ci[0] <= 0.0 <= ci[1]),
            "bootstrap": {
                "type": "paired_task_bootstrap",
                "stratified_by": "domain",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": N_RESAMPLES,
                "alpha": 0.05,
                "total_loss_diff": boot["loss_diff"],
                "total_loss_diff_ci": boot["loss_diff_ci"],
            },
        },
    }


def build_document() -> dict[str, Any]:
    config, tasks = load_seed7_tasks()
    errors = load_all_errors(tasks)
    model_arms = list(config["model_ids"])
    candidates = [*model_arms, "cheap_lookup"]
    strata = [t.domain for t in tasks]
    indices = resample_indices(strata, N_RESAMPLES, BOOTSTRAP_SEED)
    document: dict[str, Any] = {
        "schema": "lossbench.stakes-usd.v1",
        "label": "post hoc USD pricing of committed seed-7 completions; not H1 evidence",
        "run_id": RUN.name,
        "seed": config["seed"],
        "n_tasks": len(tasks),
        "unit": "task",
        "zero_model_calls": True,
        "pick_eligible_arms": candidates,
        "pick_eligibility_note": (
            "rule_oracle, modal_constant and blind_enumerator are reported as reference "
            "ceiling/floors but are not deployable answer-producing candidates. The pick "
            "comparison is over the two measured model arms plus cheap_lookup, matching "
            "the user decision whether to work the queue with a model or the lookup rule."
        ),
        "model_arms": model_arms,
        "reference_arms": ["cheap_lookup", *FLOOR_ARMS],
        "arms": {
            arm: {
                "pass_rate": round(float(1.0 - errors[arm].mean()), 4),
                "error_count": int(errors[arm].sum()),
                "critical_errors": int(
                    sum(
                        e
                        for e, t in zip(errors[arm], tasks, strict=True)
                        if e and t.severity.value == "CRITICAL"
                    )
                ),
            }
            for arm in errors
        },
        "profiles": {},
    }
    for profile_id in PROFILES:
        profile = load_usd_profile(profile_id)
        primary = _comparison_block(
            tasks, errors, profile, candidates, indices, FROZEN_V1_SEVERITY
        )
        sensitivity = _comparison_block(
            tasks, errors, profile, candidates, indices, EXPOSURE_ALIGNED_SENSITIVITY
        )
        sensitivity["label"] = "post hoc construct sensitivity (D037); not confirmatory"
        sensitivity["severity_semantics"] = EXPOSURE_ALIGNED_SENSITIVITY
        document["profiles"][profile_id] = {
            "unit": "USD_per_error",
            "severity_semantics": FROZEN_V1_SEVERITY,
            **primary,
            "exposure_aligned_sensitivity": sensitivity,
        }
    return document


def _money(value: float) -> str:
    return f"${value:,.2f}"


def render_markdown(document: dict[str, Any]) -> str:
    primary = document["profiles"]["usd_back_office_v1"]
    low = document["profiles"]["usd_back_office_v1_low"]["pick_by_accuracy_vs_loss"]
    high = document["profiles"]["usd_back_office_v1_high"]["pick_by_accuracy_vs_loss"]
    diff = primary["pick_by_accuracy_vs_loss"]
    lines = [
        "# USD stakes: seed-7 committed completions",
        "",
        "**Post hoc and descriptive; not H1 evidence. Zero model calls.**",
        "",
        (
            f"Picking by pass rate chooses `{primary['pick_by_accuracy']}`; picking by "
            f"USD loss chooses `{primary['pick_by_loss']}`. The accuracy-minus-loss "
            f"pick difference is {_money(diff['usd_per_1000_tasks'])} per 1,000 tasks "
            f"(95% paired-task interval [{_money(diff['ci95_per_1000_tasks'][0])}, "
            f"{_money(diff['ci95_per_1000_tasks'][1])}]) under `usd_back_office_v1`."
        ),
        "",
        (
            f"Registry low/high range for the same difference: "
            f"{_money(low['usd_per_1000_tasks'])} to "
            f"{_money(high['usd_per_1000_tasks'])} per 1,000 tasks."
        ),
        "",
        "The comparison is over the deployable candidate arms (the two measured models "
        "and the lookup rule). Oracle and floor rows are references, not candidates. "
        "No candidate arm errs on a CRITICAL task in this workload, so the pick dollar figures are "
        "driven by HIGH and below; the CRITICAL registry anchor still bounds the "
        "low/high sensitivity range.",
        "",
        "| arm | pass rate | USD loss per 1,000 tasks |",
        "|---|---:|---:|",
    ]
    for arm, row in document["arms"].items():
        loss = primary["usd_per_1000_tasks"][arm]
        lines.append(f"| `{arm}` | {row['pass_rate']:.4f} | {_money(loss)} |")
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- source run: `{document['run_id']}`",
            f"- schema: `{document['schema']}`",
            "- severity semantics: frozen finance-v1 `task.severity` for the primary cells",
            (
                "- exposure-aligned settlement cells are labelled post hoc construct "
                "sensitivity (D037)"
            ),
            f"- bootstrap seed: {BOOTSTRAP_SEED}; resamples: {N_RESAMPLES:,}; unit: task",
            "",
        ]
    )
    return "\n".join(lines)


def write_or_check(document: dict[str, Any], check: bool) -> int:
    json_text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    markdown = render_markdown(document)
    paths = {OUT / "stakes.json": json_text, OUT / "stakes.md": markdown}
    if check:
        stale = [
            path.name
            for path, text in paths.items()
            if not path.exists() or path.read_text(encoding="utf-8") != text
        ]
        if stale:
            print("stale: " + ", ".join(stale))
            return 1
        print("stakes-usd artifacts reproduce")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for path, text in paths.items():
        path.write_text(text, encoding="utf-8")
    print(f"stakes-usd artifacts written to {OUT}")
    diff = document["profiles"]["usd_back_office_v1"]["pick_by_accuracy_vs_loss"]
    print(
        "accuracy-vs-loss pick difference "
        f"{_money(diff['usd_per_1000_tasks'])} per 1,000 tasks, "
        f"95% CI [{_money(diff['ci95_per_1000_tasks'][0])}, "
        f"{_money(diff['ci95_per_1000_tasks'][1])}]"
    )
    return 0


def main() -> int:
    document = build_document()
    return write_or_check(document, "--check" in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
