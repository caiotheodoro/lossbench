"""Power of the H1 rule at the D005 run size, by simulation.

POST HOC and CONSTRUCTED: written after the arms were declared (D009), from
the round-0 audit's finding that the registered run has no power analysis.
It changes nothing in the rule or the run. It answers: if a flip of a given
size is true, how often does `metrics.h1.h1_report` say `supported` on the
seed-7 layout (3,000 tasks, 1 trial, two arms)?

Arms. Each arm errs independently per task with a rate that depends only on
the task's severity (as in the null simulation). Arm A, the more accurate
arm, spends an error budget of 12% of LOW+HIGH tasks with a share
`skew` of those errors on HIGH tasks. Arm B spends `0.12 + gap` with a share
`1 - skew` on HIGH. MEDIUM tasks err at 10% and CRITICAL at 0 for both, so
the flip sits in LOW versus HIGH and the D007 tail margin applies to both
arms equally. A cell is a true flip when B makes more errors in expectation
and A has the higher expected loss under a tested profile; cells where that
is not so are marked and are not power.

Independent errors are the conservative case for a paired test: real models
share hard tasks, which shrinks the variance of the paired difference.

    uv run python -m experiments.h1_control.power --out experiments/h1_control/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.h1_control.effort import EffortLog
from experiments.h1_control.null_sim import ERROR_BUDGET, MEDIUM_RATE, wilson
from lossbench.costs.registry import load_cost_profile
from lossbench.generate import DOMAINS, generate_suite
from lossbench.metrics.bootstrap import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    resample_indices,
)
from lossbench.metrics.h1 import H1_PROFILES, h1_report

SIM_SEED = 20261203
SKEWS = (0.9, 0.75, 0.6)
GAPS = (0.01, 0.02, 0.04)
ARMS = ("arm_a", "arm_b")


def rates(budget: float, share_high: float, n_low: int, n_high: int) -> dict[str, float]:
    errors = budget * (n_low + n_high)
    return {
        "LOW": errors * (1 - share_high) / n_low,
        "MEDIUM": MEDIUM_RATE,
        "HIGH": errors * share_high / n_high,
        "CRITICAL": 0.0,
    }


def cell(skew: float, gap: float, draws: int, layout: dict, index: int) -> dict:
    sev = layout["sev"]
    n = {s: int((sev == s).sum()) for s in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
    arm_rates = [
        rates(ERROR_BUDGET, skew, n["LOW"], n["HIGH"]),
        rates(ERROR_BUDGET + gap, 1 - skew, n["LOW"], n["HIGH"]),
    ]
    if max(max(r.values()) for r in arm_rates) > 1.0:
        raise ValueError("error budget does not fit the suite's severity mix")
    p_err = np.stack([np.asarray([r[s] for s in sev.tolist()]) for r in arm_rates])
    expected_errors = p_err.sum(axis=1)
    expected_loss = {
        pid: [float((row * layout["k"][pid]).sum()) for row in p_err] for pid in H1_PROFILES
    }
    true_flip_profiles = [
        pid
        for pid in H1_PROFILES
        if expected_errors[0] < expected_errors[1]
        and expected_loss[pid][0] > expected_loss[pid][1]
    ]
    rng = np.random.default_rng([SIM_SEED, index])
    verdicts: dict[str, int] = {}
    supported = 0
    for _ in range(draws):
        errs = (rng.random(p_err.shape) < p_err).astype(float)
        report = h1_report(
            {arm: errs[i].tolist() for i, arm in enumerate(ARMS)},
            dict.fromkeys(ARMS, "trained_local"),
            sev.tolist(),
            layout["strata"],
            layout["profiles"],
            0.0,
            eligible_classes=("trained_local",),
            indices=layout["indices"],
        )
        supported += int(report["n_supported"] > 0)
        for pair in report["pairs"]:
            verdicts[pair["verdict"]] = verdicts.get(pair["verdict"], 0) + 1
    return {
        "skew_share_of_arm_a_errors_on_high": skew,
        "accuracy_gap": gap,
        "expected_errors_per_arm": [round(float(e), 2) for e in expected_errors],
        "expected_loss_per_arm": {
            pid: [round(v, 2) for v in vals] for pid, vals in expected_loss.items()
        },
        "true_flip_profiles": true_flip_profiles,
        "is_true_flip": bool(true_flip_profiles),
        "draws": draws,
        "supported": supported,
        "supported_rate": supported / draws,
        "supported_wilson95": wilson(supported, draws),
        "pair_verdicts": dict(sorted(verdicts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--eval-n", type=int, default=1000, help="tasks per domain")
    args = parser.parse_args()
    effort = EffortLog()
    with effort.stage("layout_and_indices"):
        tasks = [t for d in DOMAINS for t in generate_suite(d, seed=7, n_tasks=args.eval_n)]
        sev = np.asarray([t.severity.value for t in tasks])
        profiles = {p: load_cost_profile(p) for p in H1_PROFILES}
        strata = [t.domain for t in tasks]
        layout = {
            "sev": sev,
            "strata": strata,
            "profiles": profiles,
            "indices": resample_indices(strata, DEFAULT_RESAMPLES, DEFAULT_SEED),
            "k": {
                p: np.asarray([profiles[p].severity_costs[s] for s in sev.tolist()])
                for p in H1_PROFILES
            },
        }
    cells = []
    for index, (skew, gap) in enumerate((s, g) for s in SKEWS for g in GAPS):
        with effort.stage(f"cell:skew={skew},gap={gap}", draws=args.draws):
            cells.append(cell(skew, gap, args.draws, layout, index))
        row = cells[-1]
        print(
            f"  skew {skew} gap {gap}: supported {row['supported']}/{args.draws} "
            f"true_flip {row['true_flip_profiles']}",
            flush=True,
        )
    doc = {
        "banner": "CONSTRUCTED-ARM POWER SIMULATION, POST HOC — NOT MODEL EVIDENCE",
        "question": (
            "when a loss/accuracy flip of a stated size is true between two arms with "
            "independent errors, how often does the H1 rule return 'supported' at the "
            "D005 size?"
        ),
        "rule": "lossbench.metrics.h1.h1_report, unmodified",
        "suite_layout": {
            "seed": 7,
            "tasks": len(tasks),
            "by_severity": {
                s: int((sev == s).sum()) for s in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
            },
        },
        "sim_seed": SIM_SEED,
        "error_budget_arm_a": ERROR_BUDGET,
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"power_n{len(tasks)}_draws{args.draws}"
    (args.out / f"{stem}.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    (args.out / f"{stem}.effort.json").write_text(
        json.dumps({"result_file": f"{stem}.json", **effort.summary()}, indent=2) + "\n"
    )
    print(args.out / f"{stem}.json")


if __name__ == "__main__":
    main()
