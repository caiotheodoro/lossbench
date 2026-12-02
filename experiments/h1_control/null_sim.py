"""Family-wise false-positive rate of the H1 rule, by simulation.

Constructed arms with NO accuracy difference in expectation are drawn many
times on the real suite's task layout (domains and severities of the eval
suite) and pushed through the H1 rule with the repository's own stratified
resample indices (``metrics.bootstrap.resample_indices``, the fixed seed
every run uses). A draw is a false positive when ANY pair is "supported".

Scenarios (all have equal expected error rate across arms, so H1 is false
for every pair; ``equal_accuracy`` scenarios sit on the boundary of the
null, where the loss half of the conjunction is strongly true and only the
error-rate half protects the verdict):

* ``two_arm_identical``: two arms, same per-severity error rates.
* ``two_arm_equal_accuracy``: one arm errs on LOW tasks, the other on HIGH
  tasks, same expected total.
* ``five_arm_equal_accuracy``: five arms spreading the same expected total
  between LOW and HIGH in different shares; 10 pairs x 2 profiles.

Two further scenarios (docs/DECISIONS.md D007) test a rare CRITICAL tail.
There H1 is false for a different reason: arm A is more accurate AND cheaper
in expectation under both profiles, but arm B's ``principal_risk`` loss is
carried by an expected ``lambda`` CRITICAL errors. In a draw where B makes
none, the bootstrap gives that term zero variance and B looks cheaper:

* ``critical_tail_lambda1``: B expects 1 CRITICAL error.
* ``critical_tail_lambda3``: B expects 3.

Each draw is scored three times on the same draws: by the rule in
``metrics.h1`` (with the D007 tail guard), by that rule without the tail
guard (the rule as it stood at D002), and by the rule D002 replaced (Holm on
the loss p-value only, plus an unadjusted error-rate interval that excludes
zero and opposite point signs).

Speed. The sums over resampled tasks are computed as (count matrix) @
(per-task differences) instead of by fancy indexing; it is the same index
matrix and the same statistic. ``--cross-check`` draws are also run through
``h1_report`` itself and must give the same verdicts.

Nothing here is a model result.

Usage:
    python -m experiments.h1_control.null_sim --out experiments/h1_control/results
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from experiments.h1_control.effort import EffortLog
from lossbench.costs.registry import load_cost_profile
from lossbench.generate import DOMAINS, generate_suite
from lossbench.metrics.bootstrap import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    holm_adjust,
    resample_indices,
)
from lossbench.metrics.h1 import (
    H1_PROFILES,
    MIN_ERRING_TASKS,
    h1_report,
    zero_count_upper_bound,
)

SIM_SEED = 20261202
ALPHA = 0.05
ERROR_BUDGET = 0.12  # expected erring share of LOW+HIGH tasks, every arm
MEDIUM_RATE = 0.10
HIGH_SHARES = {
    "two_arm_identical": (0.5, 0.5),
    "two_arm_equal_accuracy": (0.1, 0.9),
    "five_arm_equal_accuracy": (0.1, 0.3, 0.5, 0.7, 0.9),
}
# D007 tail scenarios: expected error COUNTS per severity for arms (A, B).
# A: 350 expected errors; B: 1,300 + lambda. Expected loss A - B is negative
# under both H1 profiles (reconciliation -20 - 50*lambda, principal_risk
# +45,400 - 100,000*lambda), so no flip is true. Chosen once, from the cost
# tables, so that a zero-CRITICAL draw for B shows a clear principal_risk
# flip; not tuned against results.
TAIL_COUNTS_A = {"LOW": 100.0, "MEDIUM": 100.0, "HIGH": 150.0, "CRITICAL": 0.0}
TAIL_COUNTS_B = {"LOW": 700.0, "MEDIUM": 500.0, "HIGH": 100.0}
TAIL_LAMBDAS = {"critical_tail_lambda1": 1.0, "critical_tail_lambda3": 3.0}
SCENARIOS = (*HIGH_SHARES, *TAIL_LAMBDAS)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _two_sided(samples: np.ndarray) -> np.ndarray:
    """Column-wise ``metrics.bootstrap._two_sided_p``."""
    n = samples.shape[0]
    le = (np.count_nonzero(samples <= 0.0, axis=0) + 1) / (n + 1)
    ge = (np.count_nonzero(samples >= 0.0, axis=0) + 1) / (n + 1)
    return np.minimum(1.0, 2.0 * np.minimum(le, ge))


def _rates(share_high: float, n_low: int, n_high: int) -> dict[str, float]:
    budget = ERROR_BUDGET * (n_low + n_high)
    return {
        "LOW": budget * (1 - share_high) / n_low,
        "MEDIUM": MEDIUM_RATE,
        "HIGH": budget * share_high / n_high,
        "CRITICAL": 0.0,
    }


def _tail_rates(lam: float, n_by_sev: dict[str, int]) -> list[dict[str, float]]:
    counts_b = {**TAIL_COUNTS_B, "CRITICAL": lam}
    return [
        {s: c / n_by_sev[s] for s, c in counts.items()}
        for counts in (TAIL_COUNTS_A, counts_b)
    ]


def simulate(scenario: str, draws: int, cross_check: int, layout: dict) -> dict:
    sev, strata, counts, k = layout["sev"], layout["strata"], layout["counts"], layout["k"]
    n_by_sev = {s: int((sev == s).sum()) for s in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
    sev_masks = {s: sev == s for s in n_by_sev if n_by_sev[s] > 0}
    if scenario in TAIL_LAMBDAS:
        shares = None
        rates = _tail_rates(TAIL_LAMBDAS[scenario], n_by_sev)
    else:
        shares = HIGH_SHARES[scenario]
        rates = [_rates(s, n_by_sev["LOW"], n_by_sev["HIGH"]) for s in shares]
    if max(max(r.values()) for r in rates) > 1.0:
        raise ValueError("error budget does not fit the suite's severity mix")
    p_err = np.stack([np.asarray([r[s] for s in sev.tolist()]) for r in rates])
    arm_ids = [f"arm{i}" for i in range(len(rates))]
    pairs = list(itertools.combinations(range(len(rates)), 2))
    rng = np.random.default_rng([SIM_SEED, SCENARIOS.index(scenario)])
    new_fp = d002_fp = old_fp = gated = checked = mismatches = 0
    cell_before = dict.fromkeys(H1_PROFILES, 0)
    cell_after = dict.fromkeys(H1_PROFILES, 0)
    for draw in range(draws):
        errs = (rng.random(p_err.shape) < p_err).astype(float)
        d_err = np.stack([errs[a] - errs[b] for a, b in pairs], axis=1)
        columns = [d_err] + [d_err * k[pid][:, None] for pid in H1_PROFILES]
        samples = counts @ np.concatenate(columns, axis=1)
        m = len(pairs)
        err_p = _two_sided(samples[:, :m])
        point_err = d_err.sum(axis=0)
        lo, hi = np.quantile(samples[:, :m], [ALPHA / 2, 1 - ALPHA / 2], axis=0)
        err_ci_excludes_zero = (lo > 0) | (hi < 0)
        loss_p, opposite, clears = [], [], []
        zero = {
            s: np.asarray([errs[i][mask].sum() == 0 for i in range(len(rates))])
            for s, mask in sev_masks.items()
        }
        for j, pid in enumerate(H1_PROFILES):
            block = samples[:, m * (j + 1) : m * (j + 2)]
            loss_p.append(_two_sided(block))
            point_loss = (d_err * k[pid][:, None]).sum(axis=0)
            opposite.append(point_loss * point_err < 0)
            # D007 tail guard, as in metrics.h1._pair_statistics.
            l_lo, l_hi = np.quantile(block, [ALPHA / 2, 1 - ALPHA / 2], axis=0)
            ok = np.ones(m, dtype=bool)
            for col, (a, b) in enumerate(pairs):
                if point_loss[col] == 0.0:
                    continue
                lower = b if point_loss[col] > 0.0 else a
                margin = sum(
                    layout["profiles"][pid].severity_costs[s]
                    * zero_count_upper_bound(n_by_sev[s])
                    for s in sev_masks
                    if zero[s][lower]
                )
                if margin > 0.0:
                    ok[col] = (
                        l_lo[col] > margin if point_loss[col] > 0.0 else l_hi[col] < -margin
                    )
            clears.append(ok)
        loss_p, opposite = np.concatenate(loss_p), np.concatenate(opposite)
        clears = np.concatenate(clears)
        err_p2 = np.tile(err_p, len(H1_PROFILES))
        p_flip = np.where(opposite, np.maximum(loss_p, err_p2), 1.0)
        erring_ok = errs.sum(axis=1) >= MIN_ERRING_TASKS
        pair_ok = np.tile(np.asarray([erring_ok[a] and erring_ok[b] for a, b in pairs]), 2)
        gated += int(not pair_ok.all())
        d002_flags = (np.asarray(holm_adjust(p_flip.tolist())) < ALPHA) & pair_ok
        new_flags = d002_flags & clears
        for j, pid in enumerate(H1_PROFILES):
            cell_before[pid] += int(d002_flags[m * j : m * (j + 1)].any())
            cell_after[pid] += int(new_flags[m * j : m * (j + 1)].any())
        old_flags = (
            (np.asarray(holm_adjust(loss_p.tolist())) < ALPHA)
            & np.tile(err_ci_excludes_zero, len(H1_PROFILES))
            & opposite
            & pair_ok
        )
        new_fp += int(new_flags.any())
        d002_fp += int(d002_flags.any())
        old_fp += int(old_flags.any())
        if draw < cross_check:
            report = h1_report(
                {a: errs[i].tolist() for i, a in enumerate(arm_ids)},
                {a: "trained_local" for a in arm_ids},
                sev.tolist(),
                strata,
                layout["profiles"],
                0.0,
                eligible_classes=("trained_local",),
                indices=layout["indices"],
            )
            checked += 1
            mismatches += int((report["n_supported"] > 0) != bool(new_flags.any()))
    return {
        "scenario": scenario,
        "arms": len(rates),
        "pairs": len(pairs),
        "family_size": len(pairs) * len(H1_PROFILES),
        "share_of_errors_on_high": None if shares is None else list(shares),
        "expected_critical_errors_arm1": TAIL_LAMBDAS.get(scenario),
        "expected_loss_per_arm": {
            pid: [round(float((row * k[pid]).sum()), 4) for row in p_err]
            for pid in H1_PROFILES
        },
        "per_severity_error_rates": [{s: round(v, 6) for s, v in r.items()} for r in rates],
        "expected_error_rate_per_arm": [
            round(float(row.mean()), 6) for row in p_err
        ],
        "draws": draws,
        "false_supported_new_rule": new_fp,
        "false_supported_new_rule_rate": new_fp / draws,
        "false_supported_new_rule_wilson95": wilson(new_fp, draws),
        "false_supported_without_tail_guard": d002_fp,
        "false_supported_without_tail_guard_rate": d002_fp / draws,
        "false_supported_without_tail_guard_wilson95": wilson(d002_fp, draws),
        "draws_with_a_flip_cell_without_tail_guard": cell_before,
        "draws_with_a_flip_cell_new_rule": cell_after,
        "false_supported_old_rule": old_fp,
        "false_supported_old_rule_rate": old_fp / draws,
        "false_supported_old_rule_wilson95": wilson(old_fp, draws),
        "draws_with_a_power_gated_pair": gated,
        "cross_checked_against_h1_report": checked,
        "cross_check_mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--eval-n", type=int, default=1000, help="tasks per domain")
    parser.add_argument("--cross-check", type=int, default=20)
    args = parser.parse_args()
    effort = EffortLog()
    with effort.stage("layout_and_indices"):
        tasks = [t for d in DOMAINS for t in generate_suite(d, seed=7, n_tasks=args.eval_n)]
        sev = np.asarray([t.severity.value for t in tasks])
        strata = [t.domain for t in tasks]
        profiles = {p: load_cost_profile(p) for p in H1_PROFILES}
        indices = resample_indices(strata, DEFAULT_RESAMPLES, DEFAULT_SEED)
        counts = np.zeros((DEFAULT_RESAMPLES, len(tasks)))
        for row in range(DEFAULT_RESAMPLES):
            counts[row] = np.bincount(indices[row], minlength=len(tasks))
        layout = {
            "sev": sev,
            "strata": strata,
            "profiles": profiles,
            "indices": indices,
            "counts": counts,
            "k": {
                p: np.asarray([profiles[p].severity_costs[s] for s in sev.tolist()])
                for p in H1_PROFILES
            },
        }
    scenarios = []
    for scenario in SCENARIOS:
        with effort.stage(f"simulate:{scenario}", draws=args.draws):
            scenarios.append(simulate(scenario, args.draws, args.cross_check, layout))
        row = scenarios[-1]
        print(f"  {scenario}: new {row['false_supported_new_rule']}/{args.draws} "
              f"no-tail-guard {row['false_supported_without_tail_guard']}/{args.draws} "
              f"old {row['false_supported_old_rule']}/{args.draws} "
              f"mismatches {row['cross_check_mismatches']}/"
              f"{row['cross_checked_against_h1_report']}")
    doc = {
        "banner": "CONSTRUCTED-ARM NULL SIMULATION — NOT MODEL EVIDENCE",
        "question": (
            "how often does the H1 rule say 'supported' when no flip is true: no arm "
            "is more accurate (first three scenarios), or the more accurate arm is "
            "also cheaper in expectation under both profiles (critical_tail scenarios)?"
        ),
        "new_rule": "metrics.h1 with the D007 tail guard",
        "without_tail_guard": "the same rule without the tail guard (as at D002)",
        "suite_layout": {
            "eval_seed": 7,
            "tasks": len(tasks),
            "severity_counts": {s: int((sev == s).sum()) for s in sorted(set(sev.tolist()))},
        },
        "alpha": ALPHA,
        "n_resamples": DEFAULT_RESAMPLES,
        "bootstrap_seed": DEFAULT_SEED,
        "sim_seed": SIM_SEED,
        "old_rule": (
            "Holm on the loss p-value only, error-rate interval excludes zero "
            "(unadjusted), point signs opposite"
        ),
        "scenarios": scenarios,
        "max_wilson95_upper_new_rule": max(
            s["false_supported_new_rule_wilson95"][1] for s in scenarios
        ),
        "passes_5pct": all(
            s["false_supported_new_rule_wilson95"][1] <= ALPHA for s in scenarios
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"null_sim_n{len(tasks)}_draws{args.draws}"
    (args.out / f"{stem}.json").write_text(json.dumps(doc, indent=2) + "\n")
    (args.out / f"{stem}.effort.json").write_text(
        json.dumps({"result_file": f"{stem}.json", **effort.summary()}, indent=2) + "\n"
    )
    print(f"  max Wilson 95% upper bound (new rule): {doc['max_wilson95_upper_new_rule']:.4f}")
    total = effort.summary()
    print(f"  effort: wall {total['total_wall_s']} s, cpu {total['total_cpu_s']} s, "
          f"peak RSS {total['peak_rss_mb']} MiB")


if __name__ == "__main__":
    main()
