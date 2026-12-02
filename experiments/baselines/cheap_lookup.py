"""Score the cheap lookup comparator beside the reference arms.

Post hoc: written after the round-0 audit showed a 25-line lookup scoring
0.73 with no CRITICAL error. It answers one question for a reader of any
model result on this suite: what does a program with no judgement score,
and where do its errors fall by severity?

    uv run python -m experiments.baselines.cheap_lookup --out experiments/baselines/results

Deterministic: no model, no sampling. 0 model calls.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from lossbench.costs.registry import load_cost_profile
from lossbench.eval.harness import EvalHarness
from lossbench.generate import DOMAINS, generate_suite
from lossbench.runners.comparators import CheapLookupRunner
from lossbench.runners.floors import make_floor_runner
from lossbench.schema import Severity

SEEDS = (7, 101, 777, 2024)
PROFILES = ("flat", "reconciliation", "principal_risk")
ARMS = ("modal_constant", "cheap_lookup", "rule_oracle")


def _runner(arm: str, domain: str):
    return CheapLookupRunner(domain) if arm == "cheap_lookup" else make_floor_runner(arm, domain)


def score(arm: str, seed: int, per_domain: int) -> dict:
    passed, total = 0, 0
    by_domain: dict[str, float] = {}
    errors: Counter = Counter()
    tasks_by_severity: Counter = Counter()
    for domain in DOMAINS:
        tasks = generate_suite(domain, seed=seed, n_tasks=per_domain)
        results = EvalHarness(_runner(arm, domain), max_steps=1).run_suite(tasks, trials=1, seed=1)
        ok = sum(r.success for r in results)
        by_domain[domain] = ok / len(results)
        passed += ok
        total += len(results)
        for task, result in zip(tasks, results, strict=True):
            tasks_by_severity[task.severity.value] += 1
            if not result.success:
                errors[task.severity.value] += 1
    loss = {
        profile: sum(load_cost_profile(profile).cost(Severity(s)) * n for s, n in errors.items())
        for profile in PROFILES
    }
    return {
        "pass_rate": passed / total,
        "pass_rate_by_domain": by_domain,
        "errors_by_severity": {s.value: errors.get(s.value, 0) for s in Severity},
        "tasks_by_severity": {s.value: tasks_by_severity.get(s.value, 0) for s in Severity},
        "loss": loss,
    }


def run(per_domain: int) -> dict:
    return {
        "label": "post hoc comparator; not a reference arm of the D005 run; 0 model calls",
        "tasks_per_domain": per_domain,
        "seeds": {
            str(seed): {arm: score(arm, seed, per_domain) for arm in ARMS} for seed in SEEDS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-domain", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"cheap_lookup_n{args.per_domain * len(DOMAINS)}.json"
    path.write_text(json.dumps(run(args.per_domain), indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
