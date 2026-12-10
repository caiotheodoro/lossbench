"""Build a zero-inference finance-v2 prefreeze pair and contamination audit.

This is machinery only. It does not register or freeze a suite, smoke a seed,
call a model or network, inspect outcomes, or establish measurement readiness.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lossbench.contamination.finance_v2_audit import (
    audit_finance_v2_builds,
    write_finance_v2_audit,
)
from lossbench.generate import DOMAINS
from lossbench.generate.finance_v2 import FinanceV2PrefreezeError
from lossbench.generate.finance_v2_disjoint import generate_finance_v2_train_eval_pair


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=(*DOMAINS, "all"), default="all")
    parser.add_argument("--suite-seed", type=int, required=True)
    parser.add_argument("--n-tasks-per-role", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.n_tasks_per_role < 1:
        parser.error("--n-tasks-per-role must be positive")
    targets = (
        args.output_dir / "finance_v2_contamination_audit.json",
        args.output_dir / "finance_v2_nearest_neighbour_report.json",
    )
    if not args.overwrite and any(path.exists() for path in targets):
        print("refusing to overwrite existing finance-v2 audit outputs", file=sys.stderr)
        return 2
    domains = DOMAINS if args.domain == "all" else (args.domain,)
    try:
        builds = [
            generate_finance_v2_train_eval_pair(
                domain,
                suite_seed=args.suite_seed,
                n_tasks_per_role=args.n_tasks_per_role,
            )
            for domain in domains
        ]
        result = audit_finance_v2_builds(builds)
        audit_path, report_path = write_finance_v2_audit(result, args.output_dir)
    except (FinanceV2PrefreezeError, ValueError) as exc:
        print(f"finance-v2 contamination build failed closed: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {audit_path}")
    print(f"wrote {report_path}")
    print(f"prefreeze audit verdict: {result.audit['verdict']} (not measurement registration)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
