"""Evaluate the finance-v2 contamination prefreeze evidence gate.

Without a future evidence-input binding this command must fail closed: no
registered freeze artifact, run artifact, measurement readiness, or outcome
exists. It performs zero inference and zero network access and never parses
leaderboard rows or model outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lossbench.contamination.finance_v2_prefreeze_design import (
    DESIGN_ARTIFACT_RELATIVE_PATH,
    repo_root_from_module,
)
from lossbench.contamination.finance_v2_prefreeze_gate import (
    STATUS_FAIL_CLOSED,
    evaluate_prefreeze_gate,
    gate_exit_code,
    write_gate_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=None)
    parser.add_argument("--evidence-inputs", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--expect-fail-closed",
        action="store_true",
        help=(
            "validation mode: exit 0 only when the current report is exactly "
            "fail_closed_not_registered_not_measured"
        ),
    )
    args = parser.parse_args(argv)
    if args.expect_fail_closed and args.evidence_inputs is not None:
        parser.error("--expect-fail-closed cannot be combined with --evidence-inputs")

    root = repo_root_from_module()
    design_path = args.design or root / DESIGN_ARTIFACT_RELATIVE_PATH
    if not design_path.is_absolute():
        design_path = root / design_path
    try:
        design_document = json.loads(design_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read design artifact {design_path}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(design_document, dict):
        print(f"design artifact {design_path} is not a JSON object", file=sys.stderr)
        return 1

    evidence = None
    if args.evidence_inputs is not None:
        evidence_path = args.evidence_inputs
        if not evidence_path.is_absolute():
            evidence_path = root / evidence_path
        try:
            loaded_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read evidence inputs {evidence_path}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(loaded_evidence, dict):
            print(f"evidence inputs {evidence_path} are not a JSON object", file=sys.stderr)
            return 2
        evidence = loaded_evidence

    report = evaluate_prefreeze_gate(design_document, repo_root=root, evidence_inputs=evidence)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        report_path = args.report
        if not report_path.is_absolute():
            report_path = root / report_path
        try:
            write_gate_report(report, report_path, overwrite=args.overwrite)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"wrote {report_path}")
    else:
        print(rendered, end="")
    print(f"finance-v2 contamination prefreeze gate status: {report['status']}", file=sys.stderr)
    if args.expect_fail_closed:
        expected = (
            report["status"] == STATUS_FAIL_CLOSED
            and report["contamination_precondition_satisfied"] is False
            and report["measurement_readiness"] == "not_ready"
            and report["finance_v2_outcome_rows_inspected"] is False
        )
        print(
            "expected prefreeze fail-closed state: "
            + ("confirmed" if expected else "NOT CONFIRMED"),
            file=sys.stderr,
        )
        return 0 if expected else 1
    return gate_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
