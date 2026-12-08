"""Write the non-circular HSR-micro freeze object outside the measurement tree."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.hsr_micro import sha256_file, utc_now  # noqa: E402

HARNESS_FILES = [
    "docs/HSR-MICRO-V1.md",
    "src/lossbench/schema.py",
    "src/lossbench/eval/harness.py",
    "src/lossbench/vnext/controls.py",
    "src/lossbench/vnext/hidden_state.py",
    "src/lossbench/vnext/pilot_v1.py",
    "src/lossbench/vnext/hsr_micro.py",
    "src/lossbench/vnext/hsr_micro_audit.py",
    "src/lossbench/vnext/hsr_micro_conformance.py",
    "experiments/local_llm/serve.py",
    "experiments/hsr_micro_v1/preflight_hsr.py",
    "experiments/hsr_micro_v1/generate_hsr.py",
    "experiments/hsr_micro_v1/score_hsr.py",
    "experiments/hsr_micro_v1/validate_hsr.py",
    "experiments/hsr_micro_v1/seal_hsr.py",
    "experiments/hsr_micro_v1/seal_validation.py",
    "experiments/hsr_micro_v1/close_costs.py",
    "experiments/hsr_micro_v1/run_mock_tests.py",
    "experiments/hsr_micro_v1/write_freeze.py",
    "tests/test_vnext_hidden_hsr_micro.py",
]


def git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mock-test-report", type=Path, required=True)
    args = parser.parse_args()
    head = git(["rev-parse", "HEAD"])
    status = git(["status", "--short"])
    files = {}
    missing = []
    for name in HARNESS_FILES:
        path = ROOT / name
        if path.exists():
            files[name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        else:
            missing.append(name)
    try:
        mock_report = json.loads(args.mock_test_report.read_text())
    except (OSError, json.JSONDecodeError):
        mock_report = {}
    mock_report_valid = (
        mock_report.get("pass") is True
        and mock_report.get("mock_only") is True
        and mock_report.get("model_inference") == 0
        and mock_report.get("exit_code") == 0
        and mock_report.get("mutation_gates", {}).get("pass") is True
    )
    freeze = {
        "schema_version": "hsr-micro-protocol-freeze-v1",
        "created_at": utc_now(),
        "freeze_commit": head,
        "clean_tree_at_freeze_write": status == "",
        "git_status_short": status,
        "root_of_trust": {
            "kind": "content-addressed git commit plus this external freeze object",
            "freeze_commit": head,
            "protocol_sha256": files.get("docs/HSR-MICRO-V1.md", {}).get("sha256"),
            "topology": (
                "protocol+harness are frozen in freeze_commit; this file is written outside the repository "
                "after that commit and binds the commit, file hashes, clean-tree state, and pre-inference "
                "mock-test output. It is copied byte-for-byte into evidence. The copy is evidentiary only if "
                "its hash equals the value recorded before generation. Hash chains are anchored to this root "
                "but remain procedural tamper evidence, not protection against a motivated operator who controls "
                "the machine before anchoring."
            ),
        },
        "harness_files": files,
        "missing_harness_files": missing,
        "mock_test_report": {
            "path": str(args.mock_test_report),
            "sha256": sha256_file(args.mock_test_report),
            "bytes": args.mock_test_report.stat().st_size,
            "pass_validated": mock_report_valid,
        },
        "quarantine_binding": True,
    }
    if missing or status or not mock_report_valid:
        freeze["freeze_valid"] = False
    else:
        freeze["freeze_valid"] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"out": str(args.out), "freeze_valid": freeze["freeze_valid"], "freeze_commit": head},
            sort_keys=True,
        )
    )
    if not freeze["freeze_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
