"""Create the separate, cross-linked D034 validation evidence bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot_v1 import atomic_write_json, sha256_file, utc_now  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    if args.bundle.resolve() == args.evidence.resolve() or str(args.bundle.resolve()).startswith(
        str(args.evidence.resolve()) + "/"
    ):
        raise SystemExit("validation bundle must be outside the evidence directory")
    args.bundle.mkdir(parents=True, exist_ok=True)
    report_copy = args.bundle / "validation_report.json"
    shutil.copyfile(args.validation_report, report_copy)
    evidence_super = args.evidence / "artifact_supermanifest.json"
    report = json.loads(report_copy.read_text())
    evidence_hash = sha256_file(evidence_super)
    manifest = {
        "schema_version": "d034-validation-manifest-v1",
        "created_at": utc_now(),
        "validation_report": {
            "path": "validation_report.json",
            "sha256": sha256_file(report_copy),
            "bytes": report_copy.stat().st_size,
        },
        "evidence_supermanifest": {
            "path": str(evidence_super),
            "sha256": evidence_hash,
        },
        "bidirectional_crosslink_pass": report.get("evidence_supermanifest_sha256") == evidence_hash,
        "evidentiary_status": "first-class validation evidence in a separately sealed bundle",
    }
    atomic_write_json(args.bundle / "validation_manifest.json", manifest)
    print(json.dumps({"pass": manifest["bidirectional_crosslink_pass"]}, sort_keys=True))
    if not manifest["bidirectional_crosslink_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
