"""Portable supplementary replay-only audit for a D030 incomplete artifact.

No scoring, completion-outcome inspection, network access or model calls.  The
output is written atomically to the requested path (default:
``operational_audit.json`` inside the artifact directory).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.vnext_hidden.incomplete_forensics import audit_incomplete_artifact  # noqa: E402


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=ROOT / "experiments/vnext_hidden/results/model_pilot_v0_phi4mini",
        help="incomplete artifact directory",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="repository root used only to hash the frozen protocol document",
    )
    parser.add_argument("--output", type=Path, default=None, help="audit JSON output path")
    args = parser.parse_args()
    result = audit_incomplete_artifact(args.directory, args.repo_root)
    output = args.output or args.directory / "operational_audit.json"
    write_json_atomic(output, result)
    print(
        json.dumps(
            {
                "pass": result["pass"],
                "artifact_integrity_pass": result["artifact_integrity_pass"],
                "protocol_exact_pass": result["protocol_exact_pass"],
                "eval_rows": result["counts"]["eval_rows"],
                "terminal_unmirrored_rows": result["counts"]["terminal_unmirrored_rows"],
            },
            sort_keys=True,
        )
    )
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
