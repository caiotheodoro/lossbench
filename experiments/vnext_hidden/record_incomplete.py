"""Record a registered D030 incomplete/infeasible outcome without scoring accuracy."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    from .incomplete_forensics import build_incomplete_cost_block
except ImportError:  # direct script execution
    from incomplete_forensics import build_incomplete_cost_block

from lossbench.vnext.pilot import incomplete_summary  # noqa: E402

LABELS = {"INCOMPLETE_NO_MODEL_EVIDENCE", "INFEASIBLE_CONTEXT", "INSTRUMENT_INVALID"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", choices=sorted(LABELS), required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.manifest / "manifest.json").exists():
        shutil.copyfile(args.manifest / "manifest.json", args.out / "run_manifest.json")
    summary = incomplete_summary(args.reason, args.label)
    summary["cost"] = build_incomplete_cost_block(
        args.out,
        recording_wall_seconds=time.perf_counter() - started_wall,
        recording_cpu_seconds=time.process_time() - started_cpu,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"outcome_label": args.label}, sort_keys=True))


if __name__ == "__main__":
    main()
