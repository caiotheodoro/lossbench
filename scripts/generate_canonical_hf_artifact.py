"""Generate the immutable canonical HF digest artifact in an isolated process.

This is development-time reproducibility machinery, not runtime trust, external
publication, inference, training, or measurement. Run with ``python -I`` so no
parent-process Python path or registry state can affect generation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.canonical_hf_artifact import canonical_artifact_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write artifact bytes to this path")
    args = parser.parse_args()
    data = canonical_artifact_bytes()
    if args.output is None:
        sys.stdout.buffer.write(data)
    else:
        args.output.write_bytes(data)
        print(f"wrote {args.output} ({len(data)} bytes)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
