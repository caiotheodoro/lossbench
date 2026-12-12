"""Check the committed immutable canonical HF artifact against pristine regeneration.

The regeneration command is a fresh ``python -I`` subprocess. It uses the
shipped source tree directly and does not inherit parent-process extension
registry state. The comparison is exact bytes. This is validation machinery,
not runtime trust, external publication, inference, training, or measurement.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "src" / "lossbench" / "data" / "canonical_finance_v1_digests.json"
GENERATOR = ROOT / "scripts" / "generate_canonical_hf_artifact.py"


def main() -> int:
    result = subprocess.run(
        [sys.executable, "-I", str(GENERATOR)],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr.decode("utf-8", errors="replace"))
        print("canonical artifact pristine regeneration failed", file=sys.stderr)
        return result.returncode
    expected = ARTIFACT.read_bytes()
    if result.stdout != expected:
        print(
            "canonical artifact differs from pristine regeneration "
            f"(committed {len(expected)} bytes, regenerated {len(result.stdout)} bytes)",
            file=sys.stderr,
        )
        return 1
    print(f"reproduced canonical artifact exactly ({len(expected)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
