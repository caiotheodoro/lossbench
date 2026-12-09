"""Build/check the frozen-completion operational-loss metadata audit.

    uv run python scripts/operational_loss_replay.py          write the audit
    uv run python scripts/operational_loss_replay.py --check  fail when stale

Zero model calls. The artifact is an audit of what frozen completions can and
cannot support; it is not a loss measurement and not inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lossbench.replay.completion_metadata import completion_metadata_audit

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
OUT = ROOT / "derived-artifacts/operational_loss_replay.json"


def render() -> str:
    """Canonical audit JSON bytes as text."""
    return json.dumps(completion_metadata_audit(RUN), indent=2, sort_keys=True) + "\n"


def main() -> int:
    expected = render()
    if "--check" in sys.argv[1:]:
        if not OUT.exists():
            print(f"missing {OUT}; run scripts/operational_loss_replay.py", file=sys.stderr)
            return 1
        if OUT.read_text() != expected:
            print(f"stale {OUT}; run scripts/operational_loss_replay.py", file=sys.stderr)
            return 1
        print(f"{OUT} regenerates byte-identically")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(expected)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
