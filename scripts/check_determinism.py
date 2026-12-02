"""Determinism gate: two full runs from the same seed must agree byte-for-byte
on report.md and the contamination certificate, and modulo generated_at on the
leaderboard and intervals. Exit 0 when identical, 1 otherwise.

Usage: python -m scripts.check_determinism <out_dir_a> <out_dir_b>
The two directories are the --out roots of two full_run invocations. They are
arguments (not fixed /tmp paths) so concurrent checkouts on one machine cannot
compare each other's runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _run_dir(root: Path) -> Path:
    """full_run writes into a single per-run subdirectory; resolve it.

    Asserts exactly one run subdirectory exists rather than silently taking
    the alphabetically-first one -- a stale leftover dir from an earlier
    manual run would otherwise make this gate compare data that was never
    produced by the current two invocations.
    """
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if len(dirs) != 1:
        raise RuntimeError(
            f"expected exactly one run directory under {root}, found {len(dirs)}: {dirs}"
        )
    return dirs[0]


def _run_dirs(root: Path) -> list[Path]:
    """Every run directory under ``root``, sorted by name."""
    return [p for p in sorted(root.iterdir()) if p.is_dir()]


def _strip_runtime(doc: dict) -> dict:
    doc.pop("generated_at", None)
    for key in ("models", "floors"):
        for row in doc.get(key, []):
            row.pop("mean_duration_ms", None)
    return doc


def _normalized(text: str) -> str:
    """Strip runtime metadata (generated_at) before comparison."""
    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("- generated_at:")
    )


def compare(a_dir: Path, b_dir: Path) -> bool:
    ok = True
    for name in ("report.md", "contamination_certificate.json", "intervals.json"):
        a = _normalized((a_dir / name).read_text())
        b = _normalized((b_dir / name).read_text())
        if a != b:
            print(f"determinism violation in {name}")
            ok = False
        else:
            print(f"{name}: byte-identical (modulo generated_at)")
    la = _strip_runtime(json.loads((a_dir / "leaderboard.json").read_text()))
    lb = _strip_runtime(json.loads((b_dir / "leaderboard.json").read_text()))
    if la != lb:
        print("leaderboard differs beyond generated_at")
        ok = False
    else:
        print("leaderboard: identical modulo runtime metadata")
    return ok


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    return 0 if compare(_run_dir(Path(args[0])), _run_dir(Path(args[1]))) else 1


if __name__ == "__main__":
    sys.exit(main())
