"""Determinism gate: two full runs from the same seed must agree byte-for-byte
on report.md and the contamination certificate, and modulo generated_at on the
leaderboard and intervals. Exit 0 when identical, 1 otherwise.

Usage: python -m scripts.check_determinism <out_dir_a> <out_dir_b>
The two directories are the --out roots of two full_run invocations. They are
arguments (not fixed /tmp paths) so concurrent checkouts on one machine cannot
compare each other's runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from lossbench.util.strict_json import strict_json_loads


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


# Files whose bytes legitimately differ between two runs of one configuration.
BINARY_RUNTIME_FILES = frozenset({"workload.duckdb"})
# runconfig.json keys that describe when and where a run happened, not what
# it computed. The lock hash is checked against uv.lock by check_artifact.
RUNCONFIG_RUNTIME_KEYS = frozenset({"run_id", "git_revision", "git_dirty", "uv_lock_sha256"})


def _files(run_dir: Path) -> set[str]:
    return {
        p.relative_to(run_dir).as_posix()
        for p in run_dir.rglob("*")
        if p.is_file() and p.name not in BINARY_RUNTIME_FILES
    }


def _runconfig(run_dir: Path) -> dict:
    doc = strict_json_loads((run_dir / "runconfig.json").read_text())
    return {k: v for k, v in doc.items() if k not in RUNCONFIG_RUNTIME_KEYS}


def compare(a_dir: Path, b_dir: Path) -> bool:
    """Every file in the two run directories must agree.

    The file sets must be equal (a card or file present on one side only is
    a violation), every model card must be byte-identical, and runconfig.json
    must agree outside its runtime keys. Before this, model cards and
    runconfig were not read, so an edited committed card passed the gate.
    """
    ok = True
    a_files, b_files = _files(a_dir), _files(b_dir)
    if a_files != b_files:
        print(
            "file sets differ: only in first "
            f"{sorted(a_files - b_files)}, only in second {sorted(b_files - a_files)}"
        )
        ok = False
    else:
        print(f"file set: identical ({len(a_files)} files)")
    cards = sorted(n for n in a_files & b_files if n.startswith("model_cards/"))
    bad_cards = [
        n
        for n in cards
        if _normalized((a_dir / n).read_text()) != _normalized((b_dir / n).read_text())
    ]
    if bad_cards:
        print(f"determinism violation in model cards: {bad_cards}")
        ok = False
    else:
        print(f"model cards: {len(cards)} byte-identical")
    if _runconfig(a_dir) != _runconfig(b_dir):
        print("runconfig.json differs beyond runtime keys")
        ok = False
    else:
        print("runconfig.json: identical modulo runtime keys")
    handled = {"report.md", "contamination_certificate.json", "intervals.json",
               "leaderboard.json", "runconfig.json", *cards}
    unchecked = sorted((a_files & b_files) - handled)
    for name in unchecked:
        if (a_dir / name).read_bytes() != (b_dir / name).read_bytes():
            print(f"determinism violation in {name}")
            ok = False
        else:
            print(f"{name}: byte-identical")
    for name in ("report.md", "contamination_certificate.json", "intervals.json"):
        a = _normalized((a_dir / name).read_text())
        b = _normalized((b_dir / name).read_text())
        if a != b:
            print(f"determinism violation in {name}")
            ok = False
        else:
            print(f"{name}: byte-identical (modulo generated_at)")
    la = _strip_runtime(strict_json_loads((a_dir / "leaderboard.json").read_text()))
    lb = _strip_runtime(strict_json_loads((b_dir / "leaderboard.json").read_text()))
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
