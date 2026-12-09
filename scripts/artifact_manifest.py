"""Write or check the hash/file manifest of a real-inference artifact.

Usage:
    python -m scripts.artifact_manifest artifacts/<run_id> --write
    python -m scripts.artifact_manifest artifacts/<run_id> --check

``--write`` is additive integrity metadata for a frozen artifact: it does not
rewrite any measurement byte. After an annex such as server_calls.jsonl,
full_run.log, format_audit.json or h1_validity.json is added, the manifest
must be rewritten before the artifact is committed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lossbench.artifact_manifest import verify_manifest, write_manifest

REPO = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write artifact_manifest.json")
    mode.add_argument("--check", action="store_true", help="verify artifact_manifest.json")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    if not run_dir.is_absolute():
        run_dir = REPO / run_dir
    if args.write:
        path = write_manifest(run_dir)
        print(f"wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
        return 0

    errors, warnings = verify_manifest(run_dir, git_repo=REPO)
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"artifact manifest violation: {error}")
    if errors:
        return 1
    print("artifact manifest: file set and hashes reproduced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
