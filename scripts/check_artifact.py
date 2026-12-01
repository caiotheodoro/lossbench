"""Committed-artifact gate: the artifact in the tree is what HEAD produces.

Checks, for the single run directory under artifacts/:

1. ``runconfig.git_revision`` is recorded and the run was not made from a
   dirty tree. If the revision is not in this history (a squash-merge
   discards it) that is a warning for a regenerable stub artifact and a
   failure for a real-inference artifact, which cannot be re-derived.
2. Re-running full_run with the recorded seed / n_tasks / trials / max_steps /
   cost model reproduces report.md, intervals.json, the contamination
   certificate and the leaderboard, modulo runtime metadata.

Usage: python -m scripts.check_artifact --regenerate-into <empty tmp dir>
Exit 0 when both hold, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.check_determinism import _run_dir, compare

REPO = Path(__file__).resolve().parent.parent


def committed_run_dir() -> Path:
    return _run_dir(REPO / "artifacts")


def _git(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *argv], capture_output=True, text=True)


def revision_status(runconfig: dict) -> tuple[str, str]:
    """("ok" | "unresolved" | "bad", message) for the recorded revision.

    "unresolved" means the SHA is well-formed but is not in this history.
    That is what a squash-merge of the branch that generated the artifact
    leaves behind, so it is binding only when the artifact cannot be
    regenerated (a real-inference run); for a stub artifact the byte-level
    regeneration check is the stronger evidence that HEAD produces it.
    """
    revision = runconfig.get("git_revision")
    if not revision or revision == "unknown":
        return "bad", "runconfig records no git_revision"
    if runconfig.get("git_dirty"):
        return "bad", f"artifact was generated from a dirty tree at {revision}"
    if _git("rev-parse", "--git-dir").returncode != 0:
        return "ok", "not a git checkout; revision not verifiable here (skipped)"
    if _git("cat-file", "-e", f"{revision}^{{commit}}").returncode != 0:
        return "unresolved", f"git_revision {revision} does not resolve in this repository"
    if _git("merge-base", "--is-ancestor", revision, "HEAD").returncode != 0:
        return "unresolved", f"git_revision {revision} is not an ancestor of HEAD"
    return "ok", f"git_revision {revision} resolves and is an ancestor of HEAD"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate-into", type=Path, required=True)
    args = parser.parse_args()
    committed = committed_run_dir()
    runconfig = json.loads((committed / "runconfig.json").read_text())
    status, message = revision_status(runconfig)
    print(message)
    if status == "bad":
        return 1
    if runconfig.get("runner") != "stub":
        print("committed artifact is a real-inference run; regeneration needs a key (skipped)")
        return 0 if status == "ok" else 1
    if status == "unresolved":
        print(
            "WARNING: recorded revision is not in this history (expected after a "
            "squash-merge). The regeneration check below is binding; regenerate "
            "the artifact to refresh the recorded revision."
        )
    subprocess.run(
        [
            sys.executable, "-m", "scripts.full_run",
            "--out", str(args.regenerate_into),
            "--seed", str(runconfig["seed"]),
            "--n-tasks", str(runconfig["n_tasks"]),
            "--trials", str(runconfig["trials"]),
            "--max-steps", str(runconfig["max_steps"]),
            "--cost-model", runconfig["cost_model"],
            "--models", ",".join(runconfig["model_ids"]),
        ],
        check=True,
        cwd=REPO,
    )
    same = compare(committed, _run_dir(args.regenerate_into))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
