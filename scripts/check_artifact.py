"""Committed-artifact gate: the artifact in the tree is what HEAD produces.

Checks, for the single run directory under artifacts/:

1. ``runconfig.git_revision`` is recorded and the run was not made from a
   dirty tree. If the revision is not in this history (a squash-merge
   discards it) that is a warning for a regenerable stub artifact and a
   failure for a real-inference artifact, which cannot be re-derived.
2. Re-running full_run with the recorded seed / n_tasks / trials / max_steps /
   cost model reproduces report.md, intervals.json, the contamination
   certificate and the leaderboard, modulo runtime metadata.
3. For a real-inference artifact, which cannot be re-run without paying
   again: completions.jsonl matches the hash the run recorded, and re-scoring
   from it (full_run --replay-completions, zero calls) reproduces every
   leaderboard row, every paired comparison and the per-arm H1 figures.

Usage: python -m scripts.check_artifact --regenerate-into <empty tmp dir>
Exit 0 when both hold, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from lossbench.runners.recording import COMPLETIONS_FILE, file_sha256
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


def _score_rows(leaderboard: dict) -> list[dict]:
    return [
        {k: v for k, v in row.items() if k != "mean_duration_ms"}
        for row in leaderboard.get("models", []) + leaderboard.get("floors", [])
    ]


def compare_replay(original: Path, replayed: Path) -> bool:
    """Do the stored completions give the stored scores?

    Compares what a re-score can reproduce: leaderboard rows (model and
    reference arms), every paired comparison and family, and each arm's H1
    row except its class. The replay's runner label, arm class and H1
    evidence differ by design: a replay is not a run.
    """
    ok = True
    lead_a = json.loads((original / "leaderboard.json").read_text())
    lead_b = json.loads((replayed / "leaderboard.json").read_text())
    int_a = json.loads((original / "intervals.json").read_text())
    int_b = json.loads((replayed / "intervals.json").read_text())

    def arm_rows(doc: dict) -> dict:
        return {
            arm: {k: v for k, v in row.items() if k not in ("class", "class_eligible")}
            for arm, row in doc["h1"]["arms"].items()
        }

    checks = {
        "leaderboard rows": _score_rows(lead_a) == _score_rows(lead_b),
        "paired comparisons": int_a["comparisons"] == int_b["comparisons"],
        "comparison families": int_a["families"] == int_b["families"],
        "H1 arm rows": arm_rows(int_a) == arm_rows(int_b),
    }
    for name, same in checks.items():
        print(f"replay, {name}: {'reproduced' if same else 'DIFFER'}")
        ok = ok and same
    return ok


def check_real_artifact(committed: Path, runconfig: dict, into: Path) -> bool:
    """Hash check plus replay for a real-inference artifact."""
    completions = committed / COMPLETIONS_FILE
    recorded = ((runconfig.get("endpoint") or {}).get("completions") or {}).get("sha256")
    if not completions.exists() or not recorded:
        print(f"real-inference artifact without a recorded {COMPLETIONS_FILE}: cannot re-score")
        return False
    if file_sha256(completions) != recorded:
        print(f"{COMPLETIONS_FILE} does not match the hash recorded in runconfig.json")
        return False
    subprocess.run(
        [
            sys.executable, "-m", "scripts.full_run",
            "--out", str(into),
            "--seed", str(runconfig["seed"]),
            "--n-tasks", str(runconfig["n_tasks"]),
            "--trials", str(runconfig["trials"]),
            "--max-steps", str(runconfig["max_steps"]),
            "--cost-model", runconfig["cost_model"],
            "--models", ",".join(runconfig["model_ids"]),
            "--replay-completions", str(completions),
        ],
        check=True,
        cwd=REPO,
    )
    return compare_replay(committed, _run_dir(into))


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
        print("committed artifact is a real-inference run; re-scoring its stored completions")
        same = check_real_artifact(committed, runconfig, args.regenerate_into)
        return 0 if same and status == "ok" else 1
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
