"""Committed-artifact gate: the artifact in the tree is what HEAD produces.

Checks, for EVERY run directory under artifacts/ (a paid run written with
``--out artifacts`` sits next to the stub run; requiring exactly one
directory made this gate raise at the moment it mattered most):

1. ``runconfig.git_revision`` is recorded and the run was not made from a
   dirty tree. If the revision is not in this history (a squash-merge
   discards it) that is a warning for a regenerable stub artifact and a
   failure for a real-inference artifact, which cannot be re-derived.
2. Re-running full_run with the recorded seed / n_tasks / trials / max_steps /
   cost model reproduces report.md, intervals.json, the contamination
   certificate and the leaderboard, modulo runtime metadata.
3. For a real-inference artifact, which cannot be re-run without paying
   again: completions.jsonl matches the hash the run recorded;
   artifact_manifest.json exactly binds the committed file set, byte counts
   and SHA-256 of every regular evidence file (server_calls.jsonl, model
   cards, reports, certificates, logs and annexes included); and re-scoring
   from completions (full_run --replay-completions, zero calls) reproduces
   every leaderboard row, every paired comparison, the per-arm H1 figures
   and, for a run whose H1 block is model evidence, every H1 pair row
   including its verdict. The manifest cannot hash itself; in a git checkout
   its HEAD blob is the anchor for that fixed point. The gitignored binary
   workload ledger remains outside committed manifest coverage, as the
   manifest itself states.

Usage: python -m scripts.check_artifact --regenerate-into <empty tmp dir>
Exit 0 when all hold for every run directory, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from lossbench.artifact_manifest import verify_manifest
from lossbench.generate.prompt import PROMPT_VERSION_ENV
from lossbench.run.regimes import selection_for_harness_id
from lossbench.runners.recording import COMPLETIONS_FILE, file_sha256
from lossbench.util.strict_json import strict_json_loads
from scripts.check_determinism import _run_dir, _run_dirs, compare

REPO = Path(__file__).resolve().parent.parent


def committed_run_dirs() -> list[Path]:
    """Every committed run directory. At least one must exist."""
    dirs = _run_dirs(REPO / "artifacts")
    if not dirs:
        raise RuntimeError(f"no run directory under {REPO / 'artifacts'}")
    return dirs


def committed_run_dir() -> Path:
    """The committed stub run (the regenerable pipeline artifact)."""
    stubs = [
        d
        for d in committed_run_dirs()
        if strict_json_loads((d / "runconfig.json").read_text()).get("runner") == "stub"
    ]
    if len(stubs) != 1:
        raise RuntimeError(f"expected exactly one committed stub run, found {len(stubs)}")
    return stubs[0]


def _prompt_replay_env(runconfig: dict) -> dict[str, str]:
    """Environment for regenerating/replaying exactly the recorded prompt condition.

    A run recorded before D011 has no prompt_version key, which is the governed
    historical encoding of prompt version 1. The artifact's own stamp is
    binding for both real-completion replay and regenerable stub artifacts.
    """
    value = runconfig.get("prompt_version", 1)
    if type(value) is not int or value not in (1, 2, 3):
        raise RuntimeError(
            "artifact runconfig has invalid prompt_version; expected strict "
            f"integer 1, 2, or 3, got {value!r}"
        )
    return {**os.environ, PROMPT_VERSION_ENV: str(value)}


def _harness_args(runconfig: dict) -> list[str]:
    """CLI selection needed to reproduce this artifact, never to relabel it."""

    harness_id = runconfig.get("harness_id")
    if harness_id is None:
        # Under-stamped historical bytes can be reproduced only through the
        # explicitly separated legacy machinery gate; this does not stamp or
        # rewrite the committed artifact.
        return ["--harness", "legacy-frozen", "--legacy-byte-reproduction"]
    selection = selection_for_harness_id(harness_id)
    if selection is None:
        raise RuntimeError(f"artifact records unknown harness_id {harness_id!r}")
    return ["--harness", selection]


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
    lead_a = strict_json_loads((original / "leaderboard.json").read_text())
    lead_b = strict_json_loads((replayed / "leaderboard.json").read_text())
    int_a = strict_json_loads((original / "intervals.json").read_text())
    int_b = strict_json_loads((replayed / "intervals.json").read_text())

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
    if int_a["h1"].get("evidence") == "model":
        # The replay's own h1 block tests nothing (a replay is not a run).
        # full_run also re-scores the replayed arms under the endpoint-arm
        # rule so the pair rows and verdicts can be compared.
        rescored = int_b.get("h1_rescored_for_comparison") or {}
        checks["H1 pair rows and verdicts"] = int_a["h1"]["pairs"] == rescored.get("pairs")
    for name, same in checks.items():
        print(f"replay, {name}: {'reproduced' if same else 'DIFFER'}")
        ok = ok and same
    return ok


def check_real_artifact(committed: Path, runconfig: dict, into: Path) -> bool:
    """Manifest/hash check plus replay for a real-inference artifact."""
    completions = committed / COMPLETIONS_FILE
    recorded = ((runconfig.get("endpoint") or {}).get("completions") or {}).get("sha256")
    if not completions.exists() or not recorded:
        print(f"real-inference artifact without a recorded {COMPLETIONS_FILE}: cannot re-score")
        return False
    if file_sha256(completions) != recorded:
        print(f"{COMPLETIONS_FILE} does not match the hash recorded in runconfig.json")
        return False
    manifest_errors, manifest_warnings = verify_manifest(committed, git_repo=REPO)
    for warning in manifest_warnings:
        print(f"artifact manifest WARNING: {warning}")
    for error in manifest_errors:
        print(f"artifact manifest violation: {error}")
    if manifest_errors:
        return False
    print("artifact manifest: file set and hashes reproduced")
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
            "--metric-version", str(runconfig.get("metric_version", 1)),
            "--replay-completions", str(completions),
            *_harness_args(runconfig),
        ],
        check=True,
        cwd=REPO,
        env=_prompt_replay_env(runconfig),
    )
    return compare_replay(committed, _run_dir(into))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate-into", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for number, committed in enumerate(committed_run_dirs()):
        print(f"== {committed.name}")
        into = args.regenerate_into / f"check-{number}"
        into.mkdir(parents=True, exist_ok=False)
        results.append(check_one(committed, into))
    return max(results)


def check_one(committed: Path, into: Path) -> int:
    """Check one committed run directory; 0 when it holds, 1 otherwise."""
    runconfig = strict_json_loads((committed / "runconfig.json").read_text())
    status, message = revision_status(runconfig)
    print(message)
    if status == "bad":
        return 1
    if runconfig.get("runner") != "stub":
        print("committed artifact is a real-inference run; re-scoring its stored completions")
        same = check_real_artifact(committed, runconfig, into)
        return 0 if same and status == "ok" else 1
    lock_now = hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest()
    if runconfig.get("uv_lock_sha256") != lock_now:
        print(
            f"recorded uv_lock_sha256 {runconfig.get('uv_lock_sha256')} is not the "
            f"sha256 of uv.lock at HEAD ({lock_now}): regenerate the artifact"
        )
        return 1
    print("uv.lock: sha256 matches the recorded lock hash")
    if status == "unresolved":
        print(
            "WARNING: recorded revision is not in this history (expected after a "
            "squash-merge). The regeneration check below is binding; regenerate "
            "the artifact to refresh the recorded revision."
        )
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
            "--metric-version", str(runconfig.get("metric_version", 1)),
            *_harness_args(runconfig),
        ],
        check=True,
        cwd=REPO,
        env=_prompt_replay_env(runconfig),
    )
    same = compare(committed, _run_dir(into))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
