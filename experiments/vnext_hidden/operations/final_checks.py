"""Run final feasible checks with child wall/CPU accounting.

Portable repository/artifact paths are explicit.  The whitespace check compares
the working tree with the merge-base of ``origin/main`` and ``HEAD``, so it is a
meaningful branch diff check rather than an empty clean-tree diff.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "experiments/vnext_hidden/results/model_pilot_v0_phi4mini"


def child_cpu() -> float:
    times = os.times()
    return times.children_user + times.children_system


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--skip-full-pytest", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    out = args.artifact_dir.resolve()
    output = args.output or out / "final_checks.json"
    checks: list[dict[str, Any]] = []

    def run(name: str, argv: list[str]) -> None:
        wall = time.perf_counter()
        cpu = child_cpu()
        proc = subprocess.run(
            argv,
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        checks.append(
            {
                "name": name,
                "argv": argv,
                "returncode": proc.returncode,
                "wall_seconds": time.perf_counter() - wall,
                "cpu_seconds_children": child_cpu() - cpu,
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-1000:],
            }
        )

    run(
        "ruff_strict_superset",
        [
            "uv",
            "run",
            "ruff",
            "check",
            "src",
            "tests",
            "scripts",
            "packaging",
            "experiments/vnext_hidden",
        ],
    )
    if args.skip_full_pytest:
        run(
            "pytest_focused_vnext",
            [
                "uv",
                "run",
                "pytest",
                "-q",
                "tests/test_vnext_hidden_pilot.py",
                "tests/test_vnext_hidden_state.py",
                "tests/test_local_llm_cache.py",
            ],
        )
    else:
        run("pytest_full", ["uv", "run", "pytest", "-q"])

    merge_base = subprocess.run(
        ["git", "merge-base", args.base_ref, "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    base = merge_base.stdout.strip()
    if merge_base.returncode == 0 and base:
        run("git_diff_check_branch_worktree_vs_merge_base", ["git", "diff", "--check", base])
    else:
        checks.append(
            {
                "name": "git_merge_base_for_diff_check",
                "argv": ["git", "merge-base", args.base_ref, "HEAD"],
                "returncode": merge_base.returncode,
                "wall_seconds": 0.0,
                "cpu_seconds_children": 0.0,
                "stdout_tail": merge_base.stdout[-1000:],
                "stderr_tail": merge_base.stderr[-1000:],
            }
        )
    run("make_determinism", ["make", "determinism"])
    run("make_artifact_check", ["make", "artifact-check"])
    run(
        "validate_pilot_replay",
        [
            "uv",
            "run",
            "python",
            "experiments/vnext_hidden/validate_pilot.py",
            str(out),
            "--require-zero-model-calls",
        ],
    )
    run(
        "operational_incomplete_audit",
        [
            "uv",
            "run",
            "python",
            "experiments/vnext_hidden/operations/incomplete_audit.py",
            str(out),
        ],
    )

    patterns = [
        ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
        ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
        ("github_token", re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}\b")),
        ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
        ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ]
    wall = time.perf_counter()
    cpu = child_cpu()
    scan_hits = []
    scan_files = 0
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        text=True,
    ).splitlines()
    for relative in sorted(set(files)):
        path = root / relative
        if not path.is_file() or ".git" in path.parts:
            continue
        try:
            data = path.read_text(errors="ignore")
        except (UnicodeDecodeError, OSError):
            continue
        scan_files += 1
        for name, pattern in patterns:
            for match in pattern.finditer(data):
                scan_hits.append(
                    {
                        "file": relative,
                        "pattern": name,
                        "line": data.count("\n", 0, match.start()) + 1,
                    }
                )
    checks.append(
        {
            "name": "privacy_secret_pattern_scan",
            "returncode": 1 if scan_hits else 0,
            "wall_seconds": time.perf_counter() - wall,
            "cpu_seconds_children": child_cpu() - cpu,
            "files_scanned": scan_files,
            "hits": scan_hits,
            "patterns": [name for name, _ in patterns],
        }
    )
    result = {
        "schema_version": "d030-final-checks-v2",
        "pass": all(row["returncode"] == 0 for row in checks),
        "checks": checks,
        "total_wall_seconds": sum(float(row["wall_seconds"]) for row in checks),
        "total_cpu_seconds_children": sum(float(row["cpu_seconds_children"]) for row in checks),
        "diff_check_meaning": (
            "git diff --check <merge-base> compares the branch/worktree against the "
            "merge-base of origin/main and HEAD"
        ),
    }
    write_json_atomic(output, result)
    print(
        json.dumps(
            {
                "pass": result["pass"],
                "wall": result["total_wall_seconds"],
                "cpu": result["total_cpu_seconds_children"],
            },
            sort_keys=True,
        )
    )
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
