"""Exact collection-set probes for tests guarding frozen experiments."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFTEST = REPO / "tests/conftest.py"
EXPECTED_FROZEN_FILES = frozenset(
    {
        "tests/test_vnext_hidden_hsr_micro.py",
        "tests/test_vnext_hidden_pilot_v1.py",
        "tests/test_hsr_v13_terminal_power.py",
    }
)
PACKAGE_CONTROL = "tests/test_typing_scope.py"
COLLECTION_COUNT_RE = re.compile(r"^(tests/[^:]+\.py): ([0-9]+)\s*$")
NODEID_RE = re.compile(r"^(tests/\S+::\S+)\s*$")


def _conftest_frozen_files() -> frozenset[str]:
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"), filename=str(CONFTEST))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "FROZEN_EXPERIMENT_MODULES"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, set)
            assert all(isinstance(item, str) for item in value)
            return frozenset(value)
    raise AssertionError("FROZEN_EXPERIMENT_MODULES assignment is missing")


def _collect(marker: str | None, files: list[str]) -> dict[str, int]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
    ]
    if marker is not None:
        command.extend(["-m", marker])
    command.extend(files)
    proc = subprocess.run(
        command,
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"pytest collection probe failed for {marker!r}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    counts: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        count_match = COLLECTION_COUNT_RE.match(line)
        if count_match:
            counts[count_match.group(1)] = int(count_match.group(2))
            continue
        nodeid_match = NODEID_RE.match(line)
        if nodeid_match:
            module = nodeid_match.group(1).split("::", 1)[0]
            counts[module] = counts.get(module, 0) + 1
    return counts


def test_frozen_experiment_module_set_is_exactly_the_issue51_files() -> None:
    assert _conftest_frozen_files() == EXPECTED_FROZEN_FILES


def test_frozen_experiment_positive_and_negative_collection_probes() -> None:
    files = sorted(EXPECTED_FROZEN_FILES | {PACKAGE_CONTROL})

    unfiltered = _collect(None, files)
    frozen_only = _collect("frozen_experiment", files)
    for module in EXPECTED_FROZEN_FILES:
        assert unfiltered.get(module, 0) > 0, module
        assert frozen_only.get(module, 0) == unfiltered[module], module
    assert frozen_only.get(PACKAGE_CONTROL, 0) == 0

    package_suite = _collect("not frozen_experiment", files)
    assert package_suite.get(PACKAGE_CONTROL, 0) > 0
    assert all(package_suite.get(module, 0) == 0 for module in EXPECTED_FROZEN_FILES)
