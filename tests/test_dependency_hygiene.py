"""Dependency placement guard for the benchmark core (issue #51)."""

import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_control_plane_packages_are_not_runtime_benchmark_dependencies():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    runtime = set(pyproject["project"]["dependencies"])
    for package in ("fastapi", "uvicorn[standard]", "opentelemetry-api"):
        assert package not in {dep.split(">=", 1)[0] for dep in runtime}
    control = set(pyproject["project"]["optional-dependencies"]["control"])
    assert any(dep.startswith("fastapi") for dep in control)
    assert any(dep.startswith("uvicorn") for dep in control)
    assert any(dep.startswith("opentelemetry-api") for dep in control)


def test_duckdb_stays_runtime_because_full_run_writes_the_audit_ledger():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    runtime = set(pyproject["project"]["dependencies"])
    assert any(dep.startswith("duckdb") for dep in runtime)
    full_run = (REPO / "src/lossbench/run/cli.py").read_text()
    assert "AuditLedger" in full_run
    assert "workload.duckdb" in full_run


def test_importing_lossbench_does_not_import_control_plane_modules():
    code = (
        "import sys; import lossbench; "
        "blocked={'fastapi','uvicorn','opentelemetry'}; "
        "loaded=blocked & set(sys.modules); "
        "raise SystemExit(1 if loaded else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, check=False)
    assert result.returncode == 0
