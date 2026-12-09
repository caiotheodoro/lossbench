"""The issue-#51 package move keeps scripts as thin compatibility entry points."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_full_run_script_is_a_thin_entry_point():
    script = (REPO / "scripts/full_run.py").read_text()
    assert len(script.splitlines()) <= 80
    assert "lossbench.run.cli" in script
    for module in (
        "pricing",
        "arms",
        "scoring",
        "inference",
        "provenance",
        "report",
        "cli",
    ):
        assert (REPO / "src/lossbench/run" / f"{module}.py").is_file()


def test_hf_publish_script_is_a_thin_entry_point_with_lazy_hub_import():
    script = (REPO / "packaging/hf/publish.py").read_text()
    assert len(script.splitlines()) <= 80
    assert "lossbench.publish" in script
    assert (REPO / "src/lossbench/publish/hf.py").is_file()
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import lossbench.publish.hf; "
            "raise SystemExit('huggingface_hub' in sys.modules or 'gradio' in sys.modules)",
        ],
        check=False,
    )
    assert probe.returncode == 0


def test_ci_validate_job_runs_the_typechecking_validate_gate_on_both_platforms():
    workflow = (REPO / ".github/workflows/ci.yml").read_text()
    validate_job = workflow.split("  validate:", 1)[1].split("  determinism:", 1)[0]
    assert "os: [ubuntu-latest, macos-latest]" in validate_job
    assert "run: make validate" in validate_job
