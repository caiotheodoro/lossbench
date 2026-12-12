import json
import os
import subprocess
import sys
from pathlib import Path

from lossbench.generate.prompt import PROMPT_VERSION_ENV


def test_stakes_artifact_regenerates():
    result = subprocess.run(
        [sys.executable, "scripts/stakes_usd.py", "--check"],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, PROMPT_VERSION_ENV: "2"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_readme_quotes_the_stakes_field():
    doc = json.loads(Path("derived-artifacts/stakes-usd-seed7/stakes.json").read_text())
    row = doc["profiles"]["usd_back_office_v1"]["pick_by_accuracy_vs_loss"]
    usd = row["usd_per_1000_tasks"]
    lo, hi = row["ci95_per_1000_tasks"]
    readme = Path("README.md").read_text()
    assert f"${usd:,.2f} per 1,000 tasks" in readme
    assert f"[${lo:,.2f}, ${hi:,.2f}]" in readme


def test_stakes_are_labelled_post_hoc_not_h1():
    doc = json.loads(Path("derived-artifacts/stakes-usd-seed7/stakes.json").read_text())
    assert "post hoc" in doc["label"]
    assert "not H1 evidence" in doc["label"]
    sensitivity = doc["profiles"]["usd_back_office_v1"]["exposure_aligned_sensitivity"]
    assert sensitivity["label"] == "post hoc construct sensitivity (D037); not confirmatory"
