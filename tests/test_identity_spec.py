"""Focused documentation gates for the issue-8 identity/spec amendment."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

from lossbench.generate import generate_suite

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DATASET = "caiotheodoro/lossbench-finance-v1"
LEGACY_DATASET = "lossbench" + "-eval"
SPEC_PATH = ROOT / "docs" / "superpowers" / "specs" / "2026-08-14-regretbench-design.md"

PUBLICATION_SURFACES = (
    "README.md",
    "llms.txt",
    "docs/blog/lossbench-launch.md",
    "docs/blog/why-lossbench-significant.md",
    "docs/paper/lossbench-draft.md",
    "packaging/hf/README.md",
    "packaging/hf/dataset_card_template.md",
    "packaging/hf/eval.yaml",
    "packaging/hf/publish.py",
    "packaging/hf/publish_space.py",
    "packaging/hf/static_space.py",
    "scripts/publish_hf.py",
    "spaces/demo/README.md",
    "spaces/leaderboard/README.md",
    "src/lossbench/publish/hf.py",
)


def _load_exporter():
    path = ROOT / "packaging" / "hf" / "exporter.py"
    spec = importlib.util.spec_from_file_location("lossbench_hf_exporter_identity", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_spec_records_canonical_identity_and_issue8_shape_reconciliation():
    spec = re.sub(r"\s+", " ", SPEC_PATH.read_text(encoding="utf-8"))
    assert "public project name are `lossbench`" in spec
    assert f"canonical existing finance dataset identifier is `{CANONICAL_DATASET}`" in spec
    assert f"`{LEGACY_DATASET}` never shipped and is not a dataset target" in spec
    assert "one default config" in spec
    assert "eval seed 7 at 1,000 tasks per domain (3,000 rows)" in spec
    assert "train seed 101 at 500 tasks per domain (1,500 rows)" in spec
    assert "777/101" in spec
    assert "400/domain" in spec
    assert "stale pre-measurement snapshot" in spec
    assert "not the corrected payload target" in spec
    assert "nested objects/dicts" in spec
    assert "No consumer instruction may decode either field a second time" in spec


def test_live_publication_surfaces_do_not_target_the_never_shipped_dataset():
    offenders = []
    for relative in PUBLICATION_SURFACES:
        text = (ROOT / relative).read_text(encoding="utf-8")
        if LEGACY_DATASET in text:
            offenders.append(relative)
    assert offenders == []


def test_live_publication_surfaces_do_not_teach_a_second_object_decode():
    forbidden = (
        r"json\.loads\(\s*(?:task|row)\[[\"']initial_state[\"']\]",
        r"json\.loads\(\s*(?:task|row)\[[\"']gold[\"']\]",
    )
    offenders = []
    for relative in PUBLICATION_SURFACES + (
        "docs/superpowers/specs/2026-08-14-regretbench-design.md",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        if any(re.search(pattern, text) for pattern in forbidden):
            offenders.append(relative)
    assert offenders == []


def test_exported_jsonl_row_has_nested_initial_state_and_gold(tmp_path):
    exporter = _load_exporter()
    tasks = generate_suite("reconciliation", seed=7, n_tasks=1)
    out = tmp_path / "eval.jsonl"
    assert exporter.tasks_to_jsonl(tasks, str(out)) == 1
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert isinstance(row["initial_state"], dict)
    assert isinstance(row["gold"], dict)


def test_dataset_card_decode_instruction_matches_the_jsonl_shape():
    card_template = (ROOT / "packaging/hf/dataset_card_template.md").read_text(encoding="utf-8")
    assert "## Row format" in card_template
    assert "already nested" in card_template
    assert 'row = json.loads(next(handle))' in card_template
    assert 'initial_state = row["initial_state"]  # already a dict' in card_template
    assert 'gold = row["gold"]                    # already a dict' in card_template
    assert "second JSON decoder" in card_template


def test_demo_space_yaml_crosslink_is_canonical_and_not_a_load_claim():
    text = (ROOT / "spaces/demo/README.md").read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    assert len(parts) == 3
    metadata = yaml.safe_load(parts[1])
    assert metadata["datasets"] == [CANONICAL_DATASET]
    assert "metadata cross-link" in text
    assert "does not load that dataset" in text
    static_space = (ROOT / "packaging/hf/static_space.py").read_text(encoding="utf-8")
    assert f"https://huggingface.co/datasets/{CANONICAL_DATASET}" in static_space


def test_launch_blog_dataset_status_uses_canonical_id_without_publication_claim():
    blog = (ROOT / "docs/blog/lossbench-launch.md").read_text(encoding="utf-8")
    assert f"canonical existing id `{CANONICAL_DATASET}`" in blog
    assert "live revision is stale and must not be cited" in blog
    assert "namespace/owner publication decision still open" not in blog
    assert "Leaderboard Space: not currently published" in blog


def test_decision_log_records_the_issue8_consistency_resolution():
    decisions = (ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "issue #8 identity/spec consistency resolution" in decisions
    assert "777/101" in decisions
    assert "400/domain" in decisions
    assert "documentation tests in `tests/test_identity_spec.py`" in decisions
    assert "does not close an external issue" in decisions
