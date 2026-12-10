"""docs/CLAIMS.md must not point at evidence that is not there."""

from __future__ import annotations

import json
import re
from pathlib import Path

from lossbench.eval.h1_protocol import declared_models, protocol_violations

ROOT = Path(__file__).resolve().parent.parent
CLAIMS = ROOT / "docs" / "CLAIMS.md"
DECISIONS = ROOT / "docs" / "DECISIONS.md"
STATUSES = {"measured", "control only", "unmeasured"}


def _rows() -> list[dict[str, str]]:
    rows = []
    for line in CLAIMS.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[HC]\d+", cells[0]):
            rows.append(dict(zip(("id", "claim", "status", "evidence"), cells, strict=True)))
    return rows


def test_claims_table_parses_and_uses_known_statuses():
    rows = _rows()
    assert {r["id"] for r in rows} >= {"H0", "H1", "C1", "C2", "C3", "C4", "C5"}
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        assert row["status"] in STATUSES, row


def test_claim_rows_are_one_contiguous_markdown_table():
    positions = []
    for index, line in enumerate(CLAIMS.read_text(encoding="utf-8").splitlines()):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[HC]\d+", cells[0]):
            positions.append(index)
    assert positions == list(range(positions[0], positions[-1] + 1))


def test_every_evidenced_claim_points_at_files_that_exist():
    for row in _rows():
        paths = re.findall(r"`([^`]+)`", row["evidence"])
        if row["status"] == "unmeasured":
            assert not paths, f"{row['id']} is unmeasured but cites {paths}"
            continue
        assert paths, f"{row['id']} is {row['status']} but cites no evidence path"
        for pattern in paths:
            assert list(ROOT.glob(pattern)), f"{row['id']}: nothing matches {pattern}"


def _model_artifacts() -> list[Path]:
    """Committed run directories that came from a complete real-inference run."""
    out = []
    for p in ROOT.glob("artifacts/*/leaderboard.json"):
        doc = json.loads(p.read_text())
        if doc.get("runner") == "openai_compat" and not doc.get("partial"):
            out.append(p.parent)
    return out


def _h1_model_verdicts() -> list[Path]:
    """Committed artifacts that are the D005 run and reached an H1 verdict.

    ``protocol_violations`` is the whole test: runner, completeness,
    single-shot, seed 7 / 3,000 tasks / 1 trial, two arms declared in
    docs/DECISIONS.md before the run, arm class, a tested model-evidence H1
    block with a verdict and per-arm runner error rates, endpoint
    provenance, and stored completions matching their recorded hash. Since
    D007 also: the arms declared at the revision the run recorded, one
    completions row per arm and task, runner error rates at or below the
    threshold, and the sensitivity analysis and tail guard on record.
    """
    declared = declared_models(DECISIONS.read_text(encoding="utf-8"))
    return [d for d in _model_artifacts() if not protocol_violations(d, declared, repo=ROOT)]


def test_model_claims_are_not_marked_measured_on_a_stub_artifact():
    """Model-level rows may only be `measured` once a committed artifact
    comes from real inference."""
    if _model_artifacts():
        return
    by_id = {r["id"]: r for r in _rows()}
    for claim_id in ("H1", "C6", "C7"):
        assert by_id[claim_id]["status"] == "unmeasured", by_id[claim_id]


def test_h1_is_measured_only_by_a_model_verdict():
    """H1 needs more than a real-inference artifact: the artifact must be the
    run D005 pre-registered (``lossbench.eval.h1_protocol``) and its H1 block
    must hold a verdict (supported or not observed). A run of another size,
    a retry-assisted run, undeclared arms, a replay, a run where every pair
    is gated out, a partial (budget-aborted) run, a stub run and the
    trained-local control all leave it unmeasured.
    tests/test_paid_run_provenance.py exercises the gate on run directories
    produced through the real runner path against a scripted client."""
    h1 = next(r for r in _rows() if r["id"] == "H1")
    if not _h1_model_verdicts():
        assert h1["status"] == "unmeasured", h1


def test_positive_control_results_cannot_be_cited_for_h1():
    """Everything under experiments/h1_control/results is a control: it says
    so in a banner, its H1 block is never "model" evidence, and neither the
    H1 row nor any model row may cite it."""
    results = sorted((ROOT / "experiments" / "h1_control" / "results").glob("*.json"))
    for path in results:
        doc = json.loads(path.read_text())
        if path.name.endswith(".effort.json"):
            continue
        assert "NOT MODEL EVIDENCE" in doc["banner"], path.name
        if "h1" in doc:
            assert doc["h1"]["evidence"] == "positive_control", path.name
    for row in _rows():
        if "experiments/h1_control" in row["evidence"]:
            assert row["status"] == "control only", row
            assert row["id"] not in ("H1", "C6", "C7"), row


def test_docs_do_not_assert_the_unmeasured_hypothesis():
    paper = (ROOT / "docs" / "paper" / "lossbench-draft.md").read_text(encoding="utf-8")
    assert "We show" not in paper
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "results-v0.1.0" not in readme


def test_the_readme_interface_block_is_true():
    """Every CLI verb the README names exists and the library import works."""
    import re

    from click.testing import CliRunner

    import lossbench
    from lossbench.cli.main import build_group

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    verbs_line = re.search(r"^\s*CLI\s+lossbench (\S+)\s*$", readme, re.M)
    assert verbs_line, "README no longer has the CLI line this test reads"
    for verb in verbs_line.group(1).split("/"):
        result = CliRunner().invoke(build_group(), [verb, "--help"])
        assert result.exit_code == 0, (verb, result.output)
    import_line = re.search(r"^\s*Library\s+from lossbench import (.+?)\s*$", readme, re.M)
    assert import_line
    for name in import_line.group(1).split(","):
        assert hasattr(lossbench, name.strip()), name
    assert "Tenant HTTP surfaces now fail closed unless" in readme
    assert "constructor-injected bearer authentication" in readme
    assert "only a local reference" in readme
    assert "boundary correction" in readme
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "fixed as a local code boundary" in security
    assert "not production-security, deployment, or external validation evidence" in security


def test_the_published_blog_does_not_state_a_measured_divergence():
    blog = (ROOT / "docs" / "blog" / "why-lossbench-significant.md").read_text(encoding="utf-8")
    assert "our measured divergence is" not in blog
    assert "flips the best model in a majority of studied cases;" not in blog


def test_readme_opening_presents_h1_as_a_hypothesis_with_not_observed_status():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    opening = readme.split("## Results", 1)[0]
    normalized_opening = re.sub(r"\s+", " ", opening)
    assert "The hypothesis under test" in opening
    assert "did **not** observe the hypothesized accuracy/loss divergence" in normalized_opening
    assert "Accuracy and token cost are the wrong objectives for production agents." not in opening
    assert "not_observed" in readme.split("## The core claim", 1)[1][:2500]


def test_tag_statements_are_precise_when_v010_exists():
    import subprocess

    tags = subprocess.run(
        ["git", "tag", "--list", "v0.1.0"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if "v0.1.0" not in tags:
        return
    commit = "6dd23ed762f6ff99c0da30b7ea1ff0d446b5de6f"
    object_type = subprocess.run(
        ["git", "cat-file", "-t", "v0.1.0"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()
    pointed_at = subprocess.run(
        ["git", "rev-parse", "v0.1.0"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()
    assert object_type == "commit"  # lightweight tag, not an annotated tag object
    assert pointed_at == commit
    for relative in ("README.md", "docs/IMPLEMENTATION.md", "packaging/hf/README.md"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "No results tag exists" not in text
        assert "There is no release tag yet" not in text
        assert commit in text, relative
        assert "lightweight source tag" in text, relative
        assert "not a results" in text or "**not** a results" in text, relative


def test_imported_blog_numbers_are_not_verified_here():
    blog = (ROOT / "docs" / "blog" / "why-lossbench-significant.md").read_text(encoding="utf-8")
    assert "We measured exactly this divergence" not in blog
    assert "NOT_VERIFIED-here" in blog
    assert "not produced, audited, or reproduced by this repository" in blog
    assert "must not be cited as a LossBench measurement" in blog
    assert "our first local judge measured" not in blog
    calibration_paragraph = next(p for p in blog.split("\n\n") if "local-judge kappa" in p)
    not_verified_sentence = (
        "Every figure in this sentence is imported provenance/context and is **NOT_VERIFIED-here**"
    )
    assert not_verified_sentence in calibration_paragraph


def test_naming_decision_is_carried_into_spec_and_public_docs():
    spec_path = ROOT / "docs" / "superpowers" / "specs" / "2026-08-14-regretbench-design.md"
    spec = spec_path.read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    normalized_spec = re.sub(r"\s+", " ", spec)
    assert "`regretbench` was the historical working title" in normalized_spec
    assert "public project name are `lossbench`" in normalized_spec
    assert "historical working title `regretbench`" in readme



def test_c24_c25_split_w1_measured_w2_control_only():
    """Issue #52: the head-to-head claim must split status by workload —
    W1 (real-model completions) is measured; W2 (classifier arms) is control
    only. Neither row may borrow the other's evidence status."""
    rows = {r["id"]: r for r in _rows()}
    assert rows["C24"]["status"] == "measured"
    assert "h2h_seed7_llm.json" in rows["C24"]["evidence"]
    assert "h2h_seed7_control.json" not in rows["C24"]["evidence"]
    assert rows["C25"]["status"] == "control only"
    assert "h2h_seed7_control.json" in rows["C25"]["evidence"]
    assert "h2h_seed7_llm.json" not in rows["C25"]["evidence"]
