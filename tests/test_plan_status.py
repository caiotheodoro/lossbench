"""Plan-status schema, status vocabulary, triggers, and spec-line coverage."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs/PLAN-STATUS.md").read_text()
SPEC_PATH = ROOT / "docs/superpowers/specs/2026-08-14-regretbench-design.md"
SPEC_LINES = SPEC_PATH.read_text().splitlines()
STATUSES = {"delivered", "partial", "open", "tested-not-met"}


def _rows() -> list[dict[str, str]]:
    rows = []
    for line in TEXT.splitlines():
        if not line.startswith("|") or line.startswith(("| Promise", "|---")):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4:
            rows.append(dict(zip(("promise", "status", "evidence", "trigger"), cells, strict=True)))
    return rows


def _spec_bullets() -> dict[int, str]:
    bullets: dict[int, str] = {}
    for index, line in enumerate(SPEC_LINES, 1):
        if not line.startswith("- "):
            continue
        text = line[2:].strip()
        lookahead = index + 1
        while lookahead <= len(SPEC_LINES):
            continuation = SPEC_LINES[lookahead - 1]
            if (
                continuation.startswith("- ")
                or continuation.startswith("#")
                or not continuation.strip()
            ):
                break
            if continuation.startswith("  "):
                text += " " + continuation.strip()
                lookahead += 1
            else:
                break
        bullets[index] = re.sub(r"\s+", " ", text)
    return bullets


def _norm(text: str) -> str:
    text = re.sub(r"`spec:L\d+(?:-L\d+)?`", "", text)
    text = text.replace("`", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def _spec_refs(row: dict[str, str]) -> list[int]:
    return [int(x) for x in re.findall(r"spec:L(\d+)", row["promise"])]


def test_plan_status_rows_use_exact_four_column_schema_and_controlled_statuses():
    rows = _rows()
    assert len(rows) >= 25
    for row in rows:
        assert row["status"] in STATUSES, row
        assert row["promise"] and row["evidence"] and row["trigger"], row
        assert len(row["trigger"]) >= 15, row


def _section_bullet_lines() -> tuple[list[int], list[int]]:
    def heading_line(text: str) -> int:
        return next(i for i, line in enumerate(SPEC_LINES, 1) if line.strip() == text)

    baseline_intro = next(
        i for i, line in enumerate(SPEC_LINES, 1) if line.strip() == "Initial runs should include:"
    )
    baseline = []
    for i in range(baseline_intro + 1, len(SPEC_LINES) + 1):
        line = SPEC_LINES[i - 1]
        if line.startswith("Use exact revisions"):
            break
        if line.startswith("- "):
            baseline.append(i)

    week2 = heading_line("### By week 2")
    week12 = heading_line("### By week 12")
    twelve_months = heading_line("### By twelve months")
    success = []
    sections = (
        (week2, "### By week 12"),
        (week12, "### By twelve months"),
        (twelve_months, "## 21. Positioning"),
    )
    for start, stop in sections:
        for i in range(start + 1, len(SPEC_LINES) + 1):
            line = SPEC_LINES[i - 1]
            if line.strip() == stop:
                break
            if line.startswith("- "):
                success.append(i)
    return success, baseline


def test_every_spec_success_criterion_and_baseline_arm_has_exactly_one_row():
    bullets = _spec_bullets()
    success_lines, baseline_lines = _section_bullet_lines()
    assert len(success_lines) == 15
    assert len(baseline_lines) == 7
    rows = _rows()
    for line_number in success_lines + baseline_lines:
        matching = [row for row in rows if line_number in _spec_refs(row)]
        assert len(matching) == 1, (line_number, bullets[line_number], matching)
        promised = _norm(bullets[line_number])
        actual = _norm(matching[0]["promise"])
        assert promised in actual or actual in promised, (line_number, promised, actual)


def test_spec_line_references_point_at_the_promised_text():
    bullets = _spec_bullets()
    for row in _rows():
        for line_number in _spec_refs(row):
            assert line_number in bullets, (line_number, row)
            promised = _norm(bullets[line_number])
            actual = _norm(row["promise"])
            assert promised in actual or actual in promised, (line_number, promised, actual)


def test_every_row_has_a_tracked_evidence_path_and_every_named_path_exists():
    prefixes = (
        "docs/", "src/", "tests/", "artifacts/", "experiments/", "packaging/", "spaces/",
        ".github/",
        "README.md", "SECURITY.md",
    )
    for row in _rows():
        tokens = re.findall(r"`([^`]+)`", row["evidence"])
        tracked = [token for token in tokens if token.startswith(prefixes)]
        assert tracked, row
        for token in tracked:
            assert list(ROOT.glob(token)), (row["promise"], token)


def test_cli_record_is_not_inflated_and_routing_status_follows_the_h2h_artifact():
    rows = _rows()
    cli = next(row for row in rows if "CLI can record and simulate" in row["promise"])
    assert cli["status"] == "partial"
    from lossbench.cli.main import build_group

    assert "record" not in build_group().commands
    assert "verbs are `metrics`, `costs`, `decide`, `simulate`, and `version`" in cli["evidence"]
    assert "Implement a governed `lossbench record` CLI" in cli["trigger"]

    routing = next(
        row for row in rows if "loss-aware policy beats cost-only routing" in row["promise"]
    )
    artifact_path = ROOT / "experiments/related_work_h2h/results/h2h_seed7_llm.json"
    if not artifact_path.exists():
        assert routing["status"] == "open"
        assert "in the current integrated tree" in routing["evidence"]
        return

    artifact = json.loads(artifact_path.read_text())
    assert artifact["status"] == "complete"
    comparisons = artifact["routing"]["comparisons"]
    assert {row["profile"] for row in comparisons} == {
        "reconciliation",
        "principal_risk",
        "usd_back_office_v1",
    }
    assert all(row["loss_aware_beats_cost_only"] is False for row in comparisons)
    assert all(row["loss_diff_cost_only_minus_loss_aware"] < 0 for row in comparisons)
    assert all(row["loss_diff_p_holm"] < 0.05 for row in comparisons)
    rows_by_profile = {row["profile"]: row for row in artifact["routing"]["rows"]}
    assert all(
        rows_by_profile[profile]["loss_aware"]["loss_per_1000"]
        > rows_by_profile[profile]["cost_only"]["loss_per_1000"]
        for profile in ("reconciliation", "principal_risk", "usd_back_office_v1")
    )

    assert routing["status"] == "tested-not-met", routing
    assert "experiments/related_work_h2h/results/h2h_seed7_llm.json" in routing["evidence"]
    assert "loss_aware_beats_cost_only: false" in routing["evidence"]
    for profile in ("reconciliation", "principal_risk", "usd_back_office_v1"):
        assert profile in routing["evidence"]
    assert "workload-specific offline comparison" in routing["trigger"]
    assert "not live routing or external-validity evidence" in routing["trigger"]

    assert "No related-work head-to-head artifact is present" not in TEXT
    stale_integration_sentence = (
        "does not include the\nengineering-quality or related-work head-to-head branches"
    )
    assert stale_integration_sentence not in TEXT


def test_cost_sensitivity_and_external_rows_remain_honest():
    rows = _rows()
    cost = next(row for row in rows if row["promise"].startswith("cost-sensitivity frontier"))
    assert cost["status"] == "delivered"
    assert "metric-v2 report surface" in cost["trigger"]
    assert "committed historical artifact remains v1 replay evidence" in cost["trigger"]
    for phrase in (
        "at least five model baselines",
        "HF dataset/leaderboard/Space",
        "external model or agent evaluated by another party",
        "benchmark cited or integrated",
        "finance operator or fintech team",
    ):
        row = next(row for row in rows if phrase in row["promise"])
        assert row["status"] == "open", row


def test_finance_v2_human_label_and_tenant_triggers_are_exact():
    assert "signed pre-registration tag" in TEXT
    assert "qualified labelers" in TEXT
    assert "Tenant authorization, privacy/redaction review, security controls" in TEXT
    assert "never fabricated" in TEXT.lower() or "must not be fabricated" in TEXT
