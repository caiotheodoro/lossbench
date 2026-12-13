"""Public result caveats must remain attached to the results they qualify."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "2026-12-05T003713-openai_compat-seed7-steps1"
STAKES = ROOT / "derived-artifacts" / "stakes-usd-seed7" / "stakes.json"
H2H = ROOT / "experiments" / "related_work_h2h" / "results" / "h2h_seed7_llm.json"
PHI = "phi-4-mini-instruct-q4_k_m"
QWEN = "qwen2.5-7b-instruct-q4_k_m"


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_readme_output_contract_caveat_stays_beside_primary_pass_table() -> None:
    readme = _text("README.md")
    table_end = "| modal constant | no | 0.2477 | 23,474.8 | 31,617,079.0 |\n"
    assert table_end in readme
    local = readme.split(table_end, 1)[1].split("## The core claim", 1)[0]
    normalized = _norm(local)

    assert normalized.index("depend on the existing extraction-lenient parser") < normalized.index(
        "The lookup table has no parameters"
    )
    assert (
        "The cheap lookup passes **0.7350**, above phi-4-mini **0.6890** and qwen2.5-7b **0.6467**."
        in normalized
    )
    assert "depend on the existing extraction-lenient parser" in normalized
    assert "not raw strict-JSON compliance" in normalized
    assert "all 3,000 Phi stored completions are Markdown-fenced" in normalized
    assert "bare strict JSON parses 0/3,000 of them" in normalized
    assert "all 3,000 Qwen stored completions are bare JSON" in normalized
    assert "strict and lenient pass/fail readings nevertheless agree exactly" in normalized
    assert "that agreement does not make the raw Phi texts strict JSON" in normalized

    rows = [json.loads(line) for line in (RUN / "completions.jsonl").read_text().splitlines()]
    phi_texts = [row["text"] for row in rows if row["arm"] == PHI]
    qwen_texts = [row["text"] for row in rows if row["arm"] == QWEN]
    assert len(phi_texts) == len(qwen_texts) == 3000
    assert all(text.startswith("```json") and text.rstrip().endswith("```") for text in phi_texts)
    assert sum(_bare_json_ok(text) for text in phi_texts) == 0
    assert sum(_bare_json_ok(text) for text in qwen_texts) == 3000

    annex = _json(RUN / "h1_validity.json")
    audit = _json(RUN / "format_audit.json")
    assert annex["format_robust"] is True
    assert annex["format_only_rescued"] == {PHI: 0, QWEN: 0}
    for arm in (PHI, QWEN):
        assert audit["arms"][arm]["format_only"] == 0
        strict = annex["strict"]["arms"][arm]
        lenient = annex["lenient"]["arms"][arm]
        assert strict["pass_rate"] == lenient["pass_rate"]
        assert strict["errors"] == lenient["errors"]


def _bare_json_ok(text: str) -> bool:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def test_readme_usd_stakes_caveat_stays_beside_headline_gap() -> None:
    readme = _text("README.md")
    section = readme.split("### Who uses this answer", 1)[1].split("### After the measurement", 1)[
        0
    ]
    normalized = _norm(section)
    gap_position = normalized.index("$74,767.83 per 1,000 tasks")
    caveat_position = normalized.index("post hoc exposure-aligned severity construct sensitivity")
    assert 0 < caveat_position - gap_position < 900
    assert "collapses that exact gap to $0 with CI [0, 0]" in normalized
    assert (
        "the relabeling is not a correction, not new inference, and not a new H1 verdict"
        in normalized
    )
    assert "construct-sensitivity evidence bounding the stakes interpretation" in normalized

    stakes = _json(STAKES)["profiles"]["usd_back_office_v1"]
    frozen = stakes["pick_by_accuracy_vs_loss"]
    sensitivity = stakes["exposure_aligned_sensitivity"]["pick_by_accuracy_vs_loss"]
    assert frozen["usd_per_1000_tasks"] == 74767.83
    assert frozen["ci95_per_1000_tasks"] == [28230.95, 122705.55]
    assert sensitivity["usd_per_1000_tasks"] == 0.0
    assert sensitivity["ci95_per_1000_tasks"] == [0.0, 0.0]


def test_readme_control_plane_caveat_stays_beside_control_value_statement() -> None:
    readme = _text("README.md")
    opening = readme.split("## Results", 1)[0]
    control_position = opening.index("- **Control half**")
    caveat_position = opening.index("Control-plane qualification:")
    warning_position = opening.index("> [!WARNING]")
    assert control_position < caveat_position < warning_position
    assert caveat_position - control_position < 1000
    normalized = _norm(opening)
    assert (
        "loss-aware routing is worse than cost-only routing under all three tested profiles"
        in normalized
    )
    assert "`loss_aware_beats_cost_only` is false" in normalized
    assert "workload-specific offline evidence" in normalized
    assert "not live routing evidence" in normalized
    assert "not broad superiority evidence" in normalized
    assert "not evidence that loss-aware routing cannot help under another workload" in normalized

    comparisons = _json(H2H)["routing"]["comparisons"]
    assert len(comparisons) == 3
    assert {row["profile"] for row in comparisons} == {
        "reconciliation",
        "principal_risk",
        "usd_back_office_v1",
    }
    assert all(row["loss_aware_beats_cost_only"] is False for row in comparisons)
    assert all(row["loss_diff_cost_only_minus_loss_aware"] < 0 for row in comparisons)

    results = readme.split("## Results", 1)[1].split("## The core claim", 1)[0]
    normalized_results = _norm(results)
    assert "Control-plane result boundary:" in normalized_results
    assert (
        "loss-aware routing worse than cost-only routing under all three tested profiles"
        in normalized_results
    )
    assert "workload-specific offline evidence" in normalized_results
    assert "not live routing evidence" in normalized_results


def test_claims_rows_carry_the_caveats_in_the_claim_cells() -> None:
    rows = {}
    for line in _text("docs/CLAIMS.md").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"H1|C7|C23|C24", cells[0]):
            rows[cells[0]] = _norm(cells[1])
    assert set(rows) == {"H1", "C7", "C23", "C24"}

    for claim_id in ("H1", "C7"):
        claim = rows[claim_id]
        assert "depend on the existing extraction-lenient parser" in claim
        assert "not raw strict-JSON compliance" in claim
        assert "all 3,000 Phi completions are Markdown-fenced" in claim
        assert "bare strict JSON parses 0/3,000" in claim
        assert "all 3,000 Qwen completions are bare JSON" in claim
        assert "strict and lenient pass/fail readings" in claim
        assert "agree exactly" in claim

    c23 = rows["C23"]
    assert "$74,767.83 per 1,000 tasks" in c23
    assert "exposure-aligned severity construct sensitivity collapses that exact gap to $0" in c23
    assert "CI [0, 0]" in c23
    assert "not a correction, not new inference, and not a new H1 verdict" in c23

    c24 = rows["C24"]
    assert "loss-aware routing is worse than cost-only routing under all three profiles" in c24
    assert "workload-specific offline comparison" in c24
    assert "not external validity" in c24
    assert "not live routing evidence" in c24
    assert "not evidence that loss-aware routing cannot help under another workload" in c24


def test_paper_primary_results_carry_the_same_caveats() -> None:
    paper = _text("docs/paper/lossbench-draft.md")
    h1_section = paper.split("**Observed H1 measurement", 1)[1].split("**Property test", 1)[0]
    normalized_h1 = _norm(h1_section)
    assert "depend on the existing extraction-lenient parser" in normalized_h1
    assert "not raw strict-JSON compliance" in normalized_h1
    assert "all 3,000 Phi completions are Markdown-fenced" in normalized_h1
    assert "bare strict JSON parses 0/3,000" in normalized_h1
    assert "all 3,000 Qwen completions are bare JSON" in normalized_h1
    assert "strict and lenient pass/fail readings agree exactly" in normalized_h1
    assert "$74,767.83 per 1,000 tasks" in normalized_h1
    assert (
        "exposure-aligned sensitivity collapses that exact gap to $0 with CI [0, 0]"
        in normalized_h1
    )
    assert "not a correction, not new inference, and not a new H1 verdict" in normalized_h1

    contribution = paper.split("7. **An open control plane.**", 1)[1].split("\n\n## 3.", 1)[0]
    normalized_contribution = _norm(contribution)
    assert (
        "loss-aware routing is worse than cost-only routing under all three tested profiles"
        in normalized_contribution
    )
    assert "workload-specific" in normalized_contribution
    assert "negative control-plane result" in normalized_contribution

    routing = paper.split("**Offline head-to-head on the recorded seed-7 workload.**", 1)[1].split(
        "\n\n## 4.", 1
    )[0]
    normalized_routing = _norm(routing)
    assert (
        "loss-aware rule is significantly worse than the cost-only rule under all three profiles"
        in normalized_routing
    )
    assert "negative and mixed results on one stored workload" in normalized_routing


def test_public_surfaces_do_not_replace_caveats_with_forbidden_overclaims() -> None:
    combined = _norm(
        "\n".join(
            [
                _text("README.md"),
                _text("docs/CLAIMS.md"),
                _text("docs/paper/lossbench-draft.md"),
            ]
        )
    ).casefold()
    forbidden = [
        "raw strict json parses 3,000/3,000 phi",
        "all phi completions are bare json",
        "qwen completions are markdown-fenced",
        "the pass rates are exact-output compliance",
        "published pass values are raw strict-json compliance",
        "exposure-aligned severity is the correct severity",
        "the corrected h1 verdict",
        "loss-aware routing beats cost-only routing under all three",
        "loss-aware routing is superior to cost-only routing",
        "loss-aware routing cannot help under any workload",
        "models are incapable of strict json",
        "phi cannot produce json",
    ]
    for phrase in forbidden:
        assert phrase not in combined
