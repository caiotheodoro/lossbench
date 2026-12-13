"""The README insertion aligning the D081 parser-sensitivity artifact stays exact and bounded.

These tests pin localized adjacency, exact copied labels/counts/rates, artifact
links, H1 non-verdict wording, and the absence of specific forbidden overclaim
phrases inside the insertion only. They are documentation-alignment machinery:
they are not scientific validation, not a measurement, and not evidence about
any model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENS_DIR = "derived-artifacts/output-contract-sensitivity-seed7"
SENS_JSON = ROOT / SENS_DIR / "output_contract_sensitivity.json"
SENS_MD = ROOT / SENS_DIR / "output_contract_sensitivity.md"
PHI = "phi-4-mini-instruct-q4_k_m"
QWEN = "qwen2.5-7b-instruct-q4_k_m"
READING = "raw_exact_whole_text_json_v1_posthoc"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _insertion() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start_anchor = "that agreement does not make the raw Phi texts strict JSON."
    end_anchor = "The lookup table has no parameters"
    assert start_anchor in readme
    assert end_anchor in readme
    after_caveat = readme.split(start_anchor, 1)[1]
    return after_caveat.split(end_anchor, 1)[0]


def test_insertion_is_adjacent_between_parser_caveat_and_lookup_h1_narrative() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    caveat = readme.index("depend on the existing extraction-lenient parser")
    link = readme.index("output_contract_sensitivity.md")
    lookup = readme.index("The lookup table has no parameters")
    core = readme.index("## The core claim")
    assert caveat < link < lookup < core
    insertion = _insertion()
    # Exactly one bounded insertion: no second results table inside it.
    assert "| Arm | Calls a model |" not in insertion
    assert "|---" not in insertion


def test_insertion_links_both_canonical_artifacts_with_custody_label() -> None:
    insertion = _norm(_insertion())
    assert f"`{SENS_DIR}/output_contract_sensitivity.md`" in insertion
    assert f"`{SENS_DIR}/output_contract_sensitivity.json`" in insertion
    assert (
        "zero-inference documentation over the stored logical decoded completion texts"
        in insertion
    )
    assert "not endpoint bytes" in insertion
    assert "not a measurement" in insertion
    assert SENS_JSON.exists() and SENS_MD.exists()


def test_insertion_copies_legacy_regime_labels_without_regrading_h1() -> None:
    insertion = _norm(_insertion())
    assert "immutable `legacy_understamped_replay` evidence" in insertion
    assert "`pass1_eligible` false" in insertion
    assert "`headline_eligible` false" in insertion
    assert "does not erase, replace, or regrade the committed historical H1 verdict" in insertion
    assert "**`not_observed`**" in insertion
    artifact = json.loads(SENS_JSON.read_text(encoding="utf-8"))
    regime = artifact["legacy_regime"]
    assert regime["measurement_status"] == "legacy_understamped_replay"
    assert regime["pass1_eligible"] is False
    assert regime["headline_eligible"] is False
    assert artifact["h1_gate"]["committed_historical_h1"]["verdict"] == "not_observed"


def test_insertion_copies_raw_exact_consequences_exactly_from_the_artifact() -> None:
    insertion = _norm(_insertion())
    artifact = json.loads(SENS_JSON.read_text(encoding="utf-8"))
    arms = artifact["readings"][READING]["arms"]
    phi, qwen = arms[PHI], arms[QWEN]
    assert phi["parse_count"] == phi["admission_count"] == 0
    assert phi["rows"] == 3000
    assert phi["unschema_verifier_correct"] == 0
    assert phi["unschema_verifier_correct_rate"] == 0.0
    assert qwen["parse_count"] == qwen["admission_count"] == qwen["rows"] == 3000
    assert qwen["unschema_verifier_correct"] == 1940
    assert qwen["unschema_verifier_correct_rate"] == 0.6466666666666666
    assert "Phi parses and admits 0 of its 3,000 stored logical texts" in insertion
    assert "`unschema_verifier_correct` count 0 and rate 0.0" in insertion
    assert "Qwen parses and admits 3,000 of its 3,000 stored logical texts" in insertion
    assert "`unschema_verifier_correct` count 1,940 and rate 0.6466666666666666" in insertion
    assert "unschema_verifier_correct" in insertion
    # The copied consequences keep their custody qualifier beside the numbers.
    assert "verifier-correctness consequences over stored logical text" in insertion


def test_insertion_h1_wording_is_strictly_non_verdict() -> None:
    insertion = _norm(_insertion())
    artifact = json.loads(SENS_JSON.read_text(encoding="utf-8"))
    diagnostic = artifact["h1_gate"]["posthoc_gate_diagnostics"][READING]
    assert diagnostic["arm_verifier_correct_counts"][PHI] == 0
    assert diagnostic["modal_floor_pass_count"] == 743
    assert diagnostic["label"] == "diagnostic_ineligible_at_modal_floor_no_h1_test"
    assert (
        "the Phi count of 0 does not strictly exceed the committed modal-floor pass count of 743"
        in insertion
    )
    assert "`diagnostic_ineligible_at_modal_floor_no_h1_test`" in insertion
    assert (
        "no H1 test, verdict, rescue, bootstrap, interval, p-value, statistical reanalysis,"
        " or regrade occurred" in insertion
    )
    assert (
        "the only actual H1 result remains the copied historical **`not_observed`** verdict"
        in insertion
    )
    # No new H1 outcome vocabulary may be asserted inside the insertion.
    for forbidden in ("supported", "no_verdict", "p_flip", "Holm"):
        assert forbidden not in insertion


def test_insertion_critical_context_stays_artifact_bound_and_non_exonerating() -> None:
    insertion = _norm(_insertion())
    composition_path = (
        ROOT / "derived-artifacts/dataset-composition-finance-v1/dataset_composition.json"
    )
    composition = json.loads(composition_path.read_text(encoding="utf-8"))
    eval_split = next(split for split in composition["splits"] if split["split"] == "eval")
    assert eval_split["totals"]["CRITICAL"] == 309
    replay_path = ROOT / "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    for arm in (PHI, QWEN):
        assert replay["models"][arm]["error_counts_by_severity"]["CRITICAL"] == 0
    assert "the eval split prices 309 CRITICAL tasks in theory" in insertion
    assert "zero CRITICAL errors" in insertion
    assert "unexercised rather than validated" in insertion
    assert "The cheap lookup already passes above both model arms" in insertion
    # The insertion must not aggregate exposure classes the artifacts do not bind.
    assert "FRAUD_HOLD" not in insertion
    assert "HERSTATT_EXPOSURE" not in insertion


def test_insertion_carries_compact_nonclaims_and_no_forbidden_overclaims() -> None:
    insertion = _norm(_insertion()).casefold()
    assert "not new inference" in insertion or "none of this is new inference" in insertion
    assert "endpoint-byte custody" in insertion
    assert "current-regime `pass@1` or headline evidence" in insertion
    assert "proof that either model generally can or cannot emit valid json" in insertion
    assert "output-admission integration" in insertion
    forbidden = [
        "raw strict json parses 3,000/3,000 phi",
        "all phi completions are bare json",
        "the pass rates are exact-output compliance",
        "published pass values are raw strict-json compliance",
        "the corrected h1 verdict",
        "models are incapable of strict json",
        "phi cannot produce json",
        "new h1 verdict",
        "h1 regrade",
        "rescued",
        "bootstrap interval",
        "endpoint response bytes show",
        "current-regime evidence",
        "robustness evidence",
        "production readiness",
    ]
    for phrase in forbidden:
        assert phrase not in insertion


def test_insertion_does_not_restamp_or_regrade_legacy_evidence() -> None:
    insertion = _norm(_insertion()).casefold()
    for phrase in (
        "restamp",
        "regraded",
        "current regime pass",
        "pass@1 evidence",
        "headline evidence for",
        "this is model-capability evidence",
    ):
        assert phrase not in insertion
    # Positive custody sentence: the labeling is immutable legacy evidence.
    assert "immutable `legacy_understamped_replay` evidence" in insertion
