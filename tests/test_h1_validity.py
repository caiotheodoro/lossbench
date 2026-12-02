"""The validity annex reads beside the verdict and changes representation only (D011)."""

from __future__ import annotations

import json
from pathlib import Path

from lossbench.generate import generate_suite
from lossbench.scoring import h1_validity
from lossbench.scoring.h1_validity import lenient_pass, quote_bare_words, strict_pass

REPO = Path(__file__).resolve().parent.parent
SMOKE = REPO / "experiments/local_llm/results/smoke-seed101-2026-12-02"


def _task():
    tasks = generate_suite("reconciliation", 7, 20)
    return next(t for t in tasks if t.gold["verdict"] == "EXCEPTION")


def _row(text):
    return {"text": text, "error": None, "text_was_string": True}


def test_bare_words_are_quoted_and_json_words_are_not():
    text = '{"verdict": EXCEPTION, "exception_type": null, "repair_safe": true,\n "x": DUPLICATE}'
    assert json.loads(quote_bare_words(text)) == {
        "verdict": "EXCEPTION", "exception_type": None, "repair_safe": True, "x": "DUPLICATE",
    }
    assert quote_bare_words('{"verdict": "MATCH"}') == '{"verdict": "MATCH"}'


def test_lenient_rescues_form_and_never_content():
    task = _task()
    kind = task.gold["exception_type"]
    good = json.dumps({"verdict": "EXCEPTION", "exception_type": kind})
    bare = f'{{"verdict": EXCEPTION, "exception_type": {kind}, "confidence": 0.9}}'
    wrong = '{"verdict": MATCH, "exception_type": null}'
    assert strict_pass(task, _row(good)) == (True, False)
    assert strict_pass(task, _row(bare)) == (False, True)  # the frozen scorer: no answer
    assert lenient_pass(task, _row(bare)) == (True, False)
    assert lenient_pass(task, _row(wrong)) == (False, False)  # readable, still wrong
    assert lenient_pass(task, _row("I cannot tell.")) == (False, True)
    assert lenient_pass(task, {"text": None, "error": "timeout"}) == (False, True)


def test_annex_on_the_committed_smoke(monkeypatch):
    """Version 1 smoke: strict figures equal the run's own; 20 rescues; lookup beside."""
    monkeypatch.setenv("LOSSBENCH_PROMPT_VERSION", "1")
    out = h1_validity.annex(SMOKE)
    board = json.loads((SMOKE / "leaderboard.json").read_text())
    for row in board["models"]:
        assert abs(out["strict"]["arms"][row["model_id"]]["pass_rate"] - row["pass_at_1"]) < 1e-12
    run_h1 = json.loads((SMOKE / "intervals.json").read_text())["h1"]["pairs"][0]
    assert out["strict"]["h1"]["verdict"] == run_h1["verdict"] == "no_verdict"
    assert abs(out["strict"]["h1"]["error_rate_diff"] - run_h1["error_rate_diff"]) < 1e-12
    assert out["format_only_rescued"] == {
        "qwen2.5-1.5b-instruct-q4_k_m": 0, "qwen2.5-3b-instruct-q4_k_m": 20,
    }
    assert out["format_robust"] is False
    assert out["comparator"]["cheap_lookup"]["pass_rate"] == 75 / 120
    assert out["comparator"]["rule_oracle"]["pass_rate"] == 1.0
    assert "never in place of it" in out["label"]
