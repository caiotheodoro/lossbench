"""Tests for the offline related-work head-to-head."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.related_work_h2h.run as h2h_run
from experiments.related_work_h2h.crc import get_lhat
from experiments.related_work_h2h.run import (
    RISK_PROBABILITY_GUARD,
    RISK_PROBABILITY_SCALE,
    NumericalPortabilityError,
    _fit_predict,
    apply_lossbench_rule_to_records,
    canonical_fraction_probability,
    canonical_probabilities,
    canonical_probability,
    canonical_top_index,
    matched_threshold,
    policy_losses,
    routing_fold_score_arrays,
    select_fold_arms,
    top_k_decisions,
)
from lossbench.costs.registry import load_cost_profile
from lossbench.schema import Severity

REPO = Path(__file__).resolve().parents[1]
RESULT = REPO / "experiments/related_work_h2h/results/h2h_seed7_llm.json"


def test_canonical_probability_grid_is_exact_and_fail_closed():
    assert canonical_probability(0.1234564) == 0.123456
    assert canonical_probability(0.1234566) == 0.123457
    assert canonical_probability(0.0) == 0.0
    assert canonical_probability(1.0) == 1.0
    # Exactly halfway between grid points is not a platform coin flip.
    try:
        canonical_probability(0.25, scale=10)
    except NumericalPortabilityError:
        pass
    else:
        raise AssertionError("exact half-way probability must fail closed")
    try:
        canonical_probability(float("nan"))
    except NumericalPortabilityError:
        pass
    else:
        raise AssertionError("non-finite probability must fail closed")
    # Callers whose exact rational outputs can land exactly on a half-grid
    # point must opt into the fixed half-even rule rather than platform noise.
    assert canonical_probability(0.25, scale=10, allow_exact_half=True) == 0.2
    assert canonical_top_index(np.array([0.5, 0.5, 0.0])) == 0
    assert canonical_top_index(np.array([0.5, 0.5 + 5e-13, 0.0])) == 0
    assert canonical_top_index(np.array([0.5, 0.5 + 2e-12, 0.0])) == 1


def test_fit_predict_is_exact_rational_and_canonical_before_returning_probabilities():
    def row(i: int) -> dict[str, object]:
        return {
            "domain": f"d{i % 2}",
            "predicted_verdict": "MATCH" if i % 3 else "MISMATCH",
            "predicted_exception": f"e{i % 4}",
            "predicted_severity": "LOW" if i % 2 else "HIGH",
            "stated_confidence": (i % 10) / 10,
            "prompt_tokens": float(10 + i),
            "completion_tokens": float(i % 5),
        }

    train_x = [row(i) for i in range(24)]
    train_y = [i % 2 == 0 for i in range(24)]
    test_x = [row(101), row(102)]
    inner, test = _fit_predict(train_x, train_y, test_x, 123)
    inner_again, test_again = _fit_predict(train_x, train_y, test_x, 123)
    assert len(inner) == len(train_y)
    assert len(test) == len(test_x)
    assert np.array_equal(inner, inner_again)
    assert np.array_equal(test, test_again)
    for value in np.concatenate([inner, test]):
        scaled = float(value) * RISK_PROBABILITY_SCALE
        assert abs(scaled - round(scaled)) < 1e-6
    assert canonical_fraction_probability(Fraction(1, 4), scale=10) == 0.2
    assert canonical_fraction_probability(Fraction(3, 4), scale=10) == 0.8
    direct = canonical_probabilities(np.array([[0.1234564, 0.1234566]]))
    assert direct.shape == (1, 2)
    assert direct.tolist() == [[0.123456, 0.123457]]


def test_w2_frozen_inputs_are_complete_control_inputs_not_model_evidence():
    path = REPO / "experiments/related_work_h2h/results/w2_d003_frozen_inputs.json"
    data = json.loads(path.read_text())
    assert data["schema"] == "lossbench.related-work-h2h-w2-inputs.v1"
    assert data["status"] == "frozen_control_inputs"
    assert "control-only inputs, not model evidence" in data["label"]
    assert data["generation"]["command"] == (
        "uv run python -m experiments.related_work_h2h.freeze_w2_inputs"
    )
    assert len(data["tasks"]) == 3000
    assert len(data["rows"]) == 6000
    assert {row["arm"] for row in data["rows"]} == {"tfidf_lr", "flat_tree"}
    keys = {(row["arm"], row["task_index"]) for row in data["rows"]}
    assert len(keys) == 6000
    assert {
        arm: {row["task_index"] for row in data["rows"] if row["arm"] == arm}
        for arm in ("tfidf_lr", "flat_tree")
    } == {arm: set(range(3000)) for arm in ("tfidf_lr", "flat_tree")}
    for row in data["rows"][:25] + data["rows"][-25:]:
        answer = row["answer"]
        assert 0.0 <= answer["confidence"] <= 1.0
        scaled = answer["confidence"] * RISK_PROBABILITY_SCALE
        assert abs(scaled - round(scaled)) < 1e-6
        assert isinstance(row["error"], bool)
        assert row["pred_severity"] in {item.value for item in Severity}


def test_w2_frozen_input_mutations_fail_closed(tmp_path, monkeypatch):
    source = REPO / "experiments/related_work_h2h/results/w2_d003_frozen_inputs.json"
    base = json.loads(source.read_text())
    mutations = {
        "extra_top_level": lambda d: d.__setitem__("unexpected", True),
        "extra_row_key": lambda d: d["rows"][0].__setitem__("unexpected", True),
        "error_bit": lambda d: d["rows"][0].__setitem__("error", not d["rows"][0]["error"]),
        "prompt_hash": lambda d: d["tasks"][0].__setitem__("prompt_sha256", "0" * 64),
    }
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(h2h_run, "OUT", out_dir)
    for name, mutate in mutations.items():
        payload = json.loads(json.dumps(base))
        mutate(payload)
        (out_dir / "w2_d003_frozen_inputs.json").write_text(json.dumps(payload))
        try:
            h2h_run.load_w2()
        except ValueError:
            pass
        else:
            raise AssertionError(f"W2 frozen input mutation accepted: {name}")


def test_get_lhat_toy_table():
    # Columns are ordered from small loss (more escalation) to large loss.
    table = np.array(
        [
            [0.0, 0.2, 0.5],
            [0.2, 0.2, 0.5],
            [0.0, 0.4, 0.7],
            [0.2, 0.4, 0.7],
        ]
    )
    lambdas = np.array([0.0, 0.5, 1.0])
    # n/(n+1)*rhat + B/(n+1) = [.28, .44, .68]; alpha .5 first fails at
    # column 2, so get_lhat conservatively returns the previous lambda .5.
    assert get_lhat(table, lambdas, alpha=0.5, B=1.0) == 0.5


def test_crc_lambda_direction_more_escalation_never_raises_error_loss():
    p = np.array([0.1, 0.5, 0.9])
    err = np.array([False, True, True])
    cost = np.array([1.0, 10.0, 50.0])
    lambdas = np.array([0.0, 0.5, 1.0])
    escalated = p[:, None] >= lambdas[None, :]
    table = np.where(escalated, 0.0, err[:, None] * cost[:, None])
    means = table.mean(axis=0)
    assert all(earlier <= later + 1e-12 for earlier, later in zip(means, means[1:], strict=False))


def test_matched_load_is_matched():
    p = np.array([0.05, 0.2, 0.4, 0.7, 0.9])
    target = 0.4
    t = matched_threshold(p, target)
    load = float((p >= t).mean())
    assert abs(load - target) <= 1 / len(p)


def test_policies_see_no_gold():
    """Permuted gold bands pass through policy records and do not move decisions.

    The unit under test is the same record-input boundary used by the result
    generator: ``apply_lossbench_rule_to_records`` extracts the severity the
    policy is registered to see, then calls the shared guarded escalation
    predicate. Gold bands are permuted inside those records. The primary
    ``predicted`` mode must be bit-invariant, while explicit ``gold`` mode and
    realised pricing must move; those moving controls prove the records and
    permutation are not vacuous. The matched-load reject comparator is also
    exercised through the production top-k decision object.
    """
    profile = load_cost_profile("reconciliation")
    rng = np.random.default_rng(20261209)
    n = 200
    p_error = rng.uniform(0.0, 1.0, size=n)
    pred_sev = [Severity.HIGH if i % 3 else Severity.LOW for i in range(n)]
    true_sev = [Severity((["LOW", "MEDIUM", "HIGH", "CRITICAL"])[i % 4]) for i in range(n)]
    errors = (p_error > 0.5).astype(bool)
    threshold = 0.9

    def records_with_gold(bands):
        return [
            {"pred_severity": pred_sev[i], "task": SimpleNamespace(severity=bands[i])}
            for i in range(n)
        ]

    records = records_with_gold(true_sev)
    before = apply_lossbench_rule_to_records(
        records, p_error, threshold, profile, severity_seen="predicted"
    )
    loss_before = policy_losses(before, errors, true_sev, profile)

    permutation = rng.permutation(n)
    # A permutation is only a permutation test if it moves some rows.
    assert not np.array_equal(permutation, np.arange(n))
    true_sev_permuted = [true_sev[i] for i in permutation]
    permuted_records = records_with_gold(true_sev_permuted)

    after = apply_lossbench_rule_to_records(
        permuted_records, p_error, threshold, profile, severity_seen="predicted"
    )
    loss_after = policy_losses(after, errors, true_sev_permuted, profile)

    # The same records, with permuted gold, go through the real policy-input
    # boundary. Primary decisions are invariant; pricing is not.
    assert np.array_equal(before, after)
    assert not np.allclose(loss_before, loss_after)

    # Non-vacuity controls on the same boundary: gold mode does observe the
    # permuted bands, and the primary mode is not a constant policy because
    # permuting its legitimate P(error) input moves decisions.
    gold_before = apply_lossbench_rule_to_records(
        records, p_error, threshold, profile, severity_seen="gold"
    )
    gold_after = apply_lossbench_rule_to_records(
        permuted_records, p_error, threshold, profile, severity_seen="gold"
    )
    assert not np.array_equal(gold_before, gold_after)
    moved = apply_lossbench_rule_to_records(
        records, p_error[permutation], threshold, profile, severity_seen="predicted"
    )
    assert not np.array_equal(before, moved)

    # The reject comparator used in the run is exact top-k over decision-time
    # P(error). Gold is absent from that decision object; permuted gold still
    # changes its realised pricing, showing the adversarial input was live.
    k = int(np.floor(0.4 * n))
    reject = top_k_decisions(p_error, k)
    reject_loss_before = policy_losses(reject, errors, true_sev, profile)
    reject_loss_after = policy_losses(reject, errors, true_sev_permuted, profile)
    assert int(reject.sum()) == k
    assert not np.allclose(reject_loss_before, reject_loss_after)

    # Keep the public threshold helper pinned as well: it is the documented
    # quantile form of the same cost-blind reject rule.
    t = matched_threshold(p_error, 0.4)
    assert abs(float((p_error >= t).mean()) - 0.4) <= 1 / n


def test_strong_arm_selection_is_per_fold_not_union():
    """A union measurement would pick A here; the registered procedure does not."""
    passes = {
        "a": [True, True, False, True],
        "b": [False, False, True, True],
    }
    w1 = {
        "arms": {
            arm: [{"error": not passed} for passed in values]
            for arm, values in passes.items()
        }
    }
    folds = [
        {"train": np.array([0, 1]), "test": np.array([2, 3])},
        {"train": np.array([2, 3]), "test": np.array([0, 1])},
    ]
    selected = select_fold_arms(w1, ["a", "b"], folds)
    assert [row["strong"] for row in selected] == ["a", "b"]
    assert [row["weak"] for row in selected] == ["b", "a"]
    assert selected[0]["train_pass_rates"] == {"a": 1.0, "b": 0.0}
    assert selected[1]["train_pass_rates"] == {"a": 0.5, "b": 1.0}
    # The rejected union-of-all-outer-training-folds procedure sees every row
    # and would select a single global strong arm here.
    union_rates = {arm: float(np.mean(values)) for arm, values in passes.items()}
    assert union_rates == {"a": 0.75, "b": 0.5}
    assert max(union_rates, key=union_rates.get) == "a"


def test_routing_training_scores_use_inner_fold_probabilities():
    """Router calibration cannot read the concatenated outer OOF vector.

    Rows in ``p_error`` are produced when they are held out in another outer
    fold; using them as the current fold's training signal can leak the
    current held-out labels. This regression test poisons that concatenated
    vector and requires the production fold-score helper to be invariant.
    """
    train = np.array([2, 0])
    test = np.array([1])

    def risk(p_train, p_test, poison):
        return {
            "p_error": np.asarray(poison),
            "folds": [
                {
                    "train": train,
                    "test": test,
                    "p_train": np.asarray(p_train),
                    "p_test": np.asarray(p_test),
                }
            ],
        }

    clean = {
        "strong": risk([0.2, 0.3], [0.4], [99.0, 99.0, 99.0]),
        "weak": risk([0.5, 0.8], [0.7], [99.0, 99.0, 99.0]),
    }
    poisoned = {
        "strong": risk([0.2, 0.3], [0.4], [0.0, 1.0, 0.0]),
        "weak": risk([0.5, 0.8], [0.7], [1.0, 0.0, 1.0]),
    }
    expected_train = np.array([0.3, 0.5])
    expected_test = np.array([0.3])
    for risks in (clean, poisoned):
        got_train, got_test, score_train, score_test = routing_fold_score_arrays(
            risks, "strong", "weak", 0
        )
        assert np.array_equal(got_train, train)
        assert np.array_equal(got_test, test)
        assert np.allclose(score_train, expected_train)
        assert np.allclose(score_test, expected_test)


def test_results_regenerate():
    result = subprocess.run(
        [sys.executable, "-m", "experiments.related_work_h2h.run", "--check"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lineage_separates_required_prior_work_rows():
    text = (REPO / "docs/LINEAGE.md").read_text()
    assert "| Idea | Predates LossBench (source opened) | LossBench adds |" in text
    required = {
        "Learning to defer": ("Mozannar & Sontag 2020", "not reproduced"),
        "Reliability over trials": ("tau-bench pass^k", "loss added beside it"),
        "Cost-weighted ranking disagreement": ("WMCC", "multi-step agent decisions"),
    }
    for idea, fragments in required.items():
        row = next((line for line in text.splitlines() if line.startswith(f"| {idea} |")), None)
        assert row, f"missing lineage table row for {idea}"
        for fragment in fragments:
            assert fragment in row


def test_paper_cites_committed_h2h():
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    assert "experiments/related_work_h2h/results/h2h_seed7_llm.json" in paper
    data = json.loads(RESULT.read_text())
    assert data["status"] == "complete"
    assert data["escalation"]["family"]["size"] == 18
    assert len(data["escalation"]["verdicts"]) == 18
    assert data["routing"]["budget_b"] is not None
    assert data["numerical_portability"]["scale"] == RISK_PROBABILITY_SCALE
    assert data["numerical_portability"]["guard"] == RISK_PROBABILITY_GUARD
    assert "to be added" not in paper


def test_w2_control_is_incomplete_escalation_only_and_not_routed():
    """W2 must not silently expand the registered W1-only routing protocol."""
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    path = REPO / "experiments/related_work_h2h/results/h2h_seed7_control.json"
    assert "experiments/related_work_h2h/results/h2h_seed7_control.json" in paper
    data = json.loads(path.read_text())
    assert data["status"] == "incomplete_control_only"
    assert "CONTROL-ONLY" in data["label"]
    assert "NON-PROTOCOL" in data["label"]
    assert "INCOMPLETE" in data["label"]
    assert "No routing surface is run or claimed" in data["label"]
    assert "routing arms to W1 only" in data["label"]
    assert "routing" not in data

    def key_paths(value, path="$"):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}"
                yield child_path, key
                yield from key_paths(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from key_paths(child, f"{path}[{index}]")

    forbidden = [
        path
        for path, key in key_paths(data)
        if "routing" in key.lower() or "loss_aware" in key.lower() or key == "cost_only"
    ]
    assert forbidden == []
    assert set(data["escalation"]["arms"]) == {"tfidf_lr", "flat_tree"}
    assert data["numerical_portability"]["scale"] == RISK_PROBABILITY_SCALE
    assert "classifier_input_boundary" in data["numerical_portability"]
    assert len(data["escalation"]["verdicts"]) == 18
    # The control family keeps the same escalation comparator structure as W1.
    comparators = {v["comparator"] for v in data["escalation"]["verdicts"]}
    assert comparators == {"reject", "crc", "random"}
    # No LLM arm may appear in the control artifact.
    assert "qwen" not in json.dumps(data) and "phi-4" not in json.dumps(data)


def test_w2_control_paper_sentence_matches_committed_artifact():
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    data = json.loads(
        (REPO / "experiments/related_work_h2h/results/h2h_seed7_control.json").read_text()
    )
    verdicts = data["escalation"]["verdicts"]
    reject = [v for v in verdicts if v["comparator"] == "reject"]
    assert len(reject) == 6
    assert all(not v["lossbench_beats_comparator"] for v in reject)
    assert sorted(v["loss_diff_comparator_minus_lossbench"] for v in reject) == [
        0.0,
        0.0,
        0.0,
        0.0,
        10.0,
        10.0,
    ]
    randoms = [v for v in verdicts if v["comparator"] == "random"]
    assert all(v["lossbench_beats_comparator"] for v in randoms)
    crc = [v for v in verdicts if v["comparator"] == "crc"]
    assert sum(v["lossbench_beats_comparator"] for v in crc) == 6
    assert "never significantly separates from the cost-blind reject rule" in paper
    assert "No W2 routing surface is run or claimed" in paper
    assert "incomplete, non-protocol partial control artifact" in paper
    assert "routing" not in data


def test_paper_h2h_summary_matches_committed_artifact():
    data = json.loads(RESULT.read_text())
    verdicts = data["escalation"]["verdicts"]
    wins = sum(row["lossbench_beats_comparator"] for row in verdicts)
    sig_wins = sum(
        row["lossbench_beats_comparator"] and row["loss_diff_p_holm"] < 0.05
        for row in verdicts
    )
    losses = sum(not row["lossbench_beats_comparator"] for row in verdicts)
    sig_losses = sum(
        (not row["lossbench_beats_comparator"]) and row["loss_diff_p_holm"] < 0.05
        for row in verdicts
    )
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    assert len(verdicts) == 18
    assert (wins, sig_wins, losses, sig_losses) == (9, 9, 9, 0)
    assert "lower loss in 9 of 18" in paper
    assert "all 9 wins are significant" in paper
    routing = data["routing"]["comparisons"]
    assert len(routing) == 3
    assert all(
        (not r["loss_aware_beats_cost_only"]) and r["loss_diff_p_holm"] < 0.05
        for r in routing
    )
    assert "significantly worse than the cost-only rule under all three profiles" in paper


def test_reported_matched_loads_and_budgets_are_exact():
    data = json.loads(RESULT.read_text())
    tolerance = 0.5 / 3000.0
    for arm in data["escalation"]["arms"].values():
        for cell in arm["profiles"].values():
            lb = cell["rules"]["lossbench"]["review_load"]
            assert abs(cell["rules"]["reject"]["review_load"] - lb) <= tolerance
            assert abs(cell["rules"]["random"]["review_load"] - lb) <= tolerance
    for row in data["routing"]["rows"]:
        strong = row["cost_only"]["strong_share"]
        assert abs(row["loss_aware"]["strong_share"] - strong) <= tolerance
        assert abs(row["random_floor"]["strong_share"] - strong) <= tolerance
