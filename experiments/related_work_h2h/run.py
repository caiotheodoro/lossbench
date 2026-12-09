"""Offline related-work head-to-head on the recorded seed-7 workload.

Zero model calls. Writes deterministic committed JSON; ``--check`` rebuilds
in memory and compares bytes. W1 is real-model completion evidence re-priced
post hoc; it is demonstration evidence, never H1 evidence.
"""

from __future__ import annotations

import argparse
import json
import warnings
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.h1_control.run import ARM_SPECS, FROZEN, _label
from experiments.related_work_h2h.crc import get_lhat
from experiments.related_work_h2h.routers import (
    cost_only_route,
    threshold_for_share,
)
from lossbench.costs.registry import load_cost_profile
from lossbench.costs.usd import load_usd_profile
from lossbench.eval.harness import parse_outcome
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.payment_repair import SEVERITY_BY_SIGNAL
from lossbench.generate.reconciliation import SEVERITY_BY_EXCEPTION
from lossbench.metrics.bootstrap import (
    DEFAULT_SEED,
    holm_adjust,
    paired_task_bootstrap,
    required_resamples,
    resample_indices,
)
from lossbench.policy.escalation import should_escalate
from lossbench.schema import CostProfile, Severity
from lossbench.scoring.h1_validity import load_suite_tasks, strict_pass

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
OUT = ROOT / "experiments/related_work_h2h/results"
SEED = 20261209
N_FOLDS = 5
CRC_ALPHA_MULTIPLIERS = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
PROFILE_IDS = ("reconciliation", "principal_risk", "usd_back_office_v1")
# Continuously trained sklearn probabilities that decide this non-frozen
# demonstration artifact are put on an explicit canonical numerical boundary before
# any threshold, ranking, routing or serialization decision. Binary risk
# probabilities use a fixed millionths grid. The guard is deliberately small compared
# with that grid: it rejects an output lying within 1e-12 of a rounding boundary
# rather than letting platform libm/floating-point noise choose the cell. It is an
# explicit portability boundary, not a claim that liblinear itself is bit-for-bit
# portable.
RISK_PROBABILITY_SCALE = 1_000_000
RISK_PROBABILITY_GUARD = 1e-12
CLASS_PROBABILITY_TIE_TOLERANCE = 1e-12


class NumericalPortabilityError(RuntimeError):
    """A model probability is too close to the canonical rounding boundary."""


def canonical_probability(
    value: float,
    *,
    scale: int = RISK_PROBABILITY_SCALE,
    allow_exact_half: bool = False,
) -> float:
    """Round a probability exactly onto the canonical ``1 / scale`` grid.

    ``Decimal.from_float`` starts from the exact binary value produced by the model,
    so the rounding rule is platform-independent once a probability is outside the
    fail-closed guard band. Exact halves are rejected unless the caller explicitly
    opts into the fixed half-even rule for exact rational outputs. The returned float
    is the nearest binary representation of the same grid value on every supported
    IEEE-754 platform.
    """
    x = float(value)
    if not np.isfinite(x):
        raise NumericalPortabilityError(f"non-finite probability: {x!r}")
    if x < -RISK_PROBABILITY_GUARD or x > 1.0 + RISK_PROBABILITY_GUARD:
        raise NumericalPortabilityError(f"probability outside [0, 1]: {x!r}")
    x = min(1.0, max(0.0, x))
    scale_decimal = Decimal(scale)
    scaled = Decimal.from_float(x) * scale_decimal
    floor = int(scaled.to_integral_value(rounding=ROUND_FLOOR))
    fraction = scaled - Decimal(floor)
    boundary_margin = abs(fraction - Decimal("0.5")) / scale_decimal
    exact_half = boundary_margin == 0
    if exact_half and not allow_exact_half:
        raise NumericalPortabilityError(
            "probability is exactly on the canonical rounding boundary "
            f"for portable regeneration: value={x!r}, scale={scale}"
        )
    if not exact_half and boundary_margin < Decimal(str(RISK_PROBABILITY_GUARD)):
        raise NumericalPortabilityError(
            "probability is too close to the canonical rounding boundary "
            f"for portable regeneration: value={x!r}, scale={scale}, "
            f"margin={float(boundary_margin)!r}"
        )
    if exact_half:
        integer = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
    else:
        integer = floor + int(fraction >= Decimal("0.5"))
    integer = min(scale, max(0, integer))
    return integer / scale


def canonical_top_index(
    probabilities, *, tolerance: float = CLASS_PROBABILITY_TIE_TOLERANCE
) -> int:
    """First class within the deterministic tie band of the top probability.

    Exact and near-exact ties are decision-time numerical ties, not information
    worth assigning to platform noise. Class-index order is fixed by the fitted
    sklearn classes array, so choosing the first member of the band is portable
    and does not inspect outcomes.
    """
    arr = np.asarray(probabilities, dtype=float)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise NumericalPortabilityError(
            "class probability vector must be finite and one-dimensional"
        )
    top = float(np.max(arr))
    winners = np.flatnonzero((top - arr) <= tolerance)
    return int(winners[0])


def canonical_probabilities(values) -> np.ndarray:
    """Vector form of the portability boundary immediately after model output."""
    arr = np.asarray(values, dtype=float)
    flat = arr.reshape(-1)
    out = np.asarray([canonical_probability(float(v)) for v in flat], dtype=float)
    return out.reshape(arr.shape)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _profile(profile_id: str) -> CostProfile:
    if profile_id.startswith("usd_"):
        return load_usd_profile(profile_id)
    return load_cost_profile(profile_id)


def predicted_band(task, outcome: dict[str, Any] | None) -> Severity:
    """Band implied by the arm's own prediction; malformed actions are CRITICAL."""
    if outcome is None:
        return Severity.CRITICAL
    if task.domain == "reconciliation":
        if outcome.get("verdict") == "MATCH":
            return Severity.LOW
        return SEVERITY_BY_EXCEPTION.get(str(outcome.get("exception_type")), Severity.CRITICAL)
    if task.domain == "payment_repair":
        return SEVERITY_BY_SIGNAL.get(str(outcome.get("exception_type")), Severity.CRITICAL)
    if task.domain == "settlement":
        try:
            return Severity(str(outcome.get("exposure_class")))
        except ValueError:
            return Severity.CRITICAL
    return Severity.CRITICAL


def _confidence(parsed: dict[str, Any] | None) -> float:
    value = None if parsed is None else parsed.get("confidence")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.5
    return min(1.0, max(0.0, out))


def load_w1() -> dict[str, Any]:
    """Load tasks and completions into aligned per-arm records."""
    config = json.loads((RUN / "runconfig.json").read_text())
    tasks = load_suite_tasks(config)
    by_key = {}
    with (RUN / "completions.jsonl").open() as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_key[(row["arm"], row["task_id"])] = row
    arms = {}
    for arm in config["model_ids"]:
        records = []
        for task in tasks:
            row = by_key[(arm, task.id)]
            passed, _unanswered = strict_pass(task, row)
            text = row.get("text") if row.get("text_was_string", True) else None
            parsed = parse_outcome(text) if isinstance(text, str) else None
            usage = row.get("token_usage") or {}
            records.append(
                {
                    "task": task,
                    "error": not passed,
                    "parsed": parsed,
                    "pred_severity": predicted_band(task, parsed),
                    "confidence": _confidence(parsed),
                    "prompt_tokens": float(usage.get("prompt_tokens") or 0.0),
                    "completion_tokens": float(usage.get("completion_tokens") or 0.0),
                }
            )
        arms[arm] = records
    return {"config": config, "tasks": tasks, "arms": arms}


def load_w2() -> dict[str, Any]:
    """Rebuild the D003 trained-local classifier arms on the same seed-7 suite.

    Zero model calls: the arms are scikit-learn classifiers refitted
    deterministically with the frozen helpers in
    ``experiments/h1_control/run.py`` (``ARM_SPECS`` featurizers and
    pipelines, ``FROZEN`` seeds and sizes, ``_label`` gold serialisation).
    The frozen file is imported, never edited. Per the frozen control, the
    severity band the policy sees is the train-seed band of the arm's
    predicted class — what a deployed policy could know — and the arm's
    stated confidence is its top class probability.
    """
    train = {
        d: generate_suite(d, seed=FROZEN["train_seed"], n_tasks=FROZEN["train_tasks_per_domain"])
        for d in DOMAINS
    }
    evals = {
        d: generate_suite(d, seed=FROZEN["eval_seed"], n_tasks=FROZEN["eval_tasks_per_domain"])
        for d in DOMAINS
    }
    tasks = [t for d in DOMAINS for t in evals[d]]
    # Severity of each gold class, learned from the TRAIN seed only, exactly
    # as the frozen control builds it.
    class_severity = {d: {_label(t.gold): t.severity for t in train[d]} for d in DOMAINS}
    by_domain_rows = {d: [i for i, t in enumerate(tasks) if t.domain == d] for d in DOMAINS}
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm, (make_model, featurize) in ARM_SPECS.items():
        records: list[dict[str, Any] | None] = [None] * len(tasks)
        for d in DOMAINS:
            x_train = featurize([t.prompt for t in train[d]])
            y_train = [_label(t.gold) for t in train[d]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = make_model().fit(x_train, y_train)
            rows = by_domain_rows[d]
            x_eval = featurize([tasks[i].prompt for i in rows])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probas = fitted.predict_proba(x_eval)
            classes = list(fitted.classes_)
            for pos, i in enumerate(rows):
                proba = probas[pos]
                # Canonicalize the trained classifier output before either the
                # predicted class or its confidence can affect a downstream
                # decision. The tie rule only acts within numerical noise; the
                # confidence grid is the pre-existing six-decimal contract.
                top = canonical_top_index(proba)
                label = classes[top]
                confidence = canonical_probability(float(proba[top]), allow_exact_half=True)
                answer = json.loads(label)
                answer["confidence"] = confidence
                records[i] = {
                    "task": tasks[i],
                    "error": bool(label != _label(tasks[i].gold)),
                    "parsed": answer,
                    "pred_severity": class_severity[d][label],
                    "confidence": confidence,
                    "prompt_tokens": 0.0,
                    "completion_tokens": 0.0,
                }
        arms[arm] = [r for r in records if r is not None]
    return {
        "config": {
            "note": "D003 frozen control rebuild; classifier arms, zero model calls",
            "frozen": dict(FROZEN),
        },
        "tasks": tasks,
        "arms": arms,
    }


def _features(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "domain": r["task"].domain,
            "predicted_verdict": str((r["parsed"] or {}).get("verdict")),
            "predicted_exception": str((r["parsed"] or {}).get("exception_type")),
            "predicted_severity": r["pred_severity"].value,
            "stated_confidence": r["confidence"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
        }
        for r in records
    ]


def _pipeline():
    return make_pipeline(
        DictVectorizer(sparse=True),
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=200, solver="liblinear", random_state=SEED),
    )


def _fit_predict(train_x, train_y, test_x, seed: int):
    """Inner out-of-fold training probabilities and held-out probabilities."""
    train_y = np.asarray(train_y, dtype=bool)
    if len(set(train_y.tolist())) < 2:
        constant = canonical_probability(float(train_y.mean()))
        inner = np.full(len(train_y), constant)
        test = np.full(len(test_x), constant)
        return inner, test
    counts = np.bincount(train_y.astype(int))
    cv = min(3, int(counts.min()))
    if cv >= 2:
        inner_proba = cross_val_predict(
            _pipeline(),
            train_x,
            train_y,
            cv=StratifiedKFold(cv, shuffle=True, random_state=seed),
            method="predict_proba",
        )
        # cross_val_predict classes are [False, True] in sorted order for bool labels.
        # Canonicalize before any downstream threshold, ranking or serialization use.
        inner = canonical_probabilities(inner_proba[:, 1])
    else:
        constant = canonical_probability(float(train_y.mean()))
        inner = np.full(len(train_y), constant)
    model = _pipeline().fit(train_x, train_y)
    proba = model.predict_proba(test_x)
    classes = list(model.steps[-1][1].classes_)
    positive = classes.index(True) if True in classes else len(classes) - 1
    test = canonical_probabilities(proba[:, positive])
    return np.asarray(inner, dtype=float), np.asarray(test, dtype=float)


def crossfit_risk(records: list[dict[str, Any]], seed: int = SEED) -> dict[str, Any]:
    """Five-fold decision-time P(error), fitted without each held-out fold."""
    n = len(records)
    x = _features(records)
    y = np.asarray([r["error"] for r in records], dtype=bool)
    domains = [r["task"].domain for r in records]
    out = np.empty(n, dtype=float)
    folds = []
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(splitter.split(np.zeros(n), domains)):
        p_train, p_test = _fit_predict(
            [x[i] for i in train], y[train], [x[i] for i in test], seed + fold
        )
        out[test] = p_test
        folds.append(
            {
                "fold": fold,
                "train": np.asarray(train),
                "test": np.asarray(test),
                "p_train": np.asarray(p_train),
                "p_test": np.asarray(p_test),
            }
        )
    return {"p_error": out, "folds": folds}


def fit_predicted_guard(
    probabilities,
    errors,
    true_severities,
    predicted_severities,
    profile: CostProfile,
    grid: int = 40,
) -> dict:
    """Predicted-band threshold fit for the guarded LossBench rule.

    The frozen classifier control's `_fit_predicted` handles the split between
    predicted severity (decision input) and true severity (realised cost), but
    it calls `should_escalate` without the expected-loss guard. Issue #52
    requires the guarded rule, so this local adaptation walks the same grid
    while calling the shared escalation predicate with
    `expected_loss_guard=True`. The frozen control file is not edited.
    """
    best = None
    for step in range(grid + 1):
        tau = step / grid
        total = 0.0
        for p, err, true_sev, pred_sev in zip(
            probabilities, errors, true_severities, predicted_severities, strict=True
        ):
            if should_escalate(
                p, pred_sev, tau, profile, expected_loss_guard=True
            ):
                total += profile.escalate_cost
            elif err:
                total += profile.cost(true_sev)
        if best is None or total < best[0]:
            best = (total, tau)
    return {"best_cost": best[0], "best_threshold": best[1]}


def apply_lossbench_rule(
    probabilities,
    predicted_severities,
    threshold: float,
    profile: CostProfile,
) -> np.ndarray:
    """Decision-time application of the guarded LossBench escalation rule.

    The inputs are exactly what a deployed policy can know: the out-of-fold
    decision-time P(error) and the band of the arm's own predicted class.
    Gold labels and true severity bands are not parameters of this function;
    they enter only the training-fold threshold fit and the ex-post pricing.
    """
    return np.asarray(
        [
            should_escalate(p, sev, threshold, profile, expected_loss_guard=True)
            for p, sev in zip(probabilities, predicted_severities, strict=True)
        ],
        dtype=bool,
    )


def decision_time_severity(record: dict[str, Any], severity_seen: str) -> Severity:
    """Extract the severity input a policy is registered to see.

    ``predicted`` is the primary decision-time input: the band of the arm's
    own predicted class. ``gold`` exists only for explicitly labelled leak
    sensitivity analysis. Keeping this extraction in one function gives the
    adversarial tests the same policy-input boundary the generator uses.
    """
    if severity_seen == "predicted":
        return record["pred_severity"]
    if severity_seen == "gold":
        return record["task"].severity
    raise ValueError(f"unknown severity_seen mode: {severity_seen}")


def apply_lossbench_rule_to_records(
    records: list[dict[str, Any]],
    probabilities,
    threshold: float,
    profile: CostProfile,
    *,
    severity_seen: str = "predicted",
) -> np.ndarray:
    """Apply the guarded rule through the same record-input boundary as the run."""
    return apply_lossbench_rule(
        probabilities,
        [decision_time_severity(record, severity_seen) for record in records],
        threshold,
        profile,
    )


def top_k_decisions(scores, k: int) -> np.ndarray:
    """Exactly k decisions by descending decision-time score, stable ties."""
    scores = np.asarray(scores, dtype=float)
    out = np.zeros(len(scores), dtype=bool)
    order = np.argsort(-scores, kind="stable")
    for rank, pos in enumerate(order):
        out[int(pos)] = rank < int(k)
    return out


def matched_threshold(p_error, target_load: float) -> float:
    """Smallest t whose escalation share is <= target_load (reject option)."""
    qs = np.sort(np.asarray(p_error, dtype=float))[::-1]
    k = int(np.floor(target_load * len(qs)))
    return float("inf") if k == 0 else float(qs[k - 1])


def policy_losses(
    escalated: np.ndarray,
    errors: np.ndarray,
    true_severities: list[Severity],
    profile: CostProfile,
) -> np.ndarray:
    true_cost = np.asarray([profile.cost(s) for s in true_severities], dtype=float)
    return np.where(escalated, profile.escalate_cost, errors.astype(float) * true_cost)


def _bool_array(indices, decisions_by_index: dict[int, bool], n: int) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    for i, value in decisions_by_index.items():
        out[i] = value
    return out


def evaluate_escalation(w1: dict[str, Any]) -> dict[str, Any]:
    tasks = w1["tasks"]
    strata = [t.domain for t in tasks]
    true_sev = [t.severity for t in tasks]
    profiles = {pid: _profile(pid) for pid in PROFILE_IDS}
    arms_out: dict[str, Any] = {}
    comparison_cells = []
    for arm, records in w1["arms"].items():
        risk = crossfit_risk(records)
        errors = np.asarray([r["error"] for r in records], dtype=bool)
        pred_sev = [r["pred_severity"] for r in records]
        stated_p = np.asarray([1.0 - r["confidence"] for r in records], dtype=float)
        n = len(records)
        arm_profiles: dict[str, Any] = {}
        for profile_id, profile in profiles.items():
            decisions: dict[str, dict[int, bool]] = {
                "lossbench": {},
                "reject": {},
                "random": {},
                **{f"crc_{mult:g}": {} for mult in CRC_ALPHA_MULTIPLIERS},
            }
            fitted_rows = []
            rng = np.random.default_rng(SEED)
            for fold in risk["folds"]:
                train = fold["train"]
                test = fold["test"]
                p_train = fold["p_train"]
                p_test = fold["p_test"]
                # The policy sees only the predicted band; labelled training
                # outcomes still price realised cost on the true band. See
                # fit_predicted_guard for why the frozen control helper cannot
                # be reused unchanged for the guarded rule.
                fit = fit_predicted_guard(
                    p_train,
                    errors[train],
                    [true_sev[i] for i in train],
                    [pred_sev[i] for i in train],
                    profile,
                    grid=40,
                )
                tau = float(fit["best_threshold"])
                lb_train = apply_lossbench_rule_to_records(
                    [records[int(train[j])] for j in range(len(train))],
                    [float(p_train[j]) for j in range(len(train))],
                    tau,
                    profile,
                    severity_seen="predicted",
                )
                target_load = float(lb_train.mean())
                lb_test_arr = apply_lossbench_rule_to_records(
                    [records[int(idx)] for idx in test],
                    [float(p_test[pos]) for pos in range(len(test))],
                    tau,
                    profile,
                    severity_seen="predicted",
                )
                lb_test = [bool(v) for v in lb_test_arr]
                for pos, idx in enumerate(test):
                    decisions["lossbench"][int(idx)] = bool(lb_test_arr[pos])
                # The verdict comparator is the reject rule at the same
                # realised review load on this held-out fold: the top-k
                # decision-time error probabilities, where k is the number
                # LossBench escalates. Ties are broken by stable numpy order;
                # no gold outcome enters the ordering. This is stronger and
                # more exact than carrying a train quantile across a fold.
                k_review = int(sum(lb_test))
                reject_test = top_k_decisions(p_test, k_review)
                for pos, idx in enumerate(test):
                    decisions["reject"][int(idx)] = bool(reject_test[pos])
                if k_review:
                    chosen = rng.choice(len(test), size=k_review, replace=False)
                    for pos in chosen:
                        decisions["random"][int(test[pos])] = True
                lambdas = np.linspace(0.0, 1.0, 101)
                true_cost_train = np.asarray(
                    [profile.cost(true_sev[i]) for i in train], dtype=float
                )
                for mult in CRC_ALPHA_MULTIPLIERS:
                    escalated = p_train[:, None] >= lambdas[None, :]
                    # CRC controls the monotone error-loss component: review
                    # removes the error cost. Review cost itself is not inside
                    # lambda selection; the committed scorer prices it below.
                    table = np.where(
                        escalated,
                        0.0,
                        errors[train].astype(float)[:, None] * true_cost_train[:, None],
                    )
                    alpha = float(mult * profile.escalate_cost)
                    lam = float(
                        get_lhat(table, lambdas, alpha, B=profile.cost(Severity.CRITICAL))
                    )
                    for pos, idx in enumerate(test):
                        decisions[f"crc_{mult:g}"][int(idx)] = float(p_test[pos]) >= lam
                    fitted_rows.append(
                        {"fold": int(fold["fold"]), "alpha_multiplier": mult, "lambda": lam}
                    )
                fitted_rows.append(
                    {
                        "fold": int(fold["fold"]),
                        "threshold": tau,
                        "target_train_review_load": target_load,
                        "matched_review_k_test": k_review,
                    }
                )
            rule_rows: dict[str, Any] = {}
            for name, by_index in decisions.items():
                esc = _bool_array(np.arange(n), by_index, n)
                loss = policy_losses(esc, errors, true_sev, profile)
                rule_rows[name] = {
                    "review_load": float(esc.mean()),
                    "loss_per_1000": float(loss.mean() * 1000.0),
                    "losses": loss,
                    "unreviewed_errors": errors & ~esc,
                }
            never = np.zeros(n, dtype=bool)
            always = np.ones(n, dtype=bool)
            rule_rows["never"] = {
                "review_load": 0.0,
                "loss_per_1000": float(
                    policy_losses(never, errors, true_sev, profile).mean() * 1000
                ),
                "losses": policy_losses(never, errors, true_sev, profile),
                "unreviewed_errors": errors,
            }
            rule_rows["always"] = {
                "review_load": 1.0,
                "loss_per_1000": float(
                    policy_losses(always, errors, true_sev, profile).mean() * 1000
                ),
                "losses": policy_losses(always, errors, true_sev, profile),
                "unreviewed_errors": np.zeros(n, dtype=bool),
            }
            crc_points = {
                name: {
                    "alpha_multiplier": float(name.removeprefix("crc_")),
                    "review_load": row["review_load"],
                    "loss_per_1000": row["loss_per_1000"],
                }
                for name, row in rule_rows.items()
                if name.startswith("crc_")
            }
            nearest = min(
                crc_points,
                key=lambda name: abs(
                    crc_points[name]["review_load"] - rule_rows["lossbench"]["review_load"]
                ),
            )
            stated_esc = stated_p >= matched_threshold(stated_p, 0.1)
            stated_loss = policy_losses(stated_esc, errors, true_sev, profile)
            arm_profiles[profile_id] = {
                "rules": rule_rows,
                "crc_nearest": nearest,
                "crc_frontier": crc_points,
                "fitted": fitted_rows,
                "stated_confidence_secondary": {
                    "review_load": float(stated_esc.mean()),
                    "loss_per_1000": float(stated_loss.mean() * 1000.0),
                    "distinct_stated_confidence": sorted({r["confidence"] for r in records}),
                },
            }
            for comparator in ("reject", nearest, "random"):
                comparison_cells.append((arm, profile_id, comparator))
        # gold-leak sensitivity: same fitted threshold family is not reused; this
        # simple sensitivity applies unknown-risk severity substitution only.
        leak = []
        for profile_id, profile in profiles.items():
            esc = apply_lossbench_rule_to_records(
                records,
                risk["p_error"],
                0.5,
                profile,
                severity_seen="gold",
            )
            loss = policy_losses(esc, errors, true_sev, profile)
            leak.append(
                {
                    "profile": profile_id,
                    "label": "GOLD-LEAK SENSITIVITY — not decision-time available",
                    "review_load": float(esc.mean()),
                    "loss_per_1000": float(loss.mean() * 1000),
                }
            )
        arms_out[arm] = {
            "_risk": risk,
            "profiles": arm_profiles,
            "p_error_distinct": int(len(set(np.round(risk["p_error"], 12)))),
            "error_rate": float(errors.mean()),
            "gold_leak_sensitivity": leak,
        }
    # Bootstrap comparator minus LossBench, positive means LossBench is lower.
    n_resamples = required_resamples(len(comparison_cells))
    indices = resample_indices(strata, n_resamples, DEFAULT_SEED)
    raw = []
    for arm, profile_id, comparator in comparison_cells:
        cell = arms_out[arm]["profiles"][profile_id]
        base = cell["rules"]["lossbench"]
        comp = cell["rules"][comparator]
        stats = paired_task_bootstrap(
            comp["losses"],
            base["losses"],
            comp["unreviewed_errors"].astype(float),
            base["unreviewed_errors"].astype(float),
            strata,
            n_resamples=n_resamples,
            indices=indices,
        )
        raw.append(
            {
                "arm": arm,
                "profile": profile_id,
                "comparator": "crc" if comparator.startswith("crc_") else comparator,
                "crc_point": comparator if comparator.startswith("crc_") else None,
                "loss_diff_comparator_minus_lossbench": stats["loss_diff"],
                "loss_diff_ci": stats["loss_diff_ci"],
                "loss_diff_p": stats["loss_diff_p"],
                "loss_diff_per_1000": stats["loss_diff"] / len(strata) * 1000.0,
            }
        )
    adjusted = holm_adjust([r["loss_diff_p"] for r in raw])
    verdicts = []
    for row, p_holm in zip(raw, adjusted, strict=True):
        row["loss_diff_p_holm"] = p_holm
        row["lossbench_beats_comparator"] = bool(row["loss_diff_ci"][0] > 0.0 and p_holm < 0.05)
        verdicts.append(
            {k: v for k, v in row.items() if k != "loss_diff_ci"}
            | {"loss_diff_ci": row["loss_diff_ci"]}
        )
    return {
        "arms": arms_out,
        "family": {
            "size": len(raw),
            "n_resamples": n_resamples,
            "bootstrap_seed": DEFAULT_SEED,
            "alpha": 0.05,
            "difference_direction": "comparator minus LossBench; positive favors LossBench",
        },
        "comparisons": raw,
        "verdicts": verdicts,
    }


def routing_fold_score_arrays(
    risks: dict[str, Any], strong: str, weak: str, fold_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training/test routing scores for one outer fold.

    The training score must come from that fold's inner training-fold risk
    probabilities (``p_train``), never the concatenated out-of-fold
    ``p_error`` vector: rows in the concatenated vector were scored when they
    were held out in a *different* outer fold, so using them here can leak
    the current fold's held-out outcomes into threshold calibration.
    """
    strong_fold = risks[strong]["folds"][fold_index]
    weak_fold = risks[weak]["folds"][fold_index]
    if not np.array_equal(strong_fold["train"], weak_fold["train"]):
        raise ValueError("strong/weak risk folds have different training rows")
    if not np.array_equal(strong_fold["test"], weak_fold["test"]):
        raise ValueError("strong/weak risk folds have different held-out rows")
    score_train = weak_fold["p_train"] - strong_fold["p_train"]
    score_test = weak_fold["p_test"] - strong_fold["p_test"]
    return strong_fold["train"], strong_fold["test"], score_train, score_test


def select_fold_arms(
    w1: dict[str, Any], arms: list[str], folds: list[dict[str, np.ndarray]]
) -> list[dict[str, Any]]:
    """Select strong/weak arms inside each outer fold from its training rows.

    The union of outer-fold training indices is the entire dataset because the
    folds partition it. Arm identity is therefore never a union measurement:
    every fold gets rates computed only on that fold's training rows.
    """
    per_fold = []
    for fold in folds:
        train = fold["train"]
        rates = {
            arm: float(np.mean([not w1["arms"][arm][int(i)]["error"] for i in train]))
            for arm in arms
        }
        per_fold.append(
            {
                "strong": max(arms, key=lambda arm: rates[arm]),
                "weak": min(arms, key=lambda arm: rates[arm]),
                "train_pass_rates": rates,
            }
        )
    return per_fold


def evaluate_routing(w1: dict[str, Any], risks: dict[str, Any]) -> dict[str, Any]:
    tasks = w1["tasks"]
    strata = [t.domain for t in tasks]
    true_sev = [t.severity for t in tasks]
    arms = list(w1["arms"])
    n = len(tasks)
    domains = [t.domain for t in tasks]
    folds = []
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for train, test in splitter.split(np.zeros(n), domains):
        folds.append({"train": train, "test": test})

    # The strong/weak arm identity is a per-fold training measurement; the
    # fold's own assignment governs every routing quantity fitted or applied
    # inside it. Unioning training indices across outer folds would cover all
    # rows because the folds partition the dataset.
    per_fold = select_fold_arms(w1, arms, folds)
    pass_rate = {
        arm: float(np.mean([pf["train_pass_rates"][arm] for pf in per_fold]))
        for arm in arms
    }

    # Protocol score: P(weak errs) - P(strong errs), with no severity cost in
    # the score. Both probabilities are the same cross-fitted risk signal used
    # by the escalation comparison. The RouteLLM-style default threshold is
    # 0.5; its induced training-fold share is budget b. Each fold scores with
    # its own training-selected strong/weak assignment.
    cost_decisions = np.zeros(n, dtype=bool)
    train_shares = []
    for fi, fold in enumerate(folds):
        train, test = fold["train"], fold["test"]
        strong_f = per_fold[fi]["strong"]
        weak_f = per_fold[fi]["weak"]
        risk_train, risk_test, score_train, score_test = routing_fold_score_arrays(
            risks, strong_f, weak_f, fi
        )
        if not np.array_equal(risk_train, train) or not np.array_equal(risk_test, test):
            raise ValueError("routing strong-arm fold does not match risk fold")
        b_train = float((score_train >= 0.5).mean())
        train_shares.append(b_train)
        threshold = threshold_for_share(score_train, b_train)
        cost_decisions[test] = cost_only_route(score_test, threshold)
    strong_share = float(np.mean(train_shares))
    fold_selections = [
        {
            "fold": fi,
            "strong_arm": pf["strong"],
            "weak_arm": pf["weak"],
            "train_pass_rates": pf["train_pass_rates"],
        }
        for fi, pf in enumerate(per_fold)
    ]
    strong = per_fold[0]["strong"] if all(
        pf["strong"] == per_fold[0]["strong"] for pf in per_fold
    ) else None
    weak = per_fold[0]["weak"] if all(
        pf["weak"] == per_fold[0]["weak"] for pf in per_fold
    ) else None
    errors = {
        arm: np.asarray([r["error"] for r in w1["arms"][arm]], dtype=bool) for arm in arms
    }
    profiles = {pid: _profile(pid) for pid in PROFILE_IDS}
    rows = []
    raw = []
    for profile_id, profile in profiles.items():
        loss_decisions = np.zeros(n, dtype=bool)
        random_decisions = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(SEED)
        for fi, fold in enumerate(folds):
            test = fold["test"]
            strong_f = per_fold[fi]["strong"]
            weak_f = per_fold[fi]["weak"]
            # Enforce the same strong-call count as the cost-only rule on
            # each held-out fold. This is a budget constraint over
            # decision-time scores, not label access; it is what makes the
            # comparison exactly fixed-budget rather than approximately so.
            k_strong = int(cost_decisions[test].sum())
            gaps_test = []
            strong_p_test = risks[strong_f]["folds"][fi]["p_test"]
            weak_p_test = risks[weak_f]["folds"][fi]["p_test"]
            for pos, i in enumerate(test):
                i = int(i)
                ps = (
                    float(strong_p_test[pos])
                    * profile.cost(w1["arms"][strong_f][i]["pred_severity"])
                )
                pw = (
                    float(weak_p_test[pos])
                    * profile.cost(w1["arms"][weak_f][i]["pred_severity"])
                )
                gaps_test.append(ps - pw)
            # strong-minus-weak loss: lowest (most negative) gaps favor strong.
            order = np.argsort(np.asarray(gaps_test), kind="stable")
            for rank, pos in enumerate(order):
                loss_decisions[int(test[pos])] = rank < k_strong
            if k_strong:
                chosen = rng.choice(len(test), size=k_strong, replace=False)
                for pos in chosen:
                    random_decisions[int(test[pos])] = True

        def realise(decisions, profile=profile):
            # Each fold's tasks are realised under that fold's own
            # training-selected strong/weak assignment.
            chosen_error = np.zeros(n, dtype=bool)
            for fi, fold in enumerate(folds):
                test = fold["test"]
                s_arm = per_fold[fi]["strong"]
                w_arm = per_fold[fi]["weak"]
                chosen_error[test] = np.where(
                    decisions[test], errors[s_arm][test], errors[w_arm][test]
                )
            cost = np.asarray([profile.cost(s) for s in true_sev]) * chosen_error.astype(float)
            return cost, chosen_error

        cost_loss, err_loss = realise(loss_decisions)
        cost_only, err_cost = realise(cost_decisions)
        random_loss, err_rand = realise(random_decisions)
        stats = paired_task_bootstrap(
            cost_only,
            cost_loss,
            err_cost.astype(float),
            err_loss.astype(float),
            strata,
            n_resamples=required_resamples(3),
        )
        raw.append(
            {
                "profile": profile_id,
                "loss_diff_cost_only_minus_loss_aware": stats["loss_diff"],
                "loss_diff_per_1000": stats["loss_diff"] / n * 1000.0,
                "loss_diff_ci": stats["loss_diff_ci"],
                "loss_diff_p": stats["loss_diff_p"],
            }
        )
        rows.append(
            {
                "profile": profile_id,
                "strong_arm": strong,
                "weak_arm": weak,
                "strong_arm_selection": (
                    "unanimous across outer folds"
                    if strong is not None
                    else "per-fold; see fold_arm_selection"
                ),
                "fold_arm_selection": fold_selections,
                "training_pass_rates": pass_rate,
                "budget_b_train_mean": strong_share,
                "cost_only": {
                    "strong_share": float(cost_decisions.mean()),
                    "loss_per_1000": float(cost_only.mean() * 1000.0),
                },
                "loss_aware": {
                    "strong_share": float(loss_decisions.mean()),
                    "loss_per_1000": float(cost_loss.mean() * 1000.0),
                },
                "random_floor": {
                    "strong_share": float(random_decisions.mean()),
                    "loss_per_1000": float(random_loss.mean() * 1000.0),
                },
            }
        )
    adjusted = holm_adjust([r["loss_diff_p"] for r in raw])
    for row, p in zip(raw, adjusted, strict=True):
        row["loss_diff_p_holm"] = p
        row["loss_aware_beats_cost_only"] = bool(row["loss_diff_ci"][0] > 0.0 and p < 0.05)
    return {"budget_b": strong_share, "rows": rows, "comparisons": raw}


def build_results() -> dict[str, Any]:
    w1 = load_w1()
    escalation = evaluate_escalation(w1)
    risks = {arm: escalation["arms"][arm]["_risk"] for arm in w1["arms"]}
    routing = evaluate_routing(w1, risks)
    llm = {
        "schema": "lossbench.related-work-h2h.v1",
        "status": "complete",
        "label": "post hoc offline demonstration on recorded completions; not H1 evidence",
        "workload": "W1 committed seed-7 completions; zero new model calls",
        "seed": SEED,
        "risk_model": (
            "5-fold stratified-by-domain logistic regression (liblinear, standardized); "
            "features: domain, predicted class, "
            "predicted severity, stated confidence, prompt/completion tokens; inner training-fold "
            "probabilities fit thresholds/CRC, outer probabilities price held-out folds"
        ),
        "numerical_portability": {
            "canonical_boundary": (
                "binary risk probabilities are rounded onto a fixed millionths grid "
                "immediately after sklearn predict_proba/cross_val_predict output and "
                "before every downstream threshold, ranking, routing or serialization decision"
            ),
            "scale": RISK_PROBABILITY_SCALE,
            "rounding": "nearest grid point, exact Decimal conversion, exact halves rejected",
            "guard": RISK_PROBABILITY_GUARD,
            "guard_meaning": (
                "regeneration fails closed when a probability is this close to a rounding "
                "boundary; sklearn/liblinear training itself is not claimed bit-for-bit portable"
            ),
        },
        "severity_seen_by_policy": "predicted band (malformed/missing prediction -> CRITICAL)",
        "profiles": list(PROFILE_IDS),
        "escalation": escalation,
        "routing": routing,
    }
    w2 = load_w2()
    control_escalation = evaluate_escalation(w2)
    control = {
        "schema": "lossbench.related-work-h2h-control.v1",
        "status": "incomplete_control_only",
        "label": (
            "CONTROL-ONLY, NON-PROTOCOL, INCOMPLETE escalation artifact on the "
            "D003 trained-local classifier arms (tfidf_lr, flat_tree), rebuilt "
            "with the frozen helpers in experiments/h1_control/run.py with zero "
            "model calls. The arms are scikit-learn classifiers over generator "
            "classes: every number here is control-only evidence about the "
            "measurement path and escalation comparator behaviour. It is not "
            "model evidence, not H1 evidence, and says nothing about language "
            "models. No routing surface is run or claimed here: the registered "
            "issue protocol scopes routing arms to W1 only, so this artifact is "
            "incomplete as a head-to-head comparison surface."
        ),
        "workload": (
            "W2 control-only escalation surface: D003 classifier arms on the "
            "same seed-7 suite (train seed 101, eval seed 7, 1,000 tasks per "
            "domain), same cross-fitted risk protocol and matched-load "
            "escalation comparators as W1; routing is absent because the issue "
            "protocol defines routing arms as W1 only"
        ),
        "seed": SEED,
        "risk_model": (
            "same 5-fold stratified-by-domain logistic regression protocol as W1, "
            "with the same canonical millionths-grid probability boundary; "
            "stated confidence is the classifier's top class probability"
        ),
        "numerical_portability": {
            "canonical_boundary": (
                "binary risk probabilities are rounded onto a fixed millionths grid "
                "immediately after sklearn predict_proba/cross_val_predict output and "
                "before every downstream threshold, ranking, routing or serialization decision"
            ),
            "scale": RISK_PROBABILITY_SCALE,
            "rounding": "nearest grid point, exact Decimal conversion, exact halves rejected",
            "guard": RISK_PROBABILITY_GUARD,
            "guard_meaning": (
                "regeneration fails closed when a probability is this close to a rounding "
                "boundary; sklearn/liblinear training itself is not claimed bit-for-bit portable"
            ),
            "classifier_output_boundary": (
                "W2 classifier labels use the first class within a 1e-12 top-probability "
                "tie band; their confidence is canonicalized on the same millionths grid, "
                "with exact halves resolved half-even because they can be exact rational ratios"
            ),
        },
        "severity_seen_by_policy": (
            "train-seed band of the arm's predicted class (the frozen control's "
            "decision-time severity); realised loss always uses the task's true band"
        ),
        "profiles": list(PROFILE_IDS),
        "escalation": control_escalation,
    }
    return {"llm": llm, "control": control}


def _strip_loss_arrays(doc: dict[str, Any]) -> dict[str, Any]:
    """Remove per-task arrays from committed JSON after using them in-memory."""
    def strip(value):
        if isinstance(value, dict):
            return {
                k: strip(v)
                for k, v in value.items()
                if k
                not in {
                    "losses", "unreviewed_errors", "train", "test",
                    "p_train", "p_test", "_risk",
                }
            }
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return strip(doc)


def write_results(check: bool = False) -> int:
    built = build_results()
    outputs = {
        OUT / "h2h_seed7_llm.json": _strip_loss_arrays(built["llm"]),
        OUT / "h2h_seed7_control.json": _strip_loss_arrays(built["control"]),
    }
    ok = True
    for path, doc in outputs.items():
        text = json.dumps(_jsonable(doc), indent=2, sort_keys=True) + "\n"
        if check:
            same = path.exists() and path.read_text() == text
            print(f"{path}: {'reproduced' if same else 'DIFFER'}")
            ok = ok and same
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return write_results(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
