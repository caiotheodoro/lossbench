"""Trained-local positive control for the H1 pipeline. NOT model evidence.

Two small scikit-learn classifiers are fitted on the train seed, wrapped as
ordinary ``ModelRunner`` objects and scored by the unmodified ``EvalHarness``
on the eval suite, next to the floors and the ceiling. Their results go
through ``metrics.h1.h1_report`` with ``eligible_classes=("trained_local",)``,
so the output is a ``positive_control`` and cannot be cited for H1
(docs/CLAIMS.md, tests/test_claims.py).

What this run is for:

* it exercises the whole measurement path a real-model run will take
  (prompt in, JSON out, verifier, events with P(error), paired task
  bootstrap, Holm, verdict) with arms that read the input and err;
* it shows whether the H1 rule can detect a rank flip that is known to be
  there (docs/DECISIONS.md D003: this pair was seen to flip on this suite
  in an earlier scratch pilot, so the control is post hoc by construction);
* it fits the one trainable part of the control plane, the escalation
  threshold, on train-seed out-of-fold predictions only, and prices it on
  the eval suite against four comparators under the rule the engine runs;
* it records what the run cost (``effort.py``).

What it is not: the arms are classifiers over ~30 generator classes, their
verdict moves with tree depth and training size, and nothing here says how
language models rank.

Usage:
    python -m experiments.h1_control.run --out experiments/h1_control/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from experiments.h1_control.effort import EffortLog
from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.eval.harness import EvalHarness, summarize_suite
from lossbench.generate import DOMAINS, generate_suite
from lossbench.metrics.bootstrap import (
    DEFAULT_SEED,
    _interval,
    _resampled,
    _two_sided_p,
    holm_adjust,
    required_resamples,
    resample_indices,
)
from lossbench.metrics.h1 import CONTROL_CLASSES, h1_report
from lossbench.policy import fit_escalation_threshold
from lossbench.policy.escalation import should_escalate
from lossbench.replay.simulator import ReplayLab
from lossbench.runners.base import RunnerResult
from lossbench.runners.floors import FLOOR_ARMS, make_floor_runner, parse_prompt_input
from lossbench.schema import PolicyBundle, Severity

BANNER = "TRAINED-LOCAL POSITIVE CONTROL — NOT MODEL EVIDENCE"

# Frozen in docs/DECISIONS.md D003 before this script was first run on the
# eval suite. Changing any value makes the output a different control.
FROZEN = {
    "train_seed": 101,
    "train_tasks_per_domain": 500,
    "eval_seed": 7,
    "eval_tasks_per_domain": 1000,
    "trials": 1,
    "max_steps": 1,
    "label": "canonical JSON of the generator's gold object; one classifier per domain",
    "p_error": "1 - max class probability, stated by the arm as `confidence`",
    "arms": {
        "tfidf_lr": (
            "TfidfVectorizer(INPUT block, ngram_range=(1,2), "
            "token_pattern='[A-Za-z_]+|\\\\d+', sublinear_tf=True) + "
            "LogisticRegression(C=10, max_iter=2000)"
        ),
        "flat_tree": (
            "DictVectorizer(flattened INPUT JSON, sparse=False) + "
            "DecisionTreeClassifier(random_state=0, min_samples_leaf=2), unpruned"
        ),
    },
    "oof": "StratifiedKFold(3, shuffle=True, random_state=0) on classes with >= 3 rows",
    "threshold_grid": 40,
    "permutation_seed": 20261202,
}

_INPUT_START = "\n\nINPUT:\n"
_INPUT_END = "\n\nAnswer with"


def input_block(prompt: str) -> str:
    """The INPUT block of a prompt: what the text arm reads."""
    return prompt[prompt.index(_INPUT_START) : prompt.index(_INPUT_END)]


def flatten(prompt: str) -> dict[str, float]:
    """Flatten the INPUT JSON into numeric and one-hot features."""
    out: dict[str, float] = {}

    def walk(path: str, value) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(f"{path}.{key}" if path else key, child)
            return
        try:
            out[path] = float(value)
        except (TypeError, ValueError):
            out[f"{path}={value}"] = 1.0

    walk("", parse_prompt_input(prompt))
    return out


def _label(gold: dict) -> str:
    return json.dumps(gold, sort_keys=True)


def make_tfidf_lr():
    return make_pipeline(
        TfidfVectorizer(
            preprocessor=input_block,
            ngram_range=(1, 2),
            token_pattern=r"[A-Za-z_]+|\d+",
            sublinear_tf=True,
        ),
        LogisticRegression(C=10, max_iter=2000),
    )


def make_flat_tree():
    return make_pipeline(
        DictVectorizer(sparse=False),
        DecisionTreeClassifier(random_state=0, min_samples_leaf=2),
    )


ARM_SPECS = {
    "tfidf_lr": (make_tfidf_lr, lambda prompts: list(prompts)),
    "flat_tree": (make_flat_tree, lambda prompts: [flatten(p) for p in prompts]),
}


class TrainedLocalRunner:
    """A fitted classifier behind the ModelRunner protocol.

    It sees the prompt and nothing else (no task id, no gold), answers with
    the JSON object of its predicted class and states its top class
    probability as ``confidence``.
    """

    arm_class = "trained_local"

    def __init__(self, name: str, model, featurize) -> None:
        self.name = name
        self._model = model
        self._featurize = featurize

    def decide(self, prompt: str, **params) -> RunnerResult:
        proba = self._model.predict_proba(self._featurize([prompt]))[0]
        top = int(np.argmax(proba))
        answer = json.loads(self._model.classes_[top])
        answer["confidence"] = round(float(proba[top]), 6)
        return RunnerResult(
            text=json.dumps(answer, sort_keys=True),
            model_id=self.name,
            latency_ms=0.0,
            token_usage={"prompt_tokens": 0, "completion_tokens": 0},
            cost=0.0,
        )


def _model_size(model) -> dict:
    """Size of a fitted pipeline: serialized bytes and fitted parameters."""
    final = model.steps[-1][1]
    first = model.steps[0][1]
    size = {"pickle_bytes": len(pickle.dumps(model)), "n_classes": int(len(final.classes_))}
    if hasattr(final, "coef_"):
        size["n_features"] = int(final.coef_.shape[1])
        size["n_parameters"] = int(final.coef_.size + final.intercept_.size)
    if hasattr(final, "tree_"):
        size["n_features"] = int(len(first.vocabulary_))
        size["tree_nodes"] = int(final.tree_.node_count)
        size["tree_depth"] = int(final.tree_.max_depth)
    return size


def _out_of_fold(make_model, features, labels):
    """Train-seed out-of-fold (P(error), was-wrong, row index) triples."""
    counts = Counter(labels)
    rows = [i for i, y in enumerate(labels) if counts[y] >= 3]
    x = [features[i] for i in rows]
    y = [labels[i] for i in rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = cross_val_predict(
            make_model(),
            x,
            y,
            cv=StratifiedKFold(3, shuffle=True, random_state=0),
            method="predict_proba",
        )
    classes = sorted(set(y))
    top = proba.argmax(axis=1)
    return [
        (1.0 - float(proba[j, top[j]]), classes[top[j]] != y[j], classes[top[j]], rows[j])
        for j in range(len(rows))
    ]


def _policy_losses(p_error, errors, sev_policy, sev_true, tau, profile) -> np.ndarray:
    """Per-task cost of the shared escalation rule: a reviewed case pays
    ``escalate_cost``, an unreviewed error pays K(true severity)."""
    out = np.empty(len(errors))
    for i, (p, err, sp, st) in enumerate(zip(p_error, errors, sev_policy, sev_true, strict=True)):
        if should_escalate(p, sp, tau, profile):
            out[i] = profile.escalate_cost
        else:
            out[i] = profile.cost(st) if err else 0.0
    return out


def _sha256(path_free_obj) -> str:
    return hashlib.sha256(json.dumps(path_free_obj, sort_keys=True).encode()).hexdigest()


def run(train_n: int, eval_n: int, effort: EffortLog) -> dict:
    cfg = {**FROZEN, "train_tasks_per_domain": train_n, "eval_tasks_per_domain": eval_n}
    frozen_config = cfg == FROZEN
    profiles = {p: load_cost_profile(p) for p in list_cost_profiles()}

    with effort.stage("generate_suites"):
        train = {d: generate_suite(d, seed=cfg["train_seed"], n_tasks=train_n) for d in DOMAINS}
        evals = {d: generate_suite(d, seed=cfg["eval_seed"], n_tasks=eval_n) for d in DOMAINS}
    tasks = [t for d in DOMAINS for t in evals[d]]
    strata = [t.domain for t in tasks]
    sev_true = [t.severity for t in tasks]
    train_signatures = {t.signature for d in DOMAINS for t in train[d]}
    data = {
        "train_rows": sum(len(v) for v in train.values()),
        "train_prompt_bytes": sum(len(t.prompt.encode()) for v in train.values() for t in v),
        "train_label_bytes": sum(len(_label(t.gold).encode()) for v in train.values() for t in v),
        "eval_rows": len(tasks),
        "eval_prompt_bytes": sum(len(t.prompt.encode()) for t in tasks),
        "eval_prompt_whitespace_words": sum(len(t.prompt.split()) for t in tasks),
        "train_eval_signature_overlap": sum(t.signature in train_signatures for t in tasks),
        "labels": "generator gold; no human labels",
    }
    # Severity of each gold class, learned from the TRAIN seed only: what a
    # deployed policy could know about the band of the action it is taking.
    class_severity = {
        d: {_label(t.gold): t.severity for t in train[d]} for d in DOMAINS
    }

    arms: dict[str, dict] = {}
    models: dict[str, dict] = {}
    for arm, (make_model, featurize) in ARM_SPECS.items():
        with effort.stage(f"train:{arm}", rows=data["train_rows"]):
            fitted = {}
            for d in DOMAINS:
                x = featurize([t.prompt for t in train[d]])
                y = [_label(t.gold) for t in train[d]]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted[d] = make_model().fit(x, y)
        models[arm] = {d: _model_size(m) for d, m in fitted.items()}
        models[arm]["total_pickle_bytes"] = sum(v["pickle_bytes"] for v in models[arm].values())
        with effort.stage(f"out_of_fold:{arm}", rows=data["train_rows"]):
            oof = []
            for d in DOMAINS:
                x = featurize([t.prompt for t in train[d]])
                y = [_label(t.gold) for t in train[d]]
                for p, wrong, predicted, row in _out_of_fold(make_model, x, y):
                    oof.append(
                        (p, wrong, train[d][row].severity, class_severity[d][predicted])
                    )
        with effort.stage(f"evaluate:{arm}", rows=len(tasks)):
            results = []
            for d in DOMAINS:
                harness = EvalHarness(
                    TrainedLocalRunner(arm, fitted[d], featurize), max_steps=cfg["max_steps"]
                )
                results.extend(harness.run_suite(evals[d], trials=cfg["trials"], seed=1))
        arms[arm] = {"results": results, "oof": oof, "class": "trained_local"}

    for arm in FLOOR_ARMS:
        with effort.stage(f"evaluate:{arm}", rows=len(tasks)):
            results = []
            for d in DOMAINS:
                harness = EvalHarness(
                    make_floor_runner(arm, d, cfg["train_seed"]), max_steps=cfg["max_steps"]
                )
                results.extend(harness.run_suite(evals[d], trials=cfg["trials"], seed=1))
        arms[arm] = {"results": results, "class": "reference"}

    errors = {a: [float(not r.success) for r in v["results"]] for a, v in arms.items()}
    arm_class = {a: v["class"] for a, v in arms.items()}
    floor_pass = 1.0 - float(np.mean(errors["modal_constant"]))

    leaderboard = {}
    for arm, v in arms.items():
        summary = summarize_suite(v["results"])
        err = np.asarray(errors[arm])
        leaderboard[arm] = {
            "class": v["class"],
            "pass_at_1": summary["pass_at_1"],
            "parse_rate": summary["parse_rate"],
            "runner_error_rate": summary["error_rate"],
            "erring_tasks": int(err.sum()),
            "errors_by_severity": {
                s.value: int(sum(e for e, t in zip(err, sev_true, strict=True) if t == s))
                for s in Severity
            },
            "loss": {
                pid: round(
                    float(sum(e * p.cost(t) for e, t in zip(err, sev_true, strict=True))), 4
                )
                for pid, p in profiles.items()
            },
        }

    with effort.stage("h1_bootstrap", rows=len(tasks)):
        h1 = h1_report(
            errors,
            arm_class,
            sev_true,
            strata,
            profiles,
            floor_pass,
            trials=cfg["trials"],
            eligible_classes=CONTROL_CLASSES,
        )

    # Control plane: the fitted escalation threshold against four comparators.
    comparators = ("never_escalate", "always_escalate", "no_estimate", "permuted_p_error")
    sev_sources = ("task", "predicted")
    n_tests = len(ARM_SPECS) * len(profiles) * len(sev_sources) * len(comparators)
    n_resamples = required_resamples(n_tests)
    with effort.stage("control_plane", rows=len(tasks), n_resamples=n_resamples):
        idx = resample_indices(strata, n_resamples, DEFAULT_SEED)
        rng = np.random.default_rng(cfg["permutation_seed"])
        rows = []
        for arm in ARM_SPECS:
            events = [r.events[-1] for r in arms[arm]["results"]]
            p_error = [e.calibrated_probability for e in events]
            err = [bool(e.observed_outcome["error"]) for e in events]
            predicted = []
            for task, event in zip(tasks, events, strict=True):
                answer = {
                    k: v
                    for k, v in event.observed_outcome.items()
                    if k not in ("severity", "confidence", "confidence_source", "error")
                }
                predicted.append(class_severity[task.domain][_label(answer)])
            permuted = list(p_error)
            for d in DOMAINS:
                where = [i for i, s in enumerate(strata) if s == d]
                for i, j in zip(where, rng.permutation(where), strict=True):
                    permuted[i] = p_error[j]
            oof = arms[arm]["oof"]
            for pid, profile in profiles.items():
                for source in sev_sources:
                    sev_policy = sev_true if source == "task" else predicted
                    if source == "task":
                        fit = fit_escalation_threshold(
                            [o[0] for o in oof],
                            [o[1] for o in oof],
                            [o[2] for o in oof],
                            profile,
                            grid=cfg["threshold_grid"],
                            expected_loss_guard=True,
                        )
                    else:
                        fit = _fit_predicted(oof, profile, cfg["threshold_grid"])
                    tau = fit["best_threshold"]
                    fitted_loss = _policy_losses(p_error, err, sev_policy, sev_true, tau, profile)
                    if source == "task":
                        # The replay must price exactly what this script prices.
                        bundle = PolicyBundle(
                            id="control", cost_model_id=pid, escalation_threshold=tau
                        )
                        lab = ReplayLab(profile, expected_loss_guard=True)
                        replayed = lab.simulate(events, bundle, tau).after_loss
                        if abs(replayed - float(fitted_loss.sum())) > 1e-3:
                            raise AssertionError("ReplayLab and the shared rule disagree")
                    none_p = [None] * len(err)
                    alternatives = {
                        "never_escalate": _policy_losses(
                            none_p, err, [Severity.LOW] * len(err), sev_true, tau, profile
                        ),
                        "always_escalate": np.full(len(err), profile.escalate_cost),
                        "no_estimate": _policy_losses(
                            none_p, err, sev_policy, sev_true, tau, profile
                        ),
                        "permuted_p_error": _policy_losses(
                            permuted, err, sev_policy, sev_true, tau, profile
                        ),
                    }
                    review_load = float(
                        np.mean(
                            [
                                should_escalate(p, s, tau, profile)
                                for p, s in zip(p_error, sev_policy, strict=True)
                            ]
                        )
                    )
                    for name in comparators:
                        diff = fitted_loss - alternatives[name]
                        samples = _resampled(diff, idx, mean=False)
                        lo, hi = _interval(samples, 0.05)
                        rows.append(
                            {
                                "arm": arm,
                                "cost_model": pid,
                                "severity_seen_by_policy": source,
                                "fitted_threshold": tau,
                                "fit_n": fit["n"],
                                "review_load": round(review_load, 4),
                                "fitted_policy_loss": round(float(fitted_loss.sum()), 4),
                                "comparator": name,
                                "comparator_loss": round(float(alternatives[name].sum()), 4),
                                "loss_diff": round(float(diff.sum()), 4),
                                "loss_diff_ci": [round(lo, 4), round(hi, 4)],
                                "loss_diff_p": _two_sided_p(samples),
                            }
                        )
        del idx
        for row, p_adj in zip(rows, holm_adjust([r["loss_diff_p"] for r in rows]), strict=True):
            row["loss_diff_p_holm"] = p_adj
            row["better_than_comparator"] = bool(p_adj < 0.05 and row["loss_diff"] < 0)
        cells = {}
        for row in rows:
            key = (row["arm"], row["cost_model"], row["severity_seen_by_policy"])
            cells.setdefault(key, []).append(row["better_than_comparator"])
        cell_rows = [
            {
                "arm": a,
                "cost_model": p,
                "severity_seen_by_policy": s,
                "beats_all_four_comparators": all(flags),
                "n_comparators_beaten": sum(flags),
            }
            for (a, p, s), flags in cells.items()
        ]

    return {
        "banner": BANNER,
        "note": (
            "Arms are scikit-learn classifiers fitted on the train seed. This file "
            "shows that the measurement path detects a rank flip it is known to "
            "contain. It is not evidence for H1 and says nothing about language models."
        ),
        "config": cfg,
        "frozen_config": frozen_config,
        "config_sha256": _sha256(cfg),
        "data": data,
        "models": models,
        "leaderboard": leaderboard,
        "modal_floor_pass_rate": floor_pass,
        "h1": h1,
        "control_plane": {
            "note": (
                "Loss of the engine's escalation rule (policy.escalation, expected-loss "
                "guard on) at the "
                "threshold fitted on train-seed out-of-fold predictions, minus each "
                "comparator, on the eval suite. severity_seen_by_policy='task' hands "
                "the policy the task's own severity band, which is derived from the "
                "gold label and is what ReplayLab reads; 'predicted' gives it the band "
                "of the class the arm predicted. Realised loss always uses the task's "
                "severity. Paired task bootstrap, stratified by domain; Holm over all "
                f"{n_tests} comparisons."
            ),
            "n_resamples": n_resamples,
            "bootstrap_seed": DEFAULT_SEED,
            "n_comparisons": n_tests,
            "comparisons": rows,
            "cells": cell_rows,
            "n_cells": len(cell_rows),
            "n_cells_beating_all_four": sum(c["beats_all_four_comparators"] for c in cell_rows),
        },
    }


def _fit_predicted(oof, profile, grid: int) -> dict:
    """Threshold fit when the policy sees the PREDICTED class's severity.

    ``fit_escalation_threshold`` prices and decides on one severity list;
    here the decision uses the predicted band and the realised loss the
    true one, so the grid is walked directly with the same shared rule.
    """
    p = [o[0] for o in oof]
    err = [o[1] for o in oof]
    true = [o[2] for o in oof]
    pred = [o[3] for o in oof]
    costs = [
        (float(_policy_losses(p, err, pred, true, i / grid, profile).sum()), i / grid)
        for i in range(grid + 1)
    ]
    best_cost, best_tau = min(costs, key=lambda c: c[0])
    return {"best_threshold": best_tau, "best_cost": best_cost, "n": len(oof)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=FROZEN["train_tasks_per_domain"])
    parser.add_argument("--eval-n", type=int, default=FROZEN["eval_tasks_per_domain"])
    args = parser.parse_args()
    effort = EffortLog()
    doc = run(args.train_n, args.eval_n, effort)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"control_seed{FROZEN['eval_seed']}_n{args.eval_n * len(DOMAINS)}"
    (args.out / f"{stem}.json").write_text(json.dumps(doc, indent=2) + "\n")
    effort_doc = {"banner": BANNER, "result_file": f"{stem}.json", **effort.summary()}
    (args.out / f"{stem}.effort.json").write_text(json.dumps(effort_doc, indent=2) + "\n")
    print(BANNER)
    for arm, row in doc["leaderboard"].items():
        print(f"  {arm:18s} {row['class']:13s} pass@1={row['pass_at_1']:.4f} "
              f"erring={row['erring_tasks']}")
    for pair in doc["h1"]["pairs"]:
        print(f"  H1 control {pair['arm_a']} vs {pair['arm_b']}: {pair['verdict']} "
              f"({pair['verdict_reason']})")
    cp = doc["control_plane"]
    print(f"  control plane: {cp['n_cells_beating_all_four']} of {cp['n_cells']} cells beat "
          "all four comparators")
    print(f"  effort: wall {effort_doc['total_wall_s']} s, cpu {effort_doc['total_cpu_s']} s, "
          f"peak RSS {effort_doc['peak_rss_mb']} MiB")


if __name__ == "__main__":
    main()
