"""Severity-construct audit and stored-completion sensitivity analysis.

This module separates three things the finance-v1 artifact left implicit:

* ``task.severity``: the severity label stored on the generated task and used
  by the frozen v1 loss calculation;
* ``exposure_class``: the settlement exposure class recomputed from
  ``initial_state`` by the published settlement rule; and
* ``K(severity)``: the cost-profile lookup applied to an outcome error.

The exposure-aligned analysis is a deterministic sensitivity analysis over
stored rows. It is construct-fragility evidence, not a new H1 measurement and
not permission to rewrite the frozen v1 result.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lossbench.costs.registry import load_cost_profile
from lossbench.eval.harness import domain_verifier, is_blank_completion, parse_outcome
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.settlement import compute_verdict_from_state
from lossbench.metrics.bootstrap import DEFAULT_SEED, paired_task_bootstrap, resample_indices
from lossbench.metrics.h1 import H1_PROFILES
from lossbench.schema import Severity, Task
from lossbench.util.canonical import canonical_json

FROZEN_V1_SEVERITY = "frozen_v1_task_severity"
EXPOSURE_ALIGNED_SENSITIVITY = "exposure_aligned_posthoc_sensitivity"
SEVERITY_SEMANTICS = (FROZEN_V1_SEVERITY, EXPOSURE_ALIGNED_SENSITIVITY)

LOWER_REVIEW_BANDS = frozenset((Severity.LOW.value, Severity.MEDIUM.value))
UPPER_REVIEW_BANDS = frozenset((Severity.HIGH.value, Severity.CRITICAL.value))

CANONICAL_SOURCE_ARTIFACT = "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
CANONICAL_COMPLETIONS_SHA256 = "d8f7c002849a4f3c404030e640617000413ddd0d10f854f51e8dc00600cf677f"
CANONICAL_SUITE_SEED = 7
CANONICAL_TASKS_PER_DOMAIN = 1000
CANONICAL_BOOTSTRAP_RESAMPLES = 10000
CANONICAL_ARM_A = "qwen2.5-7b-instruct-q4_k_m"
CANONICAL_ARM_B = "phi-4-mini-instruct-q4_k_m"


class StoredCompletionError(ValueError):
    """The stored completion rows do not exactly cover the declared task order."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_tasks(
    seed: int = CANONICAL_SUITE_SEED, n_tasks_per_domain: int = CANONICAL_TASKS_PER_DOMAIN
) -> list[Task]:
    """Regenerate the canonical suite in the exact order full_run evaluates it."""
    return [
        task
        for domain in DOMAINS
        for task in generate_suite(domain, seed=seed, n_tasks=n_tasks_per_domain)
    ]


def task_manifest_hash(tasks: Sequence[Task]) -> str:
    """Hash the loss-relevant and verifier-relevant generated task manifest.

    The hash includes every task field, so a hidden label edit, state edit or
    selective task substitution changes it. Completion text is not part of the
    manifest.
    """
    manifest = [task.model_dump(mode="json") for task in tasks]
    return sha256_text(canonical_json(manifest))


def task_order_hash(tasks: Sequence[Task]) -> str:
    return sha256_text(canonical_json([task.id for task in tasks]))


def computed_exposure_class(task: Task) -> str | None:
    """Settlement exposure recomputed from initial_state; None elsewhere.

    This deliberately ignores ``task.gold``: a copied or substituted gold label
    cannot choose the sensitivity label. The same published rule that the
    verifier applies to the state is the only source.
    """
    if task.domain != "settlement":
        return None
    return str(compute_verdict_from_state(task.initial_state)["exposure_class"])


def effective_severity(task: Task, semantics: str) -> Severity:
    """Severity used for loss under one explicitly named semantics.

    ``frozen_v1_task_severity`` is the stored label, exactly as the frozen
    artifact scored it. ``exposure_aligned_posthoc_sensitivity`` replaces the
    settlement label with the state-derived exposure class and leaves the other
    two domains unchanged. No other implicit mapping is accepted.
    """
    if semantics == FROZEN_V1_SEVERITY:
        return Severity(task.severity)
    if semantics == EXPOSURE_ALIGNED_SENSITIVITY:
        exposure = computed_exposure_class(task)
        return Severity(exposure) if exposure is not None else Severity(task.severity)
    raise ValueError(
        f"unknown severity semantics {semantics!r}; expected one of {SEVERITY_SEMANTICS}"
    )


def _review_side(severity: str) -> str:
    if severity in LOWER_REVIEW_BANDS:
        return "below_high_review_threshold"
    if severity in UPPER_REVIEW_BANDS:
        return "at_or_above_high_review_threshold"
    raise ValueError(f"unknown severity band {severity!r}")


def severity_mismatch_table(tasks: Sequence[Task]) -> dict[str, Any]:
    """Generated settlement severity/exposure cross-tab and mismatch totals.

    Two mismatch concepts are reported because they answer different questions:

    * strict scalar mismatch: the stored band and the exposure band differ at
      all;
    * review-threshold-crossing mismatch: the difference crosses the LOW/
      MEDIUM versus HIGH/CRITICAL boundary that determines mandatory HITL in
      the settlement rule.

    Reporting only the second number would hide the non-crossing MEDIUM/LOW
    disagreements, so both are first-class output.
    """
    counts: Counter[tuple[str, str, str]] = Counter()
    rows_out = []
    strict = 0
    crossing = 0
    settlement_n = 0
    for task in tasks:
        if task.domain != "settlement":
            continue
        settlement_n += 1
        exposure = computed_exposure_class(task)
        if exposure is None:  # pragma: no cover - domain guard makes this impossible
            raise ValueError(f"no exposure class for {task.id}")
        signal = str(task.initial_state["settlement_signal"]["signal"])
        stored = task.severity.value
        counts[(signal, stored, exposure)] += 1

    for (signal, stored, exposure), count in sorted(counts.items()):
        strict_mismatch = stored != exposure
        crosses = strict_mismatch and _review_side(stored) != _review_side(exposure)
        strict += count if strict_mismatch else 0
        crossing += count if crosses else 0
        rows_out.append(
            {
                "signal": signal,
                "task_severity": stored,
                "computed_exposure_class": exposure,
                "count": count,
                "strict_scalar_mismatch": strict_mismatch,
                "crosses_high_review_threshold": crosses,
            }
        )
    return {
        "domain": "settlement",
        "n_tasks": settlement_n,
        "strict_scalar_mismatch_count": strict,
        "strict_scalar_mismatch_share": strict / settlement_n if settlement_n else None,
        "review_threshold_crossing_mismatch_count": crossing,
        "review_threshold_crossing_mismatch_share": crossing / settlement_n
        if settlement_n
        else None,
        "review_threshold_definition": (
            "LOW/MEDIUM are below the settlement HIGH-review threshold; "
            "HIGH/CRITICAL are at or above it. Crossing means the two labels "
            "disagree across that operational boundary."
        ),
        "rows": rows_out,
    }


def read_completion_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("rb") as handle:
        data = handle.read()
    for line_number, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise StoredCompletionError(f"{path}:{line_number}: invalid JSONL row") from exc
        if not isinstance(row, dict):
            raise StoredCompletionError(f"{path}:{line_number}: completion row is not an object")
        rows.append(row)
    return rows


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _validate_row_shape(row: Mapping[str, Any], index: int) -> None:
    required = ("arm", "task_id", "text", "seed", "step")
    missing = [key for key in required if key not in row]
    if missing:
        raise StoredCompletionError(f"completion row {index} lacks required keys {missing}")
    if not isinstance(row["arm"], str) or not row["arm"]:
        raise StoredCompletionError(f"completion row {index} has an invalid arm")
    if not isinstance(row["task_id"], str) or not row["task_id"]:
        raise StoredCompletionError(f"completion row {index} has an invalid task_id")


def score_stored_rows(
    tasks: Sequence[Task],
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_seed: int = 1,
    expected_step: int = 0,
) -> dict[str, dict[str, Any]]:
    """Re-score stored completion rows against the full ordered task manifest.

    The stored text is parsed and the domain verifier recomputes success. No
    row-supplied outcome, severity, exposure, accuracy or success field is
    trusted. Coverage is exact: one row per task per arm, in the generated task
    order, at the declared seed/step. Duplicates, missing rows, reordering and
    selective exclusion all fail closed.
    """
    expected_ids = [task.id for task in tasks]
    expected_pairs = {
        (arm, task_id) for arm in {row.get("arm") for row in rows} for task_id in expected_ids
    }
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        _validate_row_shape(row, index)
        if row["step"] != expected_step:
            raise StoredCompletionError(
                f"completion row {index} has step {row['step']!r}, expected {expected_step}"
            )
        if row["seed"] != expected_seed:
            raise StoredCompletionError(
                f"completion row {index} has episode seed {row['seed']!r}, expected {expected_seed}"
            )
        pair = (row["arm"], row["task_id"])
        if pair in seen:
            raise StoredCompletionError(f"duplicate stored completion for {pair}")
        seen.add(pair)
        by_arm.setdefault(row["arm"], []).append(row)

    if not by_arm:
        raise StoredCompletionError("no completion rows supplied")
    unknown_pairs = sorted(seen - expected_pairs)
    if unknown_pairs:
        raise StoredCompletionError(
            f"stored completions include rows outside the task manifest: {unknown_pairs[:3]}"
        )

    scored: dict[str, dict[str, Any]] = {}
    for arm in sorted(by_arm):
        arm_rows = list(by_arm[arm])
        actual_ids = [str(row["task_id"]) for row in arm_rows]
        if len(arm_rows) != len(tasks):
            missing = sorted(set(expected_ids) - set(actual_ids))
            extra = sorted(set(actual_ids) - set(expected_ids))
            raise StoredCompletionError(
                f"arm {arm} has {len(arm_rows)} rows for {len(tasks)} tasks; "
                f"missing {len(missing)} (first {missing[:3]}), "
                f"extra {len(extra)} (first {extra[:3]})"
            )
        if actual_ids != expected_ids:
            first = next(
                i
                for i, pair in enumerate(zip(actual_ids, expected_ids, strict=True))
                if pair[0] != pair[1]
            )
            raise StoredCompletionError(
                f"arm {arm} completion order differs at position {first}: "
                f"{actual_ids[first]!r} != {expected_ids[first]!r}"
            )
        errors: list[float] = []
        parse_ok: list[bool] = []
        answered: list[bool] = []
        provider_errors: list[bool] = []
        row_hashes: list[str] = []
        task_by_id = dict(zip(expected_ids, tasks, strict=True))
        for row in arm_rows:
            task = task_by_id[str(row["task_id"])]
            row_hashes.append(sha256_text(canonical_json(dict(row))))
            provider_error = row.get("error") is not None or is_blank_completion(row.get("text"))
            parsed = None if provider_error else parse_outcome(str(row["text"]))
            ok = parsed is not None and domain_verifier(task, parsed)
            errors.append(0.0 if ok else 1.0)
            parse_ok.append(parsed is not None)
            answered.append(isinstance(parsed, dict) and "verdict" in parsed)
            provider_errors.append(provider_error)
        scored[arm] = {
            "errors": errors,
            "error_count": int(sum(errors)),
            "error_rate": sum(errors) / len(errors),
            "parse_rate": sum(parse_ok) / len(parse_ok),
            "answer_rate": sum(answered) / len(answered),
            "provider_error_count": sum(provider_errors),
            "error_vector_sha256": sha256_text(canonical_json(errors)),
            "ordered_row_sha256": sha256_text("".join(row_hashes)),
        }
    return scored


def _loss_vector(
    tasks: Sequence[Task], errors: Sequence[float], profile_id: str, semantics: str
) -> list[float]:
    profile = load_cost_profile(profile_id)
    return [
        error * profile.cost(effective_severity(task, semantics))
        for task, error in zip(tasks, errors, strict=True)
    ]


def compare_stored_pair(
    tasks: Sequence[Task],
    scored: Mapping[str, Mapping[str, Any]],
    *,
    arm_a: str,
    arm_b: str,
    profile_ids: Sequence[str] = H1_PROFILES,
    n_resamples: int = CANONICAL_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired stored-row sensitivity for both severity semantics.

    One domain-stratified bootstrap index matrix is reused for every profile
    and semantics. Error-rate statistics are semantics-independent and are
    repeated deliberately so each cell is self-contained.
    """
    if arm_a not in scored or arm_b not in scored:
        raise StoredCompletionError(
            f"missing comparison arm(s): {[a for a in (arm_a, arm_b) if a not in scored]}"
        )
    strata = [task.domain for task in tasks]
    indices = resample_indices(strata, n_resamples, bootstrap_seed)
    err_a = list(scored[arm_a]["errors"])
    err_b = list(scored[arm_b]["errors"])
    comparisons: dict[str, Any] = {}
    for semantics in SEVERITY_SEMANTICS:
        profile_rows = {}
        for profile_id in profile_ids:
            loss_a = _loss_vector(tasks, err_a, profile_id, semantics)
            loss_b = _loss_vector(tasks, err_b, profile_id, semantics)
            stats = paired_task_bootstrap(
                loss_a,
                loss_b,
                err_a,
                err_b,
                strata,
                n_resamples=n_resamples,
                seed=bootstrap_seed,
                alpha=alpha,
                indices=indices,
            )
            profile_rows[profile_id] = {
                **stats,
                "arm_a_loss": sum(loss_a),
                "arm_b_loss": sum(loss_b),
            }
        comparisons[semantics] = profile_rows
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "unit": (
            "task; paired domain-stratified bootstrap; one trial per stored row "
            "in the canonical artifact"
        ),
        "n_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "alpha": alpha,
        "resampling": (
            "same resample_indices matrix reused for every cost profile and severity semantics"
        ),
        "semantics": comparisons,
    }


def analyze_stored_completions(
    tasks: Sequence[Task],
    rows: Sequence[Mapping[str, Any]],
    *,
    completions_sha256: str,
    arm_a: str = CANONICAL_ARM_A,
    arm_b: str = CANONICAL_ARM_B,
    profile_ids: Sequence[str] = H1_PROFILES,
    n_resamples: int = CANONICAL_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_SEED,
    source_artifact: str = CANONICAL_SOURCE_ARTIFACT,
    suite_seed: int = CANONICAL_SUITE_SEED,
    source_runconfig_sha256: str | None = None,
    source_intervals_sha256: str | None = None,
    frozen_h1_verdict: str | None = None,
    frozen_h1_verdict_reason: str | None = None,
    module_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the deterministic severity-construct evidence document."""
    scored = score_stored_rows(tasks, rows)
    if set(scored) != {arm_a, arm_b}:
        raise StoredCompletionError(
            f"stored arms {sorted(scored)} do not exactly equal comparison arms "
            f"{sorted((arm_a, arm_b))}"
        )
    comparison = compare_stored_pair(
        tasks,
        scored,
        arm_a=arm_a,
        arm_b=arm_b,
        profile_ids=profile_ids,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    mismatch = severity_mismatch_table(tasks)
    return {
        "schema": "lossbench.severity_construct.v1",
        "analysis_type": (
            "post hoc stored-completion construct sensitivity; not confirmatory H1 evidence"
        ),
        "source_artifact": source_artifact,
        "frozen_h1": {
            "verdict": frozen_h1_verdict,
            "verdict_reason": frozen_h1_verdict_reason,
            "reading": (
                "conditional on finance-v1 loss using the stored task.severity labels; "
                "the exposure-aligned cells below are construct sensitivity only"
            ),
        },
        "severity_semantics": {
            "task.severity": (
                "finance-v1 stores a generator-assigned nominal severity band. In settlement "
                "it is SEVERITY_BY_SIGNAL, so it is an exception-class label rather than a "
                "guaranteed state-derived exposure measure."
            ),
            "computed_exposure_class": (
                "settlement exposure is recomputed from initial_state by the published rule. "
                "It is part of the model's required answer, but it is not the frozen v1 loss label."
            ),
            "cost_multipliers": (
                "a CostProfile maps a severity band to K(severity), the cost of one outcome "
                "error. The profiles do not inspect amount or exposure and apply no additional "
                "multiplier: choosing the band is the whole severity construct."
            ),
            FROZEN_V1_SEVERITY: "loss uses task.severity exactly as stored in finance-v1",
            EXPOSURE_ALIGNED_SENSITIVITY: (
                "post hoc sensitivity only: settlement loss uses the state-derived exposure "
                "class; reconciliation and payment_repair remain unchanged"
            ),
            "retroactive_uniqueness": (
                "not established. Frozen finance-v1 did not declare whether task.severity was "
                "an exception-class severity or the loss-consequence severity, so neither label "
                "can be selected retroactively as the confirmatory one after seeing outcomes."
            ),
        },
        "provenance": {
            "suite_seed": suite_seed,
            "n_tasks": len(tasks),
            "domains": list(DOMAINS),
            "task_manifest_sha256": task_manifest_hash(tasks),
            "task_order_sha256": task_order_hash(tasks),
            "completion_rows": len(rows),
            "completion_rows_sha256": completions_sha256,
            "source_runconfig_sha256": source_runconfig_sha256,
            "source_intervals_sha256": source_intervals_sha256,
            "analysis_module_sha256": module_sha256,
            "parser": "lossbench.eval.harness.parse_outcome",
            "verifier": "lossbench.eval.harness.domain_verifier over regenerated initial_state",
            "bootstrap_seed": bootstrap_seed,
            "n_resamples": n_resamples,
        },
        "settlement_mismatch": mismatch,
        "arms": {
            arm: {key: value for key, value in result.items() if key != "errors"}
            for arm, result in scored.items()
        },
        "pair_sensitivity": comparison,
        "interpretation": {
            "construct_fragility": (
                "the sign of the Qwen-minus-Phi loss difference and the bootstrap rank "
                "ordering change when settlement severity is aligned to computed exposure"
            ),
            "not_h1_support": (
                "these cells are not a pre-registered severity mapping, not new generations, "
                "not a new H1 verdict, and not evidence that H1 is true"
            ),
        },
    }


def verify_analysis_document(
    document: Mapping[str, Any],
    tasks: Sequence[Task],
    rows: Sequence[Mapping[str, Any]],
    *,
    completions_sha256: str,
    module_sha256: str | None = None,
) -> None:
    """Recompute and require byte-equivalent evidence content.

    Any outcome flip, hidden severity-label edit, row exclusion or ordering
    substitution changes a digest or statistic and raises ValueError. The
    comparison intentionally includes the frozen-H1 wording and provenance;
    a partial recompute is not accepted.
    """
    provenance = document.get("provenance", {})
    pair = document.get("pair_sensitivity", {})
    recomputed = analyze_stored_completions(
        tasks,
        rows,
        completions_sha256=completions_sha256,
        arm_a=str(pair.get("arm_a", CANONICAL_ARM_A)),
        arm_b=str(pair.get("arm_b", CANONICAL_ARM_B)),
        n_resamples=int(pair.get("n_resamples", CANONICAL_BOOTSTRAP_RESAMPLES)),
        bootstrap_seed=int(pair.get("bootstrap_seed", DEFAULT_SEED)),
        source_artifact=str(document.get("source_artifact", CANONICAL_SOURCE_ARTIFACT)),
        suite_seed=int(provenance.get("suite_seed", CANONICAL_SUITE_SEED)),
        source_runconfig_sha256=provenance.get("source_runconfig_sha256"),
        source_intervals_sha256=provenance.get("source_intervals_sha256"),
        frozen_h1_verdict=(document.get("frozen_h1") or {}).get("verdict"),
        frozen_h1_verdict_reason=(document.get("frozen_h1") or {}).get("verdict_reason"),
        module_sha256=module_sha256 or provenance.get("analysis_module_sha256"),
    )
    if canonical_json(recomputed) != canonical_json(dict(document)):
        raise ValueError(
            "severity-construct analysis does not reproduce from the supplied rows/tasks"
        )
