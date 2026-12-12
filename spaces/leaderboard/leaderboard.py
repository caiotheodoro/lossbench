"""LossBench P3.1 leaderboard: pure logic for the Hugging Face Gradio Space.

The Space consumes a leaderboard JSON — a static artifact, no live database —
and renders a severity-weighted leaderboard with cost-sensitivity crossovers
and honest limits.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lossbench.economic import finite_nonnegative
from lossbench.metrics.contract import (
    HEADLINE_LOSS_METRIC,
    RAW_SUM_FIELD,
    validate_metric_contract_metadata,
    validate_same_sample_row,
)
from lossbench.report.templates import md_table
from lossbench.run.pricing import TOKEN_COST_SCHEMA, price_source_fields_valid
from lossbench.run.regimes import (
    REGIME_STAMP_KEYS,
    oracle_free_run_metadata,
    regime_values_match,
    reject_nested_regime_keys,
)
from lossbench.util.strict_json import strict_json_loads


@dataclass(frozen=True)
class LeaderboardRow:
    """One model's row on the severity-weighted leaderboard."""

    model_id: str
    severity_weighted_loss: float
    pass_k: float | None = None
    ece: float | None = None
    escalated: float | None = None
    mean_token_cost_usd_per_task: float | None = None
    loss_is_mean_per_trial: bool = False
    token_cost_status: str = "not_reported"
    regime_label: str = "legacy under-stamped"
    pass1_label: str = "not a newly stamped measurement"


def _load_json_document(path: str | Path) -> Any:
    """Load one JSON document while rejecting non-standard numeric constants."""
    return strict_json_loads(Path(path).read_text(encoding="utf-8"))


def _opt_number(value: Any, what: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be numeric, got {value!r}") from exc


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _regime_labels(doc: dict) -> tuple[str, str]:
    """Validate exact regime stamps shared by a document and every row.

    Pre-regime artifacts have no stamp at all and load only under the explicit
    legacy under-stamped label. A partially stamped, mismatched, boolean/float
    typed, retry-assisted, oracle-feedback, or explicitly legacy regime fails
    closed rather than entering a headline-facing consumer.
    """

    identity_keys = [key for key in REGIME_STAMP_KEYS if key != "max_steps"]
    if not any(key in doc for key in identity_keys):
        row_items = list(doc.get("models", []))
        floor_items = doc.get("floors")
        if isinstance(floor_items, list):
            row_items.extend(floor_items)
        if any(
            isinstance(row, dict) and any(key in row for key in identity_keys)
            for row in row_items
        ):
            raise ValueError(
                "leaderboard rows carry regime provenance that the under-stamped "
                "document does not"
            )
        return "legacy under-stamped", "not a newly stamped measurement"
    missing = sorted(set(REGIME_STAMP_KEYS) - set(doc))
    if missing:
        raise ValueError(
            "leaderboard has partial regime provenance; missing " + ", ".join(missing)
        )
    expected = oracle_free_run_metadata(1)
    if not regime_values_match(doc, expected):
        raise ValueError(
            "leaderboard regime provenance is not exact oracle-free single-shot metadata"
        )
    if doc.get("metric_mode") not in (None, "single_shot"):
        raise ValueError(
            "leaderboard metric_mode does not match the stamped single_shot regime"
        )
    rows = list(doc.get("models", []))
    floors = doc.get("floors")
    if isinstance(floors, list):
        rows.extend(floors)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        row_missing = sorted(set(REGIME_STAMP_KEYS) - set(row))
        if row_missing:
            raise ValueError(
                f"leaderboard row {index} has incomplete regime provenance; missing "
                + ", ".join(row_missing)
            )
        if not regime_values_match(row, expected):
            raise ValueError(
                f"leaderboard row {index} regime provenance does not match the document"
            )
    return "oracle-free single-shot", "pass@1/headline eligible"


def _reject_nested_regime_provenance(doc: dict) -> None:
    """Reject ambiguous provenance-looking keys below the flat schema."""

    shell = {key: value for key, value in doc.items() if key not in {"models", "floors"}}
    reject_nested_regime_keys(shell, "leaderboard document")
    rows = list(doc.get("models", []))
    floors = doc.get("floors")
    if isinstance(floors, list):
        rows.extend(floors)
    for index, row in enumerate(rows):
        if isinstance(row, dict):
            reject_nested_regime_keys(row, f"leaderboard row {index}")


def load_leaderboard(path: str | Path) -> list[LeaderboardRow]:
    """Parse a leaderboard JSON: {"models": [...]} sorted by loss ascending.

    Each model entry carries model_id and the severity-weighted loss (both
    required) plus the optional pass_k, ece, escalated, and endpoint token-cost
    field (``mean_token_cost_usd_per_task`` in new artifacts); absent optional
    fields become None. Immutable legacy ``total_cost`` fields are deliberately
    not copied into token cost: they are unnormalized legacy accounting without
    the required source/date provenance, so consumers mark cost unavailable
    rather than display a misleading zero. The loss key is
    ``severity_weighted_loss_mean_per_trial`` for metric-version-2 same-sample
    artifacts, falling back to the compatibility ``severity_weighted_loss``
    key emitted by ``scripts/full_run.py`` and then the legacy ``loss`` alias.
    New-schema token costs are rendered only when every row carries the field
    and the document carries schema-declared offline rate or unmetered-endpoint
    provenance. A numeric token cost must be an actual finite nonnegative JSON
    number; booleans, strings, negative values, NaN, and infinity fail closed.
    Python's non-standard JSON NaN/Infinity extensions are rejected during
    parsing rather than coerced. Raises ValueError on missing model_id, loss,
    mixed cost coverage, malformed numeric cost, or invalid cost provenance.
    """
    doc = _load_json_document(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), list):
        raise ValueError("leaderboard JSON must contain a 'models' list")
    _reject_nested_regime_provenance(doc)
    version = doc.get("metric_version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version not in (1, 2):
        raise ValueError(f"leaderboard metric_version={version!r} is not supported")
    if version == 1 and "metric_contract" in doc:
        raise ValueError("metric-version-1 historical rows must not carry metric_contract")
    if version == 2 and "metric_contract" not in doc:
        raise ValueError("metric-version-2 leaderboard is missing metric_contract metadata")
    regime_label, pass1_label = _regime_labels(doc)
    metric_v2 = version == 2
    if metric_v2:
        trials = doc.get("trials")
        if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
            raise ValueError(
                "metric-version-2 leaderboard requires a positive integer trials field"
            )
        validate_metric_contract_metadata(doc)
        floors = doc.get("floors", [])
        if not isinstance(floors, list):
            raise ValueError("metric-version-2 leaderboard floors must be a list when present")
        for floor_index, floor_row in enumerate(floors):
            if not isinstance(floor_row, dict):
                raise ValueError("metric-version-2 leaderboard floor rows must be objects")
            validate_same_sample_row(floor_row, floor_index, trials)
    rows: list[LeaderboardRow] = []
    for entry_index, entry in enumerate(doc["models"]):
        if not isinstance(entry, dict):
            raise ValueError("every leaderboard entry must be an object")
        model_id = entry.get("model_id")
        explicit_mean = entry.get(HEADLINE_LOSS_METRIC)
        loss = explicit_mean if explicit_mean is not None else entry.get("severity_weighted_loss")
        if loss is None:
            loss = entry.get("loss")
        if (
            explicit_mean is not None
            and entry.get("severity_weighted_loss") is not None
            and abs(float(explicit_mean) - float(entry["severity_weighted_loss"])) > 1e-8
        ):
            raise ValueError(
                f"model '{model_id}' severity_weighted_loss conflicts with "
                f"{HEADLINE_LOSS_METRIC}"
            )
        if metric_v2 and explicit_mean is None:
            raise ValueError(
                f"missing {HEADLINE_LOSS_METRIC} for metric-version-2 model '{model_id}'"
            )
        if metric_v2 and RAW_SUM_FIELD not in entry:
            raise ValueError(
                f"missing {RAW_SUM_FIELD} provenance for metric-version-2 model '{model_id}'"
            )
        if metric_v2:
            validate_same_sample_row(entry, entry_index, trials)
        if model_id is None:
            raise ValueError("missing model_id")
        if loss is None:
            raise ValueError(
                f"missing severity_weighted_loss for model '{model_id}'"
            )
        if "mean_token_cost_usd_per_task" in entry and "total_cost" in entry:
            raise ValueError(
                f"model '{model_id}' carries both mean_token_cost_usd_per_task and total_cost"
            )
        token_cost = None
        token_cost_status = "not_reported"
        if "mean_token_cost_usd_per_task" in entry:
            token_cost = entry["mean_token_cost_usd_per_task"]
            reporting = doc.get("cost_reporting")
            if not isinstance(reporting, dict) or reporting.get("schema") != TOKEN_COST_SCHEMA:
                raise ValueError(
                    f"model '{model_id}' carries mean_token_cost_usd_per_task without "
                    "the token-cost reporting schema"
                )
            if reporting.get("rates_are_live_verified") is not False:
                raise ValueError("cost_reporting must record rates_are_live_verified: false")
            models = reporting.get("models")
            model_report = models.get(str(model_id), {}) if isinstance(models, dict) else {}
            if not isinstance(model_report, dict) or not model_report:
                raise ValueError(f"model '{model_id}' has no cost-rate provenance entry")
            if token_cost is None:
                unmetered = "not_applicable_unmetered_endpoint_no_token_rate"
                if model_report.get("status") != unmetered:
                    raise ValueError(
                        f"model '{model_id}' null token cost lacks unmetered-endpoint provenance"
                    )
                if (
                    model_report.get("rate_source") is not None
                    or model_report.get("rate_date") is not None
                ):
                    raise ValueError(
                        f"model '{model_id}' unmetered endpoint carries a token rate source/date"
                    )
                token_cost_status = unmetered
            else:
                priced = "priced_from_user_supplied_rate_attestation"
                valid_source = price_source_fields_valid(
                    model_report.get("rate_date"), model_report.get("rate_source")
                )
                if model_report.get("status") != priced or not valid_source:
                    raise ValueError(
                        f"model '{model_id}' numeric token cost lacks valid rate "
                        "source/date provenance"
                    )
                token_cost_status = priced
        elif "total_cost" in entry:
            # Frozen artifacts are immutable evidence, but their legacy total is
            # not a sourced per-token rate and is never a consumer display value.
            token_cost_status = "unavailable_legacy_unsourced_total_cost"
        rows.append(
            LeaderboardRow(
                model_id=str(model_id),
                severity_weighted_loss=_opt_number(loss, "severity_weighted_loss"),
                pass_k=_opt_number(entry.get("pass_k"), "pass_k"),
                ece=_opt_number(entry.get("ece"), "ece"),
                escalated=_opt_number(entry.get("escalated"), "escalated"),
                mean_token_cost_usd_per_task=(
                    None
                    if token_cost is None
                    else finite_nonnegative(
                        token_cost, name="mean_token_cost_usd_per_task"
                    )
                ),
                loss_is_mean_per_trial=metric_v2,
                token_cost_status=token_cost_status,
                regime_label=regime_label,
                pass1_label=pass1_label,
            )
        )
    cost_key_presence = [
        "mean_token_cost_usd_per_task" in entry
        for entry in doc["models"]
        if isinstance(entry, dict)
    ]
    if any(cost_key_presence) and not all(cost_key_presence):
        raise ValueError(
            "leaderboard model rows inconsistently record mean_token_cost_usd_per_task"
        )
    if all(cost_key_presence):
        cost_statuses = {row.token_cost_status for row in rows}
        if (
            "priced_from_user_supplied_rate_attestation" in cost_statuses
            and len(cost_statuses) > 1
        ):
            raise ValueError("leaderboard model rows mix priced and unpriced token-cost bases")
    return sorted(rows, key=lambda row: (row.severity_weighted_loss, row.model_id))


def render_table(rows: Sequence[LeaderboardRow]) -> str:
    """Render rows as a markdown table; '-' for missing optional fields.

    This pure renderer is not the schema/provenance validation boundary.
    Artifact consumers must pass rows produced by ``load_leaderboard``; that
    loader is the sole boundary that validates strict JSON, finite nonnegative
    numeric token costs, complete coverage, and cost provenance. Directly
    constructed ``LeaderboardRow`` objects are unvalidated renderer input used
    by renderer tests only, and rendering them is not schema validation.

    For rows already produced by the loader, the token-cost column exists only
    when at least one row carries a validated sourced numeric endpoint price.
    Legacy or absent cost data suppresses the column rather than rendering
    unavailable prices as zero.
    """
    loss_header = (
        "Mean loss/trial"
        if rows and all(row.loss_is_mean_per_trial for row in rows)
        else "Loss"
    )
    include_cost = any(row.mean_token_cost_usd_per_task is not None for row in rows)
    header = (
        "Model", loss_header, "pass^k", "ECE", "Escalated",
        "Regime", "pass@1 status",
    )
    if include_cost:
        header += ("Mean token cost/task",)
    body = tuple(
        (
            row.model_id,
            f"{row.severity_weighted_loss:.4f}",
            _fmt(row.pass_k),
            _fmt(row.ece),
            f"{row.escalated:.0f}" if row.escalated is not None else "-",
            row.regime_label,
            row.pass1_label,
            *(
                (_fmt(row.mean_token_cost_usd_per_task),)
                if include_cost
                else ()
            ),
        )
        for row in rows
    )
    table = md_table(header, body)
    statuses = {row.token_cost_status for row in rows}
    if include_cost:
        note = (
            "Mean token cost/task is direct endpoint API spend normalized per "
            "task, not operational loss or local-compute cost."
        )
    elif "unavailable_legacy_unsourced_total_cost" in statuses:
        note = (
            "Token cost is not reported: immutable legacy total_cost accounting "
            "lacks complete sourced per-model rate provenance, is not normalized "
            "per task, and is suppressed rather than displayed as zero or free."
        )
    elif "not_applicable_unmetered_endpoint_no_token_rate" in statuses:
        note = (
            "Token cost is not reported: the endpoint was declared unmetered, "
            "so no metered token price applies; N/A is not zero economic compute cost."
        )
    else:
        note = "Token cost is not reported: no complete schema-backed sourced rates are present."
    return table + "\n\n" + note + "\n"


def crossover_summary(sensitivities: dict[str, list[dict[str, float]]] | None) -> str:
    """Summarize cost-sensitivity ranking flips from a frontier report.

    Crossing detection mirrors ranking_stability: for each pair of models, the
    first ratio at which their loss ranking swaps relative to the first ratio.
    Emits one "rankings flip at ratio X between A and B" line per pair, or
    "no crossovers" when none exist; "no sensitivities" when input is None.
    """
    if sensitivities is None:
        return "no sensitivities"
    loss_at: dict[str, dict[float, float]] = {}
    for model_id, points in sensitivities.items():
        loss_at[model_id] = {point["ratio"]: point["loss"] for point in points}
    if not loss_at:
        return "no crossovers"
    common_ratios = sorted(set.intersection(*(set(points) for points in loss_at.values())))
    if not common_ratios:
        return "no crossovers"
    rankings = {
        ratio: sorted(loss_at, key=lambda model_id: (loss_at[model_id][ratio], model_id))
        for ratio in common_ratios
    }
    lines: list[str] = []
    model_ids = sorted(loss_at)
    for i, a in enumerate(model_ids):
        for b in model_ids[i + 1 :]:
            order_at_first = (
                rankings[common_ratios[0]].index(a) < rankings[common_ratios[0]].index(b)
            )
            for ratio in common_ratios:
                order_now = rankings[ratio].index(a) < rankings[ratio].index(b)
                if order_now != order_at_first:
                    lines.append(f"rankings flip at ratio {ratio:g} between {a} and {b}")
                    break
    return "\n".join(lines) if lines else "no crossovers"


def load_banner(path: str | Path) -> str | None:
    """Return the leaderboard JSON's ``banner`` string, or None if absent.

    A banner marks data that is not a real benchmark result — a synthetic demo
    fixture or stub pipeline smoke output. The UI renders it as a loud, visible
    warning; it is never a silent fallback.
    """
    doc = _load_json_document(path)
    banner = doc.get("banner")
    return str(banner) if banner else None


def _load_extras(path: str | Path) -> tuple[dict[str, list[dict[str, float]]] | None, list[str]]:
    """Read optional sensitivities and honest_limits from a leaderboard JSON."""
    doc = _load_json_document(path)
    sensitivities = doc.get("sensitivities")
    honest_limits = doc.get("honest_limits")
    if not isinstance(honest_limits, list):
        honest_limits = []
    return sensitivities, list(honest_limits)


def _format_honest_limits(limits: Sequence[str]) -> str:
    """Render honest limits as a markdown bullet list, or a placeholder."""
    if not limits:
        return "_No honest limits recorded for this run._"
    return "## Honest Limits\n\n" + "\n".join(f"- {item}" for item in limits)
