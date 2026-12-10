"""Pricing, rate provenance, and real-run admission checks for benchmark runs."""

from collections.abc import Mapping, Sequence
from datetime import date

from lossbench.economic import finite_nonnegative

TOKEN_COST_SCHEMA = "lossbench-token-cost-reporting-v1"


def parse_prices(specs: Sequence[str]) -> dict[str, tuple[float, float]]:
    """``MODEL=IN,OUT`` in USD per 1,000,000 tokens -> {model: (in, out)}.

    Per million because that is the unit providers publish. The in-repo
    registry (runners/baselines.py) is not consulted: its figures are
    unverified placeholders for placeholder model names. Prices are finite
    non-negative numbers; positive infinity is not a price, and NaN is not a
    zero.
    """
    prices: dict[str, tuple[float, float]] = {}
    for spec in specs:
        model, sep, rest = spec.partition("=")
        parts = rest.split(",")
        try:
            if not sep or not model.strip() or len(parts) != 2:
                raise ValueError
            price_in, price_out = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(
                f"--price {spec!r}: expected MODEL=IN,OUT in USD per 1M tokens"
            ) from None
        try:
            price_in = finite_nonnegative(price_in, name=f"--price {spec!r} prompt price")
            price_out = finite_nonnegative(
                price_out, name=f"--price {spec!r} completion price"
            )
        except ValueError:
            raise ValueError(
                f"--price {spec!r}: prices must be finite non-negative numbers"
            ) from None
        model = model.strip()
        if model in prices:
            raise ValueError(f"--price given twice for model {model!r}")
        prices[model] = (price_in, price_out)
    return prices


def _source_has_control_chars(source: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in source)


def price_source_fields_valid(rate_date: object, source: object) -> bool:
    """Whether source/date metadata is a complete offline rate attestation."""
    if not isinstance(rate_date, str) or not isinstance(source, str):
        return False
    try:
        parsed = date.fromisoformat(rate_date)
    except ValueError:
        return False
    return (
        rate_date == parsed.isoformat()
        and parsed <= date.today()
        and bool(source.strip())
        and not _source_has_control_chars(source)
    )


def parse_price_sources(specs: Sequence[str]) -> dict[str, dict[str, str]]:
    """Parse ``MODEL=YYYY-MM-DD=source locator`` rate provenance.

    LossBench does not call a live pricing API. The source string is the
    caller's explicit attestation of where the rate came from (for example a
    rate-card URL, a saved rate-card document, or a test fixture), and the
    date is ISO-8601. Validation is deliberately offline and syntactic: it
    makes an unattributed rate incomplete, never a verified current price.
    """
    sources: dict[str, dict[str, str]] = {}
    for spec in specs:
        model, sep, rest = spec.partition("=")
        rate_date, sep2, source = rest.partition("=")
        try:
            parsed_date = date.fromisoformat(rate_date)
        except ValueError:
            parsed_date = None
        if (
            not sep
            or not sep2
            or not model.strip()
            or parsed_date is None
            or rate_date != parsed_date.isoformat()
            or not price_source_fields_valid(rate_date, source)
        ):
            raise ValueError(
                f"--price-source {spec!r}: expected "
                "MODEL=YYYY-MM-DD=source locator, with a non-future ISO date "
                "and a single-line nonempty source"
            )
        model = model.strip()
        if model in sources:
            raise ValueError(f"--price-source given twice for model {model!r}")
        sources[model] = {"date": rate_date, "source": source.strip()}
    return sources


def _validated_price_pairs(
    prices: Mapping[str, tuple[float, float]],
) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """Validate prices that reached admission directly rather than via the CLI.

    ``real_run_refusals`` is itself an ingress boundary: tests and embedders
    can call it with a mapping that never passed through ``parse_prices``.
    Invalid pairs are reported as refusals instead of being compared or used.
    """
    valid: dict[str, tuple[float, float]] = {}
    invalid: list[str] = []
    for model, pair in prices.items():
        try:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError
            price_in = finite_nonnegative(pair[0], name=f"prompt price for {model!r}")
            price_out = finite_nonnegative(pair[1], name=f"completion price for {model!r}")
        except (TypeError, ValueError):
            invalid.append(model)
        else:
            valid[model] = (price_in, price_out)
    return valid, invalid


def _validated_price_sources(
    price_sources: Mapping[str, Mapping[str, str]] | None,
) -> tuple[dict[str, Mapping[str, str]], list[str]]:
    """Validate source mappings that bypassed ``parse_price_sources``."""
    valid: dict[str, Mapping[str, str]] = {}
    invalid: list[str] = []
    for model, source in (price_sources or {}).items():
        try:
            if not isinstance(source, Mapping):
                raise ValueError
            rate_date = source["date"]
            locator = source["source"]
            if not isinstance(rate_date, str) or not isinstance(locator, str):
                raise ValueError
            if not price_source_fields_valid(rate_date, locator):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            invalid.append(model)
        else:
            valid[model] = {"date": rate_date, "source": locator.strip()}
    return valid, invalid


def missing_price_sources(
    prices: Mapping[str, tuple[float, float]],
    price_sources: Mapping[str, Mapping[str, str]] | None,
) -> list[str]:
    """Priced models whose rate has no source/date attestation."""
    sources = price_sources or {}
    return sorted(model for model in prices if model not in sources)


def real_run_refusals(
    model_ids: Sequence[str],
    models_given: bool,
    prices: dict[str, tuple[float, float]],
    max_cost: float,
    unmetered: bool,
    base_url: str | None,
    price_sources: Mapping[str, Mapping[str, str]] | None = None,
) -> list[str]:
    """Reasons a real-inference run must not start. Empty means go.

    Checked before the first call. The failure this exists for: a model id
    with no price was charged at 0.0, so --max-cost never fired and the run
    reported a spend of $0. Infinite prices and infinite/negative/NaN caps
    are refusals for the same reason: they make the ceiling arithmetic
    meaningless rather than merely imprecise. A numeric price without a
    source/date is also incomplete: no silent or unattributed rate is a
    sourced price.
    """
    refusals = []
    if not models_given:
        refusals.append(
            "a real run must name its models with --models; the default ids "
            "are placeholders that no provider serves"
        )
    if not base_url:
        refusals.append(
            "a real run must name its endpoint (--base-url or "
            "LOSSBENCH_BASE_URL) so it can be recorded"
        )

    valid_prices, invalid_price_models = _validated_price_pairs(prices)
    if invalid_price_models:
        refusals.append(
            "--price values must be finite nonnegative numbers for models: "
            f"{sorted(invalid_price_models)}"
        )

    valid_sources, invalid_source_models = _validated_price_sources(price_sources)
    if invalid_source_models:
        refusals.append(
            "--price-source values must be ISO non-future dates and nonempty "
            f"source locators for models: {sorted(invalid_source_models)}"
        )
    missing_sources = missing_price_sources(valid_prices, valid_sources)
    if missing_sources:
        refusals.append(
            "--price requires a matching --price-source MODEL=YYYY-MM-DD=source "
            f"for models: {missing_sources}"
        )
    stray_sources = sorted(set(valid_sources) - set(valid_prices))
    if stray_sources:
        refusals.append(
            f"--price-source given without a valid --price for models: {stray_sources}"
        )

    ceiling: float | None
    try:
        ceiling = finite_nonnegative(max_cost, name="--max-cost")
    except (TypeError, ValueError):
        ceiling = None
        refusals.append("--max-cost must be a finite nonnegative number of USD")

    if unmetered and valid_prices:
        refusals.append(
            "--unmetered and --price are mutually exclusive: an endpoint either "
            "has no metered token rate or is metered at sourced rates, never both"
        )

    unpriced = [m for m in model_ids if m not in valid_prices]
    stray = sorted(set(valid_prices) - set(model_ids))
    if stray:
        refusals.append(f"--price given for models that are not in the run: {stray}")

    if ceiling is not None and ceiling > 0.0:
        if unmetered:
            refusals.append("--unmetered and --max-cost are mutually exclusive")
        if unpriced:
            refusals.append(
                f"--max-cost is set but these models have no --price: {unpriced}. "
                "An unpriced model is charged 0, so the ceiling would never fire"
            )
        zero = [m for m in model_ids if m in valid_prices and valid_prices[m] == (0.0, 0.0)]
        if zero:
            refusals.append(
                f"--max-cost is set but these models are priced at 0: {zero}. "
                "Use --unmetered only when no metered token rate applies"
            )
    elif ceiling == 0.0 and not unmetered:
        refusals.append(
            "a real run needs a spend ceiling: set --max-cost with a --price "
            "for every model, or pass --unmetered when no metered token rate applies"
        )
    return refusals


def endpoint_cost_reporting(
    model_ids: Sequence[str],
    prices: Mapping[str, tuple[float, float]],
    price_sources: Mapping[str, Mapping[str, str]],
    unmetered: bool,
) -> dict:
    """Explicit token-cost semantics and per-model rate provenance.

    ``mean_token_cost_usd_per_task`` is mean direct endpoint token spend per
    generated task under the run's evaluation protocol. It is neither
    the benchmark's severity-weighted operational loss nor the economic cost
    of local compute. For an explicitly unmetered endpoint no metered token rate
    applies, so publication is null/N-A rather than a misleading zero;
    local-compute cost remains not measured unless separately sourced rates
    are introduced under a future decision.
    """
    models = {}
    for model in model_ids:
        if unmetered:
            models[model] = {
                "status": "not_applicable_unmetered_endpoint_no_token_rate",
                "rate_source": None,
                "rate_date": None,
            }
        else:
            source = dict(price_sources[model])
            models[model] = {
                "status": "priced_from_user_supplied_rate_attestation",
                "rate_source": source["source"],
                "rate_date": source["date"],
            }
    return {
        "schema": TOKEN_COST_SCHEMA,
        "cost_field": "mean_token_cost_usd_per_task",
        "meaning": (
            "mean direct endpoint token spend per generated task under the "
            "run's evaluation protocol; not severity-weighted "
            "operational loss and not the economic cost of local compute"
        ),
        "basis": "unmetered_endpoint" if unmetered else "user_supplied_rates",
        "null_cost_meaning": (
            "not applicable: no metered token price applies to the declared "
            "unmetered endpoint, and local economic compute cost is not measured"
            if unmetered
            else None
        ),
        "rates_are_live_verified": False,
        "rate_verification_note": (
            "offline validation records the caller's source/date attestation; "
            "it does not fetch or verify a live price sheet"
        ),
        "local_compute_cost_usd": None,
        "local_compute_cost_status": (
            "not_measured_no_sourced_local_compute_rate"
            if unmetered
            else "not_applicable_metered_endpoint_token_rate"
        ),
        "models": models,
    }


def emit_token_cost_row(row: dict, cost_reporting: Mapping, n_tasks: int) -> dict:
    """Return a leaderboard row with unambiguous endpoint-token-cost naming.

    An explicitly unmetered endpoint has no applicable token rate. Its row
    emits null/N-A rather than a zero that could be mistaken for a sourced
    price or for zero economic compute cost. Priced rows are normalized as
    mean spend per generated task under the run's evaluation protocol,
    never as an unnormalized run total that grows mechanically with suite size.
    """
    if not isinstance(n_tasks, int) or n_tasks < 1:
        raise ValueError("n_tasks must be a positive integer")
    emitted = dict(row)
    token_cost = emitted.pop("total_cost") / n_tasks
    model_report = cost_reporting.get("models", {}).get(row["model_id"], {})
    if model_report.get("status") == "not_applicable_unmetered_endpoint_no_token_rate":
        token_cost = None
    emitted["mean_token_cost_usd_per_task"] = token_cost
    return emitted


def validate_token_cost_rows(
    rows: Sequence[dict],
    model_ids: Sequence[str],
    cost_reporting: Mapping,
    *,
    require_all_models: bool = True,
) -> None:
    """Fail before leaderboard emission if token-cost coverage is incomplete.

    This is deliberately independent of CLI admission: an embedder that
    bypassed argument parsing cannot turn a missing price into a silent zero
    merely because a runner already produced numeric accounting fields. A
    budget-aborted partial artifact may contain fewer rows than declared
    models, but every emitted row still needs its own provenance plus either
    a finite nonnegative priced token-cost measurement or the schema-declared
    unmetered null/N-A.
    """
    errors = []
    if cost_reporting.get("schema") != TOKEN_COST_SCHEMA:
        errors.append("cost_reporting schema is absent or unsupported")
    if cost_reporting.get("rates_are_live_verified") is not False:
        errors.append(
            "cost_reporting must explicitly record rates_are_live_verified as false"
        )
    row_models = [row["model_id"] for row in rows]
    if require_all_models and sorted(row_models) != sorted(model_ids):
        errors.append("model leaderboard rows do not exactly cover the declared models")
    if len(set(row_models)) != len(row_models) or any(
        m not in model_ids for m in row_models
    ):
        errors.append("model leaderboard rows are not a unique subset of the declared models")
    for row in rows:
        model = row.get("model_id", "<missing>")
        if "total_cost" in row:
            errors.append(f"{model}: ambiguous total_cost key must not be emitted")
        if "mean_token_cost_usd_per_task" not in row:
            errors.append(f"{model}: mean_token_cost_usd_per_task is absent")
            continue
        raw_models = cost_reporting.get("models", {})
        model_report = raw_models.get(model) if isinstance(raw_models, dict) else None
        if not isinstance(model_report, dict):
            errors.append(f"{model}: no cost-rate provenance entry")
            continue
        token_cost = row["mean_token_cost_usd_per_task"]
        unmetered_na = (
            model_report.get("status") == "not_applicable_unmetered_endpoint_no_token_rate"
        )
        if unmetered_na:
            if (
                model_report.get("rate_source") is not None
                or model_report.get("rate_date") is not None
            ):
                errors.append(
                    f"{model}: unmetered endpoint must not carry a token rate source/date"
                )
            if token_cost is not None:
                errors.append(
                    f"{model}: unmetered endpoint cost must be null/N-A, not numeric"
                )
        else:
            if model_report.get("status") != "priced_from_user_supplied_rate_attestation":
                errors.append(
                    f"{model}: numeric token cost lacks priced-rate provenance status"
                )
            elif not price_source_fields_valid(
                model_report.get("rate_date"), model_report.get("rate_source")
            ):
                errors.append(f"{model}: token rate lacks a valid source/date attestation")
            try:
                finite_nonnegative(
                    token_cost, name=f"mean_token_cost_usd_per_task for {model!r}"
                )
            except (TypeError, ValueError):
                errors.append(f"{model}: mean_token_cost_usd_per_task is not finite nonnegative")
    if errors:
        raise ValueError("refusing to emit leaderboard token costs: " + "; ".join(errors))


__all__ = [
    "TOKEN_COST_SCHEMA",
    "endpoint_cost_reporting",
    "emit_token_cost_row",
    "missing_price_sources",
    "parse_price_sources",
    "price_source_fields_valid",
    "parse_prices",
    "real_run_refusals",
    "validate_token_cost_rows",
]
