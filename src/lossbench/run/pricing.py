"""Pricing and real-run admission checks for benchmark runs."""

from collections.abc import Sequence

from lossbench.economic import finite_nonnegative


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
        prices[model.strip()] = (price_in, price_out)
    return prices


def _validated_price_pairs(
    prices: dict[str, tuple[float, float]],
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


def real_run_refusals(
    model_ids: Sequence[str],
    models_given: bool,
    prices: dict[str, tuple[float, float]],
    max_cost: float,
    unmetered: bool,
    base_url: str | None,
) -> list[str]:
    """Reasons a real-inference run must not start. Empty means go.

    Checked before the first call. The failure this exists for: a model id
    with no price was charged at 0.0, so --max-cost never fired and the run
    reported a spend of $0. Infinite prices and infinite/negative/NaN caps
    are refusals for the same reason: they make the ceiling arithmetic
    meaningless rather than merely imprecise.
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

    ceiling: float | None
    try:
        ceiling = finite_nonnegative(max_cost, name="--max-cost")
    except (TypeError, ValueError):
        ceiling = None
        refusals.append("--max-cost must be a finite nonnegative number of USD")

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
                "Use --unmetered for an endpoint that costs nothing"
            )
    elif ceiling == 0.0 and not unmetered:
        refusals.append(
            "a real run needs a spend ceiling: set --max-cost with a --price "
            "for every model, or pass --unmetered for a free endpoint"
        )
    return refusals


__all__ = ["parse_prices", "real_run_refusals"]
