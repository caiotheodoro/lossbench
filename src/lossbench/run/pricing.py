"""Pricing and real-run admission checks for benchmark runs."""

from collections.abc import Sequence


def parse_prices(specs: Sequence[str]) -> dict[str, tuple[float, float]]:
    """``MODEL=IN,OUT`` in USD per 1,000,000 tokens -> {model: (in, out)}.

    Per million because that is the unit providers publish. The in-repo
    registry (runners/baselines.py) is not consulted: its figures are
    unverified placeholders for placeholder model names.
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
        if not (price_in >= 0.0 and price_out >= 0.0):  # also rejects NaN
            raise ValueError(f"--price {spec!r}: prices must be non-negative numbers")
        prices[model.strip()] = (price_in, price_out)
    return prices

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
    reported a spend of $0.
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
    unpriced = [m for m in model_ids if m not in prices]
    stray = sorted(set(prices) - set(model_ids))
    if stray:
        refusals.append(f"--price given for models that are not in the run: {stray}")
    if max_cost > 0.0:
        if unmetered:
            refusals.append("--unmetered and --max-cost are mutually exclusive")
        if unpriced:
            refusals.append(
                f"--max-cost is set but these models have no --price: {unpriced}. "
                "An unpriced model is charged 0, so the ceiling would never fire"
            )
        zero = [m for m in model_ids if m in prices and prices[m] == (0.0, 0.0)]
        if zero:
            refusals.append(
                f"--max-cost is set but these models are priced at 0: {zero}. "
                "Use --unmetered for an endpoint that costs nothing"
            )
    elif not unmetered:
        refusals.append(
            "a real run needs a spend ceiling: set --max-cost with a --price "
            "for every model, or pass --unmetered for a free endpoint"
        )
    return refusals
