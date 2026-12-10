"""Finite-input boundaries for prices, spend ceilings, and budget accounting."""

from __future__ import annotations

import math

import pytest

from lossbench.run.pricing import parse_price_sources, parse_prices, real_run_refusals
from lossbench.runners.base import POSSIBLE_CHARGE_ATTR, RunnerResult
from lossbench.runners.budget import BudgetedRunner, BudgetTracker


@pytest.mark.parametrize("spec", ["m=inf,1", "m=1,-inf", "m=nan,1", "m=-1,1"])
def test_price_parsing_rejects_nonfinite_or_negative_prices(spec):
    with pytest.raises(ValueError, match="finite non-negative"):
        parse_prices([spec])


def test_price_source_parsing_requires_iso_date_and_source():
    assert parse_price_sources(["m=2026-12-10=test fixture rate card"]) == {
        "m": {"date": "2026-12-10", "source": "test fixture rate card"}
    }
    for bad in (
        "m", "m=2026-12-10", "m=not-a-date=x", "m=2026-12-10=", "=2026-12-10=x",
        "m=2026-12-10=one\ntwo",
    ):
        with pytest.raises(ValueError, match="price-source"):
            parse_price_sources([bad])
    with pytest.raises(ValueError, match="given twice"):
        parse_price_sources(["m=2026-12-10=a", "m=2026-12-10=b"])


def test_price_parsing_accepts_zero_and_finite_positive_prices():
    assert parse_prices(["free=0,0", "paid=0.25,1.5"]) == {
        "free": (0.0, 0.0),
        "paid": (0.25, 1.5),
    }


@pytest.mark.parametrize("cap", [math.inf, -math.inf, math.nan, -0.01])
def test_real_run_admission_rejects_a_nonfinite_or_negative_cap(cap):
    refusals = real_run_refusals(
        ["m"], True, {"m": (1.0, 1.0)}, cap, False, "http://x/v1"
    )
    assert any("--max-cost must be a finite nonnegative number" in r for r in refusals)


@pytest.mark.parametrize(
    "pair",
    [(math.inf, 1.0), (1.0, -math.inf), (math.nan, 1.0), (-0.01, 1.0), (True, 1.0)],
)
def test_real_run_admission_validates_prices_that_bypassed_the_cli_parser(pair):
    refusals = real_run_refusals(
        ["m"], True, {"m": pair}, 1.0, False, "http://x/v1"
    )
    assert any("--price values must be finite nonnegative" in r for r in refusals)


def test_real_run_admission_still_accepts_a_finite_priced_configuration():
    assert real_run_refusals(
        ["m"],
        True,
        {"m": (1.0, 2.0)},
        1.0,
        False,
        "http://x/v1",
        {"m": {"date": "2026-12-10", "source": "test fixture rate card"}},
    ) == []


@pytest.mark.parametrize("ceiling", [math.inf, -math.inf, math.nan, -0.01, True, "1"])
def test_budget_ceiling_must_be_finite_nonnegative_real(ceiling):
    with pytest.raises(ValueError, match="finite nonnegative"):
        BudgetTracker(ceiling)


def test_budget_ceiling_assignment_is_also_an_ingress_boundary():
    tracker = BudgetTracker(1.0)
    with pytest.raises(ValueError, match="finite nonnegative"):
        tracker.ceiling_usd = math.inf


@pytest.mark.parametrize("cost", [math.inf, -math.inf, math.nan, -0.01, True, "0.1"])
def test_budget_charge_rejects_nonfinite_or_negative_costs(cost):
    tracker = BudgetTracker(0.0)
    with pytest.raises(ValueError, match="finite nonnegative"):
        tracker.charge(cost)
    assert tracker.spent == 0.0


def test_budget_upper_bound_rejects_overflowing_cumulative_spend():
    tracker = BudgetTracker(0.0)
    tracker.spent = float.fromhex("0x1.fffffffffffffp+1023")
    with pytest.raises(ValueError, match="remain finite"):
        tracker.charge_upper_bound(float.fromhex("0x1.fffffffffffffp+1023"))


class _ResultRunner:
    name = "result"

    def __init__(self, result: RunnerResult):
        self.result = result

    def decide(self, prompt: str, **params) -> RunnerResult:
        return self.result


@pytest.mark.parametrize("bad", [math.inf, math.nan, -0.01])
def test_budgeted_runner_rejects_a_bad_completion_cost_before_charging(bad):
    tracker = BudgetTracker(0.0)
    result = RunnerResult(text="{}", model_id="m", latency_ms=1.0, cost=bad)
    with pytest.raises(ValueError, match="finite nonnegative"):
        BudgetedRunner(_ResultRunner(result), tracker).decide("p")
    assert tracker.spent == 0.0


@pytest.mark.parametrize("bad", [math.inf, math.nan, -0.01])
def test_budgeted_runner_rejects_a_bad_failed_attempt_charge_before_charging(bad):
    tracker = BudgetTracker(0.0)
    result = RunnerResult(
        text="{}", model_id="m", latency_ms=1.0, cost=0.1, failed_attempt_charge=bad
    )
    with pytest.raises(ValueError, match="finite nonnegative"):
        BudgetedRunner(_ResultRunner(result), tracker).decide("p")
    assert tracker.spent == 0.0


class _FailingRunner:
    name = "failing"

    def __init__(self, possible_charge):
        self.possible_charge = possible_charge

    def decide(self, prompt: str, **params) -> RunnerResult:
        exc = RuntimeError("upstream failed")
        setattr(exc, POSSIBLE_CHARGE_ATTR, self.possible_charge)
        raise exc


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, -0.01, True, "0.1"])
def test_budgeted_runner_fails_closed_on_a_bad_possible_charge(bad):
    tracker = BudgetTracker(0.0)
    with pytest.raises(ValueError, match="non-finite or negative possible charge"):
        BudgetedRunner(_FailingRunner(bad), tracker).decide("p")
    assert tracker.spent == 0.0
    assert tracker.n_possibly_billed_failures == 0
