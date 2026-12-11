from pathlib import Path

import yaml

from lossbench.costs.registry import list_cost_profiles, list_usd_profiles, load_usd_profile
from lossbench.costs.registry_data import load_registry

USD = Path("src/lossbench/costs/profiles_usd")


def test_every_band_has_a_registry_source():
    reg = load_registry()
    for pid in list_usd_profiles():
        raw = yaml.safe_load((USD / f"{pid}.yaml").read_text())
        assert set(raw["band_sources"]) == {"LOW", "MEDIUM", "HIGH", "CRITICAL"}, pid
        for band, entry in raw["band_sources"].items():
            assert entry in reg, (pid, band, entry)
            assert reg[entry].sources, (pid, band)


def test_usd_bands_are_monotone():
    for pid in list_usd_profiles():
        costs = load_usd_profile(pid).severity_costs
        assert costs["LOW"] <= costs["MEDIUM"] <= costs["HIGH"] <= costs["CRITICAL"], pid


def test_usd_values_match_the_registry_entries():
    reg = load_registry()
    for pid in list_usd_profiles():
        raw = yaml.safe_load((USD / f"{pid}.yaml").read_text())
        field = {"low": "cost_low", "high": "cost_high"}.get(
            pid.rsplit("_", 1)[-1], "cost_typical"
        )
        for band, entry_id in raw["band_sources"].items():
            assert raw["severity_costs"][band] == getattr(reg[entry_id], field), (pid, band)


def test_registry_exposes_the_required_usd_api():
    assert list_usd_profiles() == [
        "usd_back_office_v1",
        "usd_back_office_v1_high",
        "usd_back_office_v1_low",
    ]
    profile = load_usd_profile("usd_back_office_v1")
    assert profile.severity_costs["LOW"] == 6.5
    assert profile.escalate_cost == 6.5


def test_shipped_relative_profiles_are_unchanged():
    assert list_cost_profiles() == ["flat", "principal_risk", "reconciliation", "review_heavy"]
