"""Sourced per-band USD cost profiles.

The profiles live outside ``costs/profiles`` so ``list_cost_profiles`` and
the frozen H1 profile family are unchanged. ``costs.registry`` exposes the
public loading API required by the stakes contract while this module carries
the implementation.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from lossbench.costs.registry_data import load_registry
from lossbench.schema import CostProfile, CostSource

USD_PROFILES_DIR = Path(__file__).parent / "profiles_usd"
BANDS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


def list_usd_profiles() -> list[str]:
    """Sorted ids of the shipped per-band USD profiles."""
    return sorted(p.stem for p in USD_PROFILES_DIR.glob("*.yaml"))


def _source_map() -> dict[str, CostSource]:
    raw = yaml.safe_load((Path(__file__).parent / "data" / "registry.yaml").read_text())
    return {
        source_id: CostSource(**fields) for source_id, fields in raw.get("sources", {}).items()
    }


def _registry_sources(source_ids: tuple[str, ...]) -> list[CostSource]:
    source_map = _source_map()
    try:
        return [source_map[source_id] for source_id in source_ids]
    except KeyError as exc:
        raise ValueError(f"unknown registry source id '{exc.args[0]}'") from exc


def load_usd_profile(profile_id: str) -> CostProfile:
    """Load one USD profile and verify every band against its registry entry.

    ``band_sources`` and ``unit`` are provenance fields carried by the YAML,
    not schema fields; they are removed before constructing CostProfile. The
    ``*_low`` and ``*_high`` variants use the registry range endpoints, while
    the canonical profile uses ``cost_typical``.
    """
    path = USD_PROFILES_DIR / f"{profile_id}.yaml"
    if not path.exists():
        raise ValueError(f"unknown USD profile '{profile_id}'; available: {list_usd_profiles()}")
    raw = yaml.safe_load(path.read_text())
    band_sources = raw.pop("band_sources", None)
    raw.pop("unit", None)
    if set(band_sources or {}) != set(BANDS):
        raise ValueError(f"{profile_id} must map exactly {BANDS}; got {sorted(band_sources or {})}")
    suffix = profile_id.rsplit("_", 1)[-1]
    field = {"low": "cost_low", "high": "cost_high"}.get(suffix, "cost_typical")
    registry = load_registry()
    sources = []
    seen_sources: set[str] = set()
    for band in BANDS:
        entry_id = band_sources[band]
        if entry_id not in registry:
            raise ValueError(f"{profile_id}:{band} names unknown registry entry '{entry_id}'")
        entry = registry[entry_id]
        expected = getattr(entry, field)
        actual = float(raw["severity_costs"][band])
        if actual != expected:
            raise ValueError(
                f"{profile_id}:{band} value {actual} differs from registry "
                f"{entry_id}.{field} {expected}"
            )
        for source_id in entry.sources:
            if source_id not in seen_sources:
                sources.extend(_registry_sources((source_id,)))
                seen_sources.add(source_id)
    escalate_expected = float(getattr(registry[band_sources["LOW"]], field))
    if float(raw.get("escalate_cost", 0.0)) != escalate_expected:
        raise ValueError(f"{profile_id}: escalate_cost differs from the LOW registry source")
    return CostProfile(**raw, sources=sources)
