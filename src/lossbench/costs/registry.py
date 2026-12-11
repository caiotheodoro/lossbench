"""Cost profile registry: load and list versioned CostProfiles from YAML.

Profiles are swappable inputs, never hidden constants. Shipped profiles load
by bare id; user files load by explicit path through the same function or,
unambiguously, through `load_cost_profile_file`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from lossbench.costs.provenance import (
    CostValueExtraction,
    has_numeric_source_support,
    provenance_summary,
    validate_source_extraction_ledger,
    value_extraction,
)
from lossbench.schema import CostProfile, Severity
from lossbench.util.yaml_config import YamlConfigError, load_yaml_model

PROFILES_DIR = Path(__file__).parent / "profiles"
ProfileId = str
_PROFILE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_REQUIRED_SEVERITIES = {severity.value for severity in Severity}


def list_cost_profiles() -> list[str]:
    """IDs of the shipped cost profiles in deterministic sorted order."""
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))


def load_cost_profile(profile_or_path: ProfileId | Path) -> CostProfile:
    """Load a shipped profile by id or a custom profile from a YAML path.

    Bare names are profile ids. Strings containing a path separator or ending
    in .yaml/.yml, and every pathlib.Path, are file references. This keeps the
    documented path input explicit while preventing accidental traversal-like
    ids from being interpreted as shipped profile names.
    """
    if isinstance(profile_or_path, Path) or _looks_like_path(str(profile_or_path)):
        return load_cost_profile_file(profile_or_path)
    profile_id = str(profile_or_path)
    if not _PROFILE_ID_RE.fullmatch(profile_id):
        raise ValueError(
            f"invalid cost profile id {profile_id!r}; use a bare id or load_cost_profile_file(path)"
        )
    path = PROFILES_DIR / f"{profile_id}.yaml"
    if not path.exists():
        raise ValueError(
            f"unknown cost profile '{profile_id}'; available: {list_cost_profiles()}"
        )
    return load_cost_profile_file(path)


def load_cost_profile_file(path: str | Path) -> CostProfile:
    """Load a custom cost profile YAML file with fail-closed validation.

    Besides the CostProfile schema, the file must contain exactly the four
    severity keys LOW, MEDIUM, HIGH and CRITICAL, each a finite nonnegative
    number. Duplicate keys and unknown fields are fatal.
    """
    profile = load_yaml_model(path, CostProfile, label="cost profile")
    severities = set(profile.severity_costs)
    if severities != _REQUIRED_SEVERITIES:
        raise YamlConfigError(
            f"invalid cost profile YAML '{path}': severity_costs keys must be exactly "
            f"{sorted(_REQUIRED_SEVERITIES)}, got {sorted(severities)}"
        )
    bad = sorted(
        key
        for key, value in profile.severity_costs.items()
        if not math.isfinite(value) or value < 0.0
    )
    if bad:
        raise YamlConfigError(
            f"invalid cost profile YAML '{path}': severity_costs must be finite "
            f"nonnegative numbers at {bad}"
        )
    return profile


def wholly_unsourced_cost_profile_refusal(
    profile: CostProfile, *, theorem_control: bool = False
) -> str | None:
    """Fail-closed refusal for a benchmark cost profile with no sources at all.

    This is deliberately the narrow check the current schema can support:
    ``CostProfile.sources`` is profile-level, so the absence of every source is
    decidable, but the presence of one or more sources is not treated as proof
    that each cost component is individually sourced. ``theorem_control`` is
    reserved for the intentional flat H0 control selected by the caller.
    """
    if theorem_control or profile.sources:
        return None
    return (
        f"cost profile '{profile.id}' has no CostSource entries; non-control "
        "benchmark scoring is unknown_blocked rather than treating unsourced "
        "rates as empirical costs"
    )


def validate_shipped_cost_source_provenance() -> None:
    """Fail closed if the shipped registry extraction sidecar is inconsistent.

    Validation is offline: it compares the committed sidecar to the committed
    registry and never re-opens source URLs. It does not reject explicit
    assumptions; it rejects assumptions that are represented as numeric
    extraction or provenance that no longer matches the registry values.
    """
    validate_source_extraction_ledger()


def cost_value_provenance(entry_id: str, field_name: str) -> CostValueExtraction:
    """Validated provenance for one shipped registry cost field."""
    return value_extraction(entry_id, field_name)


def cost_value_has_numeric_source_support(entry_id: str, field_name: str) -> bool:
    """Whether a registry cost field has direct or transformed numeric support."""
    return has_numeric_source_support(entry_id, field_name)


def cost_provenance_summary() -> dict[str, int]:
    """Counts of shipped registry cost fields by provenance support class."""
    return provenance_summary()


def list_usd_profiles() -> list[str]:
    """Sorted ids of the shipped per-band USD profiles."""
    from lossbench.costs.usd import list_usd_profiles as _list_usd_profiles

    return _list_usd_profiles()


def load_usd_profile(profile_id: str) -> CostProfile:
    """Load one shipped per-band USD profile by id."""
    from lossbench.costs.usd import load_usd_profile as _load_usd_profile

    return _load_usd_profile(profile_id)


def _looks_like_path(value: str) -> bool:
    return "/" in value or "\\" in value or value.lower().endswith((".yaml", ".yml"))


# Backwards-compatible private alias for in-tree callers of the old helper.
def _from_yaml(path: Path) -> CostProfile:
    return load_cost_profile_file(path)
