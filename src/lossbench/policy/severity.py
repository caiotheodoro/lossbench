"""Severity-label resolution with the policy engine's exact contract.

The contract is intentionally narrow:

* no ``severity`` key at all means LOW, the documented engine default for an
  un-annotated request;
* a present valid string is stripped and case-normalized;
* a present non-string, empty, or unknown value is unreadable and returns
  ``None``. It is never downgraded to LOW.

The engine owns what it does with an unreadable value (it escalates). This
module only makes the reading itself reusable, so replay and other consumers
do not invent a second severity ontology.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lossbench.schema import Severity


@dataclass(frozen=True)
class SeverityLookup:
    """Result of looking up one severity value.

    ``present=False`` is the documented absent-key LOW default. ``present=True``
    with ``severity=None`` is malformed or unknown input and must be handled
    explicitly by the caller.
    """

    severity: Severity | None
    present: bool
    source: str | None = None


def resolve_severity_value(raw: Any) -> Severity | None:
    """Normalize one supplied severity value, or return None when unreadable."""
    if isinstance(raw, Severity):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        return Severity(raw.strip().upper())
    except ValueError:
        return None


def lookup_severity(mapping: Mapping[str, Any], *, key: str = "severity") -> SeverityLookup:
    """Read ``key`` from a state mapping under the engine severity contract."""
    if key not in mapping:
        return SeverityLookup(Severity.LOW, present=False)
    return SeverityLookup(resolve_severity_value(mapping[key]), present=True)


def lookup_event_severity(
    observed_outcome: Mapping[str, Any] | None,
    risk_features: Mapping[str, Any] | None,
) -> SeverityLookup:
    """Read severity from a decision event's two historical locations.

    ``observed_outcome`` is primary. A present malformed value there does not
    fall through to ``risk_features``: a malformed supplied value is evidence
    of a bad record, not of absence. The risk-feature fallback only applies
    when the outcome has no severity key at all.
    """
    if observed_outcome is not None and "severity" in observed_outcome:
        return SeverityLookup(
            resolve_severity_value(observed_outcome["severity"]),
            present=True,
            source="observed_outcome",
        )
    if risk_features is not None and "severity" in risk_features:
        return SeverityLookup(
            resolve_severity_value(risk_features["severity"]),
            present=True,
            source="risk_features",
        )
    return SeverityLookup(Severity.LOW, present=False)


__all__ = [
    "SeverityLookup",
    "lookup_event_severity",
    "lookup_severity",
    "resolve_severity_value",
]
