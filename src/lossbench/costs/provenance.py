"""Machine-readable provenance for registry cost-number extraction.

The cost registry contains order-of-magnitude inputs, while its source list only
says where those inputs came from in prose. This module loads the sidecar in
``data/source_extractions.yaml`` and validates the distinction that prose cannot
enforce: an extracted number, a documented transformation, a context-only
analogy, or an owner order-of-magnitude assumption. It performs no network
access; access records in the sidecar are evidence recorded when the source was
inspected, not something tests or loaders re-fetch.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lossbench.costs.registry_data import REGISTRY_PATH
from lossbench.util.yaml_config import YamlConfigError, load_yaml_mapping, load_yaml_model

EXTRACTIONS_PATH = Path(__file__).parent / "data" / "source_extractions.yaml"
COST_FIELDS = ("cost_low", "cost_typical", "cost_high")
SUPPORTED_SCHEMA_VERSION = "1.0"

SupportClass = Literal[
    "direct_source_field",
    "documented_transformation",
    "context_only_analogy",
    "owner_order_of_magnitude_assumption",
]
ExtractionStatus = Literal[
    "exact_number_found",
    "related_number_found",
    "exact_number_not_found",
    "source_unreachable",
    "not_applicable_assumption",
]
AccessStatus = Literal["opened", "unreachable", "not_reopened"]
SourceExtractionResult = Literal[
    "exact_number_found", "related_number_found", "no_exact_number_found", "no_number_extracted"
]


class CostProvenanceError(ValueError):
    """The extraction sidecar cannot be trusted as provenance for the registry."""


class NumericSourceObservation(BaseModel):
    """One numeric fact observed in a source, not necessarily a registry cost."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    locator: str
    excerpt: str = ""
    note: str = ""


class SourceAccessRecord(BaseModel):
    """What was decidable when a registry source was inspected."""

    model_config = ConfigDict(extra="forbid")

    access_status: AccessStatus
    access_date: str
    extraction_result: SourceExtractionResult
    detail: str
    numeric_observations: list[NumericSourceObservation] = Field(default_factory=list)
    context_observations: list[str] = Field(default_factory=list)


class CostValueExtraction(BaseModel):
    """Provenance for one of the three numeric range fields of a registry entry.

    ``numeric_source_refs`` is reserved for sources that directly supply a number
    or supply inputs to a documented transformation. Context-only references are
    kept separately so a contextual citation cannot be laundered into numeric
    support. Non-direct classes must carry ``assumption: true``.
    """

    model_config = ConfigDict(extra="forbid")

    value: float
    support_class: SupportClass
    extraction_status: ExtractionStatus
    numeric_source_refs: list[str] = Field(default_factory=list)
    context_source_refs: list[str] = Field(default_factory=list)
    transformation: str = ""
    rationale: str = ""
    assumption: bool = False


class EntryExtraction(BaseModel):
    """Provenance for the complete low/typical/high range of one registry entry."""

    model_config = ConfigDict(extra="forbid")

    cost_low: CostValueExtraction
    cost_typical: CostValueExtraction
    cost_high: CostValueExtraction

    def values(self) -> dict[str, CostValueExtraction]:
        return {
            "cost_low": self.cost_low,
            "cost_typical": self.cost_typical,
            "cost_high": self.cost_high,
        }


class SourceExtractionLedger(BaseModel):
    """The complete provenance sidecar for ``data/registry.yaml``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    ledger_date: str
    registry_file: str
    sources: dict[str, SourceAccessRecord]
    entries: dict[str, EntryExtraction]


def load_source_extractions(path: str | Path = EXTRACTIONS_PATH) -> SourceExtractionLedger:
    """Load the extraction sidecar with strict YAML and pydantic validation."""
    return load_yaml_model(path, SourceExtractionLedger, label="cost source extraction")


def load_cost_source_extractions(path: str | Path = EXTRACTIONS_PATH) -> SourceExtractionLedger:
    """Readable-name alias for :func:`load_source_extractions`."""
    return load_source_extractions(path)


def validate_source_extraction_ledger(
    *,
    registry_path: str | Path = REGISTRY_PATH,
    extraction_path: str | Path = EXTRACTIONS_PATH,
) -> SourceExtractionLedger:
    """Validate sidecar/registry consistency and fail closed on any defect.

    The checks are deliberately internal-consistency checks only. They do not
    re-open URLs and they do not treat an order-of-magnitude assumption as an
    empirical extraction. A violation raises :class:`CostProvenanceError` whose
    message contains all detected defects in deterministic order.
    """
    try:
        registry_raw = load_yaml_mapping(registry_path, label="cost registry")
    except YamlConfigError as exc:
        raise CostProvenanceError(str(exc)) from exc
    try:
        ledger = load_source_extractions(extraction_path)
    except YamlConfigError as exc:
        raise CostProvenanceError(str(exc)) from exc

    errors: list[str] = []
    registry_sources = registry_raw.get("sources", {})
    registry_entries = registry_raw.get("entries", {})
    if not isinstance(registry_sources, dict) or not isinstance(registry_entries, dict):
        raise CostProvenanceError(
            f"cost registry '{registry_path}' must contain sources and entries mappings"
        )
    if not all(isinstance(key, str) for key in registry_sources) or not all(
        isinstance(key, str) for key in registry_entries
    ):
        raise CostProvenanceError(
            f"cost registry '{registry_path}' source and entry ids must be strings"
        )

    if ledger.schema_version != SUPPORTED_SCHEMA_VERSION:
        errors.append(
            f"unsupported extraction schema_version {ledger.schema_version!r}; "
            f"expected {SUPPORTED_SCHEMA_VERSION!r}"
        )

    if ledger.registry_file != Path(registry_path).name:
        errors.append(
            f"ledger registry_file {ledger.registry_file!r} does not match "
            f"{Path(registry_path).name!r}"
        )

    if sorted(ledger.sources) != sorted(registry_sources):
        errors.append(
            "ledger source ids do not exactly cover registry sources: "
            f"missing={sorted(set(registry_sources) - set(ledger.sources))}, "
            f"extra={sorted(set(ledger.sources) - set(registry_sources))}"
        )
    if sorted(ledger.entries) != sorted(registry_entries):
        errors.append(
            "ledger entry ids do not exactly cover registry entries: "
            f"missing={sorted(set(registry_entries) - set(ledger.entries))}, "
            f"extra={sorted(set(ledger.entries) - set(registry_entries))}"
        )

    for source_id in sorted(set(registry_sources) & set(ledger.sources)):
        source = ledger.sources[source_id]
        if source.access_status != "opened":
            if source.extraction_result != "no_number_extracted":
                errors.append(
                    f"source {source_id!r}: unopened source cannot record "
                    f"{source.extraction_result!r}"
                )
            if source.numeric_observations or source.context_observations:
                errors.append(f"source {source_id!r}: unopened source cannot carry observations")
        if source.extraction_result == "exact_number_found" and not source.numeric_observations:
            errors.append(f"source {source_id!r}: exact extraction requires a numeric observation")
        if source.extraction_result == "related_number_found" and not (
            source.numeric_observations or source.context_observations
        ):
            errors.append(f"source {source_id!r}: related extraction requires an observation")

    for entry_id in sorted(set(registry_entries) & set(ledger.entries)):
        fields = registry_entries[entry_id]
        extraction = ledger.entries[entry_id]
        if not isinstance(fields, dict):
            errors.append(f"{entry_id}: registry entry must be a mapping")
            continue
        entry_source_values = fields.get("sources", [])
        if not isinstance(entry_source_values, list) or not all(
            isinstance(source_id, str) for source_id in entry_source_values
        ):
            errors.append(f"{entry_id}: registry sources must be a list of source id strings")
            entry_sources = set()
        else:
            entry_sources = set(entry_source_values)
        for field_name in COST_FIELDS:
            provenance = extraction.values()[field_name]
            label = f"{entry_id}.{field_name}"
            if field_name not in fields:
                errors.append(f"{label}: registry value is missing")
                expected = math.nan
            else:
                raw_expected = fields[field_name]
                numeric_type = isinstance(raw_expected, (int, float)) and not isinstance(
                    raw_expected, bool
                )
                try:
                    expected = float(raw_expected) if numeric_type else math.nan
                except (TypeError, ValueError):
                    numeric_type = False
                    expected = math.nan
                if not numeric_type:
                    errors.append(f"{label}: registry value is not numeric")
            if provenance.value != expected:
                errors.append(
                    f"{label}: sidecar value {provenance.value!r} differs from "
                    f"registry value {expected!r}"
                )
            if not math.isfinite(provenance.value) or provenance.value < 0.0:
                errors.append(f"{label}: provenance value must be finite and nonnegative")
            for source_id in provenance.numeric_source_refs + provenance.context_source_refs:
                if source_id not in registry_sources:
                    errors.append(f"{label}: unknown source ref {source_id!r}")
                elif source_id not in entry_sources:
                    errors.append(
                        f"{label}: source ref {source_id!r} is not cited by registry entry"
                    )
            errors.extend(_validate_value_rule(label, provenance, ledger))

    if errors:
        raise CostProvenanceError(
            "invalid cost source extraction provenance:\n"
            + "\n".join(f"- {error}" for error in errors)
        )
    return ledger


def validate_cost_source_provenance(
    *,
    registry_path: str | Path = REGISTRY_PATH,
    extraction_path: str | Path = EXTRACTIONS_PATH,
) -> SourceExtractionLedger:
    """Readable-name alias for :func:`validate_source_extraction_ledger`."""
    return validate_source_extraction_ledger(
        registry_path=registry_path, extraction_path=extraction_path
    )


def value_extraction(entry_id: str, field_name: str) -> CostValueExtraction:
    """Return validated provenance for one registry entry cost field."""
    if field_name not in COST_FIELDS:
        raise ValueError(
            f"unknown registry cost field {field_name!r}; expected one of {COST_FIELDS}"
        )
    ledger = validate_source_extraction_ledger()
    try:
        return ledger.entries[entry_id].values()[field_name]
    except KeyError as exc:
        raise ValueError(f"unknown registry entry {entry_id!r}") from exc


def provenance_summary() -> dict[str, int]:
    """Count registry cost fields by support class in deterministic key order."""
    ledger = validate_source_extraction_ledger()
    counts = {
        "direct_source_field": 0,
        "documented_transformation": 0,
        "context_only_analogy": 0,
        "owner_order_of_magnitude_assumption": 0,
    }
    for entry in ledger.entries.values():
        for provenance in entry.values().values():
            counts[provenance.support_class] += 1
    return counts


def has_numeric_source_support(entry_id: str, field_name: str) -> bool:
    """True only for direct or transparently transformed numeric source support.

    This is numeric extraction provenance only; it does not assert that the
    source measured the business cost semantics for which the registry uses
    the number as an anchor.
    """
    return value_extraction(entry_id, field_name).support_class in {
        "direct_source_field",
        "documented_transformation",
    }


def _validate_value_rule(
    label: str, provenance: CostValueExtraction, ledger: SourceExtractionLedger
) -> list[str]:
    errors: list[str] = []
    numeric_refs = set(provenance.numeric_source_refs)
    context_refs = set(provenance.context_source_refs)
    overlap = sorted(numeric_refs & context_refs)
    if overlap:
        errors.append(f"{label}: source refs cannot be both numeric and context-only: {overlap}")
    duplicate_numeric = len(provenance.numeric_source_refs) != len(numeric_refs)
    duplicate_context = len(provenance.context_source_refs) != len(context_refs)
    if duplicate_numeric or duplicate_context:
        errors.append(f"{label}: duplicate source refs")

    if provenance.support_class == "direct_source_field":
        if not numeric_refs:
            errors.append(f"{label}: direct_source_field requires a numeric source ref")
        if provenance.transformation:
            errors.append(f"{label}: direct_source_field cannot carry a transformation")
        if provenance.assumption:
            errors.append(f"{label}: direct_source_field cannot be marked as an assumption")
        if provenance.extraction_status != "exact_number_found":
            errors.append(f"{label}: direct_source_field requires exact_number_found status")
        if not _has_exact_observation(provenance, ledger):
            errors.append(
                f"{label}: no numeric source observation exactly matches the registry value"
            )
    elif provenance.support_class == "documented_transformation":
        if not numeric_refs:
            errors.append(f"{label}: documented_transformation requires numeric source refs")
        if not provenance.transformation.strip():
            errors.append(f"{label}: documented_transformation requires a transformation formula")
        if provenance.assumption:
            errors.append(f"{label}: documented_transformation cannot be marked as an assumption")
        if provenance.extraction_status not in {"exact_number_found", "related_number_found"}:
            errors.append(f"{label}: transformed extraction requires an extracted numeric input")
    elif provenance.support_class == "context_only_analogy":
        if numeric_refs:
            errors.append(f"{label}: context-only provenance cannot have numeric source refs")
        if not context_refs:
            errors.append(f"{label}: context_only_analogy requires a context source ref")
        if not provenance.assumption:
            errors.append(f"{label}: context-only provenance must be marked as an assumption")
        if provenance.extraction_status == "exact_number_found":
            errors.append(f"{label}: context-only provenance cannot claim exact numeric extraction")
        if not provenance.rationale.strip():
            errors.append(f"{label}: context-only provenance requires an explicit rationale")
    elif provenance.support_class == "owner_order_of_magnitude_assumption":
        if numeric_refs:
            errors.append(f"{label}: owner assumption cannot have numeric source refs")
        if not provenance.assumption:
            errors.append(
                f"{label}: owner order-of-magnitude provenance must be marked as an assumption"
            )
        if provenance.extraction_status == "exact_number_found":
            errors.append(f"{label}: owner assumption cannot claim exact numeric extraction")
        if not provenance.rationale.strip():
            errors.append(f"{label}: owner assumption requires an explicit rationale")

    for source_id in sorted(numeric_refs):
        source = ledger.sources.get(source_id)
        if source is None:
            continue
        if source.access_status != "opened":
            errors.append(f"{label}: numeric source {source_id!r} was not opened")
        if provenance.support_class == "direct_source_field" and (
            source.extraction_result != "exact_number_found"
        ):
            errors.append(
                f"{label}: numeric source {source_id!r} is not recorded as exact-number extraction"
            )
        no_observations = not source.numeric_observations
        if provenance.support_class == "documented_transformation" and no_observations:
            errors.append(
                f"{label}: transformation source {source_id!r} has no numeric observations"
            )
    return errors


def _has_exact_observation(provenance: CostValueExtraction, ledger: SourceExtractionLedger) -> bool:
    for source_id in provenance.numeric_source_refs:
        source = ledger.sources.get(source_id)
        if source is None:
            continue
        for observation in source.numeric_observations:
            if observation.value == provenance.value:
                return True
    return False
