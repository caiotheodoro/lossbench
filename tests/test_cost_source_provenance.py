import copy

import pytest
import yaml

from lossbench.costs.provenance import (
    COST_FIELDS,
    EXTRACTIONS_PATH,
    CostProvenanceError,
    has_numeric_source_support,
    load_cost_source_extractions,
    load_source_extractions,
    provenance_summary,
    validate_cost_source_provenance,
    validate_source_extraction_ledger,
    value_extraction,
)
from lossbench.costs.registry_data import REGISTRY_PATH


def _raw_ledger():
    return yaml.safe_load(EXTRACTIONS_PATH.read_text())


def _write_ledger(tmp_path, raw):
    path = tmp_path / "source_extractions.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_shipped_extraction_sidecar_validates_offline():
    ledger = validate_source_extraction_ledger()
    assert ledger.schema_version == "1.0"
    assert len(ledger.entries) == 10
    assert len(ledger.sources) == 11


def test_every_registry_cost_field_has_exact_matching_provenance():
    registry = yaml.safe_load(REGISTRY_PATH.read_text())["entries"]
    ledger = validate_source_extraction_ledger()
    assert sorted(ledger.entries) == sorted(registry)
    for entry_id, fields in registry.items():
        provenance = ledger.entries[entry_id].values()
        assert sorted(provenance) == sorted(COST_FIELDS)
        for field_name in COST_FIELDS:
            assert provenance[field_name].value == pytest.approx(float(fields[field_name]))


def test_misrouted_wire_is_context_only_and_not_numeric_support():
    for field_name in COST_FIELDS:
        extraction = value_extraction("misrouted_wire", field_name)
        assert extraction.support_class == "context_only_analogy"
        assert extraction.assumption is True
        assert extraction.numeric_source_refs == []
        assert extraction.context_source_refs == ["fedwire_about"]
        assert has_numeric_source_support("misrouted_wire", field_name) is False


def test_only_the_ach_average_is_directly_extracted_in_the_shipped_ledger():
    typical = value_extraction("misposted_ach", "cost_typical")
    assert typical.support_class == "direct_source_field"
    assert typical.numeric_source_refs == ["fed_payments_study_2024"]
    assert typical.assumption is False
    assert has_numeric_source_support("misposted_ach", "cost_typical") is True
    assert has_numeric_source_support("misposted_ach", "cost_low") is False
    assert provenance_summary() == {
        "direct_source_field": 1,
        "documented_transformation": 0,
        "context_only_analogy": 9,
        "owner_order_of_magnitude_assumption": 20,
    }


def test_context_only_source_cannot_be_promoted_to_direct_support(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    value = raw["entries"]["misrouted_wire"]["cost_typical"]
    value["support_class"] = "direct_source_field"
    value["extraction_status"] = "exact_number_found"
    value["numeric_source_refs"] = ["fedwire_about"]
    value["assumption"] = False
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="no numeric source observation exactly matches"):
        validate_source_extraction_ledger(extraction_path=path)


def test_numeric_value_mismatch_fails_closed(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["entries"]["misposted_ach"]["cost_typical"]["value"] = 3882.0
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="differs from registry value"):
        validate_source_extraction_ledger(extraction_path=path)


def test_missing_registry_entry_fails_closed(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    del raw["entries"]["misrouted_wire"]
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="do not exactly cover registry entries"):
        validate_source_extraction_ledger(extraction_path=path)


def test_context_source_must_be_cited_by_the_registry_entry(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["entries"]["misposted_ach"]["cost_low"]["context_source_refs"] = ["bis_fx_settlement"]
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="not cited by registry entry"):
        validate_source_extraction_ledger(extraction_path=path)


def test_direct_support_requires_numeric_source_ref(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["entries"]["misposted_ach"]["cost_typical"]["numeric_source_refs"] = []
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(
        CostProvenanceError, match="direct_source_field requires a numeric source ref"
    ):
        validate_source_extraction_ledger(extraction_path=path)


def test_strict_yaml_rejects_unknown_sidecar_fields(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["entries"]["misposted_ach"]["cost_typical"]["unexpected"] = True
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="unexpected"):
        validate_source_extraction_ledger(extraction_path=path)


def test_exact_source_result_requires_a_numeric_observation(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["sources"]["fed_payments_study_2024"]["numeric_observations"] = []
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(
        CostProvenanceError, match="exact extraction requires a numeric observation"
    ):
        validate_source_extraction_ledger(extraction_path=path)


def test_unopened_source_cannot_carry_extraction_result_or_observation(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    source = raw["sources"]["card_network_fee_schedules"]
    source["extraction_result"] = "exact_number_found"
    source["numeric_observations"] = [
        {"value": 40.0, "unit": "USD", "locator": "fabricated test mutation"}
    ]
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="unopened source cannot"):
        validate_source_extraction_ledger(extraction_path=path)


def test_unknown_sidecar_schema_version_fails_closed(tmp_path):
    raw = copy.deepcopy(_raw_ledger())
    raw["schema_version"] = "999.0"
    path = _write_ledger(tmp_path, raw)
    with pytest.raises(CostProvenanceError, match="unsupported extraction schema_version"):
        validate_source_extraction_ledger(extraction_path=path)


def test_malformed_registry_entry_fails_closed_without_attribute_error(tmp_path):
    registry = yaml.safe_load(REGISTRY_PATH.read_text())
    registry["entries"]["misrouted_wire"] = "not-a-mapping"
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(registry, sort_keys=False))
    with pytest.raises(CostProvenanceError, match="registry entry must be a mapping"):
        validate_source_extraction_ledger(registry_path=path)


def test_nonnumeric_registry_cost_fails_closed_without_value_error(tmp_path):
    registry = yaml.safe_load(REGISTRY_PATH.read_text())
    registry["entries"]["misposted_ach"]["cost_typical"] = "not-a-number"
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(registry, sort_keys=False))
    with pytest.raises(CostProvenanceError, match="registry value is not numeric"):
        validate_source_extraction_ledger(registry_path=path)


def test_loader_returns_models_and_rejects_bad_field_names():
    ledger = load_source_extractions()
    assert ledger.entries["misposted_ach"].cost_typical.value == 3881.0
    assert load_cost_source_extractions() == ledger
    assert validate_cost_source_provenance() == ledger
    with pytest.raises(ValueError, match="unknown registry cost field"):
        value_extraction("misposted_ach", "cost_mean")
    with pytest.raises(ValueError, match="unknown registry entry"):
        value_extraction("missing", "cost_low")
