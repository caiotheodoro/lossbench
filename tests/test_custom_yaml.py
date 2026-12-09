"""Fail-closed custom YAML loading regressions."""

from __future__ import annotations

from pathlib import Path

import pytest

from lossbench.costs.registry import (
    list_cost_profiles,
    load_cost_profile,
    load_cost_profile_file,
)
from lossbench.policy.bundle import load_policy
from lossbench.util.yaml_config import YamlConfigError

VALID_PROFILE = """id: custom_probe
description: Custom probe profile
severity_costs:
  LOW: 1.0
  MEDIUM: 2.0
  HIGH: 4.0
  CRITICAL: 8.0
escalate_cost: 0.5
"""


def test_custom_cost_profile_loads_by_path_and_explicit_file_api(tmp_path: Path):
    path = tmp_path / "custom.yaml"
    path.write_text(VALID_PROFILE)
    by_string = load_cost_profile(str(path))
    by_path = load_cost_profile(path)
    explicit = load_cost_profile_file(path)
    assert by_string == by_path == explicit
    assert explicit.id == "custom_probe"
    assert explicit.severity_costs["CRITICAL"] == 8.0


def test_missing_custom_cost_file_is_fail_closed(tmp_path: Path):
    missing = tmp_path / "missing.yaml"
    with pytest.raises(YamlConfigError, match="does not exist"):
        load_cost_profile_file(missing)


def test_custom_cost_schema_error_is_wrapped_with_path(tmp_path: Path):
    path = tmp_path / "bad_schema.yaml"
    path.write_text("id: 1\ndescription: x\nseverity_costs: not-a-mapping\n")
    with pytest.raises(YamlConfigError, match="invalid cost profile YAML") as excinfo:
        load_cost_profile_file(path)
    assert str(path) in str(excinfo.value)


def test_unknown_fields_are_rejected_in_sorted_order(tmp_path: Path):
    path = tmp_path / "unknown.yaml"
    path.write_text(VALID_PROFILE + "zeta: 1\nalpha: 2\n")
    with pytest.raises(YamlConfigError) as excinfo:
        load_cost_profile_file(path)
    assert "'alpha', 'zeta'" in str(excinfo.value)


def test_nested_unknown_field_is_rejected(tmp_path: Path):
    path = tmp_path / "nested_unknown.yaml"
    path.write_text(
        VALID_PROFILE
        + "sources:\n"
        + "  - title: t\n"
        + "    url: https://example.invalid\n"
        + "    date: '2026-01'\n"
        + "    unexpected: true\n"
    )
    with pytest.raises(YamlConfigError, match=r"sources\[0\]"):
        load_cost_profile_file(path)


def test_duplicate_yaml_keys_are_rejected_not_last_write_wins(tmp_path: Path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(VALID_PROFILE.replace("id: custom_probe", "id: first\nid: second"))
    with pytest.raises(YamlConfigError, match="duplicate key 'id'"):
        load_cost_profile_file(path)


def test_missing_severity_key_is_rejected(tmp_path: Path):
    path = tmp_path / "missing_severity.yaml"
    path.write_text(VALID_PROFILE.replace("  CRITICAL: 8.0\n", ""))
    with pytest.raises(YamlConfigError, match="severity_costs keys"):
        load_cost_profile_file(path)


def test_negative_or_nonfinite_severity_cost_is_rejected(tmp_path: Path):
    path = tmp_path / "negative.yaml"
    path.write_text(VALID_PROFILE.replace("  LOW: 1.0", "  LOW: -1.0"))
    with pytest.raises(YamlConfigError, match="finite nonnegative"):
        load_cost_profile_file(path)


def test_multi_document_yaml_is_rejected(tmp_path: Path):
    path = tmp_path / "multi.yaml"
    path.write_text(VALID_PROFILE + "---\nid: second\n")
    with pytest.raises(YamlConfigError, match="exactly one document"):
        load_cost_profile_file(path)


def test_shipped_profile_ordering_is_deterministic():
    ids = list_cost_profiles()
    assert ids == sorted(ids)
    assert {"flat", "reconciliation", "principal_risk", "review_heavy"} <= set(ids)


def test_policy_duplicate_keys_are_rejected(tmp_path: Path):
    path = tmp_path / "policy.yaml"
    path.write_text(
        "id: p\n"
        "id: duplicate\n"
        "cost_model_id: flat\n"
        "escalation_threshold: 0.5\n"
    )
    with pytest.raises(ValueError, match="duplicate key 'id'"):
        load_policy(path)


def test_non_utf8_custom_cost_file_is_fail_closed(tmp_path: Path):
    path = tmp_path / "binary.yaml"
    path.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(YamlConfigError, match="cannot read cost profile YAML"):
        load_cost_profile_file(path)
