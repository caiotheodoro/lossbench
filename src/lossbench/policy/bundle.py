"""YAML persistence for PolicyBundle: load with validation, dump as model_dump()."""

from __future__ import annotations

from pathlib import Path

import yaml

from lossbench.costs.registry import load_cost_profile
from lossbench.schema import PolicyBundle
from lossbench.util.yaml_config import YamlConfigError, load_yaml_model


def load_policy(path: str | Path) -> PolicyBundle:
    """Load and validate a PolicyBundle from YAML at `path`.

    The YAML schema is exactly PolicyBundle.model_dump(). Unknown fields,
    malformed YAML, and missing profile references raise ValueError.
    """
    path = Path(path)
    try:
        bundle = load_yaml_model(path, PolicyBundle, label="policy bundle")
    except YamlConfigError as exc:
        raise ValueError(str(exc).replace("policy bundle YAML", "policy yaml", 1)) from exc
    try:
        load_cost_profile(bundle.cost_model_id)
    except ValueError as exc:
        raise ValueError(
            f"policy '{path}' references unknown cost_model_id "
            f"'{bundle.cost_model_id}': {exc}"
        ) from exc
    return bundle


def dump_policy(bundle: PolicyBundle, path: str | Path) -> None:
    """Write `bundle` to `path` as YAML in model_dump() field order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(bundle.model_dump(), sort_keys=False))
