"""Fail-closed YAML loading for user-supplied configuration files.

The loader is deliberately small and strict: one YAML document, mappings with
no duplicate keys, unknown model fields rejected, and deterministic sorted
field names in diagnostics. It performs no schema inference or repair.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, ValidationError
from yaml.nodes import MappingNode


class YamlConfigError(ValueError):
    """A user-supplied YAML file cannot be trusted as the requested schema."""


class _DuplicateKeyError(ValueError):
    def __init__(self, key: Any, line: int) -> None:
        self.key = key
        self.line = line
        super().__init__(f"duplicate key {key!r} on line {line}")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys instead of last-write-wins."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise YamlConfigError(f"unhashable mapping key {key!r}") from exc
        if duplicate:
            raise _DuplicateKeyError(key, key_node.start_mark.line + 1)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_yaml_mapping(path: str | Path, *, label: str) -> dict[str, Any]:
    """Read one YAML document as a top-level mapping, or raise YamlConfigError.

    Diagnostics always include the path. Missing files, unreadable files,
    malformed YAML, duplicate keys at any mapping level, non-mapping roots,
    and multi-document input are all fatal.
    """
    path = Path(path)
    if not path.exists():
        raise YamlConfigError(f"{label} YAML '{path}' does not exist")
    if not path.is_file():
        raise YamlConfigError(f"{label} YAML '{path}' is not a regular file")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise YamlConfigError(f"cannot read {label} YAML '{path}': {exc}") from exc
    try:
        documents = list(yaml.load_all(text, Loader=_UniqueKeyLoader))
    except _DuplicateKeyError as exc:
        raise YamlConfigError(
            f"invalid {label} YAML '{path}': duplicate key {exc.key!r} on line {exc.line}"
        ) from exc
    except (yaml.YAMLError, YamlConfigError) as exc:
        raise YamlConfigError(f"invalid {label} YAML '{path}': {exc}") from exc
    if len(documents) != 1:
        raise YamlConfigError(
            f"invalid {label} YAML '{path}': expected exactly one document, got {len(documents)}"
        )
    raw = documents[0]
    if not isinstance(raw, dict):
        raise YamlConfigError(
            f"{label} YAML '{path}' must contain a mapping, got {type(raw).__name__}"
        )
    return raw


T = TypeVar("T", bound=BaseModel)


def load_yaml_model(path: str | Path, model_type: type[T], *, label: str) -> T:
    """Load `path` as exactly the pydantic model `model_type`.

    Unknown fields are rejected at every nested model boundary before pydantic
    validation. Pydantic schema errors are wrapped, never repaired.
    """
    path = Path(path)
    raw = load_yaml_mapping(path, label=label)
    _reject_unknown_fields(raw, model_type, path=path, label=label, prefix="")
    try:
        return model_type.model_validate(raw)
    except ValidationError as exc:
        raise YamlConfigError(f"invalid {label} YAML '{path}': {exc}") from exc


def _reject_unknown_fields(
    raw: dict[str, Any],
    model_type: type[BaseModel],
    *,
    path: Path,
    label: str,
    prefix: str,
) -> None:
    unknown = _sorted_keys(set(raw) - set(model_type.model_fields))
    if unknown:
        where = f" at '{prefix}'" if prefix else ""
        raise YamlConfigError(
            f"unknown fields in {label} YAML '{path}'{where}: {unknown}"
        )
    for field_name, field in model_type.model_fields.items():
        if field_name in raw:
            nested_prefix = f"{prefix}.{field_name}" if prefix else field_name
            _reject_unknown_in_value(
                raw[field_name], field.annotation, path=path, label=label, prefix=nested_prefix
            )


def _reject_unknown_in_value(
    value: Any, annotation: Any, *, path: Path, label: str, prefix: str
) -> None:
    nested_model = _nested_model_type(annotation)
    if nested_model is None:
        return
    if isinstance(value, dict):
        _reject_unknown_fields(value, nested_model, path=path, label=label, prefix=prefix)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, dict):
                _reject_unknown_fields(
                    item, nested_model, path=path, label=label, prefix=f"{prefix}[{index}]"
                )


def _sorted_keys(keys: set[Any]) -> list[Any]:
    """Type-stable deterministic ordering for YAML mapping keys."""
    return sorted(keys, key=lambda item: (type(item).__name__, repr(item)))


def _nested_model_type(annotation: Any) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin in (list, tuple, set, frozenset):
        args = get_args(annotation)
        return _nested_model_type(args[0]) if args else None
    if origin in (types.UnionType, Union):
        for arg in get_args(annotation):
            nested = _nested_model_type(arg)
            if nested is not None:
                return nested
    return None
