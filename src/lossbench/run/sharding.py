"""Control-only shard and partial-artifact machinery.

The objects here are generic synthetic-fixture primitives. They do not load a
finance-v2 manifest, define a run configuration, admit prompt versions, execute
an endpoint, or measure a model. Every emitted artifact schema is explicitly
``control_only``.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from lossbench.util.canonical import canonical_json
from lossbench.util.determinism import sha256_hex
from lossbench.util.strict_json import strict_json_loads

CONTROL_ONLY_SHARD_SCHEMA = "lossbench.run-shard-fixture.v0-control-only"
CONTROL_ONLY_MERGE_SCHEMA = "lossbench.run-merge-fixture.v0-control-only"
MAX_JSON_DEPTH = 32
_ROW_KEYS = frozenset({"shard_id", "task_id", "row_index", "payload"})
_SHARD_ENVELOPE_KEYS = frozenset(
    {"schema", "control_only", "shard_id", "writer_id", "row_count", "rows"}
)
_MERGE_ENVELOPE_KEYS = frozenset(
    {
        "schema",
        "control_only",
        "status",
        "row_count",
        "rows",
        "defects",
        "partial_artifacts",
    }
)
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")
_DEFECT_KEYS = frozenset({"kind", "shard_id", "task_id", "row_index", "path", "detail"})
_DEFECT_KINDS = frozenset(
    {
        "duplicate_rows",
        "contradictory_rows",
        "missing_rows",
        "unexpected_rows",
        "wrong_shard_rows",
        "missing_shard",
        "unexpected_shard",
        "contradictory_cross_shard_rows",
        "duplicate_cross_shard_rows",
        "partial_artifact_present",
    }
)
_PARTIAL_STATES = frozenset(
    {"partial_interrupted_write", "partial_nonregular_or_symlink", "partial_unreadable"}
)


class ShardMachineryError(ValueError):
    """Base class for fail-closed shard machinery errors."""


class SchemaValidationError(ShardMachineryError):
    """Input violated the exact synthetic-fixture schema or JSON contract."""


class ImmutableArtifactError(ShardMachineryError):
    """An immutable artifact path already exists or cannot be published safely."""


def require_exact_int(value: Any, field: str, *, minimum: int | None = None) -> int:
    """Return an exact JSON integer, rejecting bool-as-int and other types."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"{field} must be an exact integer, not {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise SchemaValidationError(f"{field} must be at least {minimum}")
    return value


def require_safe_id(value: Any, field: str) -> str:
    """Return a nonempty path-safe identifier used by synthetic fixtures."""

    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise SchemaValidationError(
            f"{field} must be 1-128 characters, start alphanumeric, and contain only "
            "ASCII alphanumerics, '.', '_' or '-'"
        )
    return value


def validate_json_value(value: Any, *, max_depth: int = MAX_JSON_DEPTH, path: str = "$") -> Any:
    """Validate and copy a JSON value under exact type and depth rules.

    Booleans remain booleans, integers remain integers, and floats must be
    finite. Mappings must already have string keys. Tuples, sets, bytes,
    nonfinite floats, and objects outside the JSON data model are rejected.
    """

    require_exact_int(max_depth, "max_depth", minimum=1)

    def walk(node: Any, depth: int, node_path: str) -> Any:
        if depth > max_depth:
            raise SchemaValidationError(f"{node_path} exceeds maximum JSON depth {max_depth}")
        if node is None or isinstance(node, str):
            return node
        if isinstance(node, bool):
            return node
        if isinstance(node, int):
            return node
        if isinstance(node, float):
            if not math.isfinite(node):
                raise SchemaValidationError(f"{node_path} must be a finite JSON number")
            return node
        if isinstance(node, list):
            return [
                walk(item, depth + 1, f"{node_path}[{index}]")
                for index, item in enumerate(node)
            ]
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for key in sorted(node.keys(), key=str):
                if not isinstance(key, str):
                    raise SchemaValidationError(f"{node_path} contains a non-string object key")
                out[key] = walk(node[key], depth + 1, f"{node_path}.{key}")
            return out
        raise SchemaValidationError(
            f"{node_path} has non-JSON type {type(node).__name__}"
        )

    return walk(value, 1, path)


def parse_strict_json_object(data: bytes | str, *, label: str) -> dict[str, Any]:
    """Parse a bounded strict JSON object, failing closed on malformed input."""

    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SchemaValidationError(f"{label} is not valid UTF-8") from exc
    elif isinstance(data, str):
        text = data
    else:
        raise SchemaValidationError(f"{label} must be bytes or text")
    try:
        parsed = strict_json_loads(text)
    except (ValueError, RecursionError) as exc:
        raise SchemaValidationError(f"{label} is not strict bounded JSON: {exc}") from exc
    validated = validate_json_value(parsed, path="$")
    if not isinstance(validated, dict):
        raise SchemaValidationError(f"{label} must contain a JSON object")
    return cast(dict[str, Any], validated)


def canonical_json_bytes(value: Any) -> bytes:
    """Emit deterministic canonical UTF-8 JSON bytes with one trailing newline."""

    validated = validate_json_value(value)
    return (canonical_json(validated) + "\n").encode("utf-8")


def validate_row(raw: Any) -> dict[str, Any]:
    """Validate one control-only row and return a canonicalized copy."""

    if not isinstance(raw, dict):
        raise SchemaValidationError("shard row must be a JSON object")
    keys = set(raw.keys())
    if keys != _ROW_KEYS:
        missing = sorted(_ROW_KEYS - keys)
        extra = sorted(keys - _ROW_KEYS)
        raise SchemaValidationError(f"shard row keys mismatch: missing={missing}, extra={extra}")
    shard_id = require_safe_id(raw["shard_id"], "row.shard_id")
    task_id = require_safe_id(raw["task_id"], "row.task_id")
    row_index = require_exact_int(raw["row_index"], "row.row_index", minimum=0)
    payload = raw["payload"]
    if not isinstance(payload, dict):
        raise SchemaValidationError("row.payload must be a JSON object")
    validated_payload = validate_json_value(payload, path="row.payload")
    return {
        "shard_id": shard_id,
        "task_id": task_id,
        "row_index": row_index,
        "payload": validated_payload,
    }


def task_major_key(row: Mapping[str, Any]) -> tuple[str, int, str, str]:
    """Total deterministic task-major key: task, row index, shard, payload bytes."""

    validated = validate_row(dict(row))
    return (
        cast(str, validated["task_id"]),
        cast(int, validated["row_index"]),
        cast(str, validated["shard_id"]),
        canonical_json(validated["payload"]),
    )


def sort_task_major(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Validate rows and return a new tuple in deterministic task-major order."""

    validated = [validate_row(dict(row)) for row in rows]
    return tuple(sorted(validated, key=task_major_key))


@dataclass(frozen=True, order=True, slots=True)
class LogicalRowKey:
    """Shard-independent row identity used for duplicate and completeness checks."""

    task_id: str
    row_index: int


@dataclass(frozen=True, slots=True)
class ShardExpectation:
    """Expected complete row set for one synthetic-fixture shard."""

    shard_id: str
    task_ids: tuple[str, ...]
    rows_per_task: int


def make_expectation(
    shard_id: str, task_ids: Iterable[str], rows_per_task: int
) -> ShardExpectation:
    """Construct a validated expectation with canonical task ordering."""

    shard = require_safe_id(shard_id, "expectation.shard_id")
    count = require_exact_int(rows_per_task, "expectation.rows_per_task", minimum=1)
    materialized = tuple(task_ids)
    if not materialized:
        raise SchemaValidationError("expectation.task_ids must not be empty")
    validated = tuple(
        require_safe_id(task_id, "expectation.task_ids[]") for task_id in materialized
    )
    if len(set(validated)) != len(validated):
        raise SchemaValidationError("expectation.task_ids contains duplicates")
    return ShardExpectation(shard_id=shard, task_ids=tuple(sorted(validated)), rows_per_task=count)


def validate_expectation(expectation: Any) -> ShardExpectation:
    """Validate an existing ShardExpectation object rather than trusting its type."""

    if not isinstance(expectation, ShardExpectation):
        raise SchemaValidationError("expectation must be a ShardExpectation")
    return make_expectation(
        expectation.shard_id, expectation.task_ids, expectation.rows_per_task
    )


def expected_keys(expectation: ShardExpectation) -> tuple[LogicalRowKey, ...]:
    """Expected logical row keys in deterministic task-major order."""

    exp = validate_expectation(expectation)
    return tuple(
        LogicalRowKey(task_id=task_id, row_index=row_index)
        for task_id in exp.task_ids
        for row_index in range(exp.rows_per_task)
    )


def _key_json(key: LogicalRowKey) -> dict[str, Any]:
    return {"task_id": key.task_id, "row_index": key.row_index}


def _defect(
    kind: str,
    *,
    shard_id: str | None = None,
    key: LogicalRowKey | None = None,
    path: str | None = None,
    detail: str,
) -> dict[str, Any]:
    key_json = _key_json(key) if key is not None else {"task_id": None, "row_index": None}
    return {
        "kind": kind,
        "shard_id": shard_id,
        "task_id": key_json["task_id"],
        "row_index": key_json["row_index"],
        "path": path,
        "detail": detail,
    }


@dataclass(frozen=True, slots=True)
class ShardAudit:
    """Deterministic structural audit of rows against one shard expectation."""

    shard_id: str
    duplicate_keys: tuple[LogicalRowKey, ...]
    contradictory_keys: tuple[LogicalRowKey, ...]
    missing_keys: tuple[LogicalRowKey, ...]
    unexpected_keys: tuple[LogicalRowKey, ...]
    wrong_shard_keys: tuple[LogicalRowKey, ...]

    @property
    def complete(self) -> bool:
        return not (
            self.duplicate_keys
            or self.contradictory_keys
            or self.missing_keys
            or self.unexpected_keys
            or self.wrong_shard_keys
        )

    def defects(self) -> tuple[dict[str, Any], ...]:
        out: list[dict[str, Any]] = []
        for kind, keys in (
            ("duplicate_rows", self.duplicate_keys),
            ("contradictory_rows", self.contradictory_keys),
            ("missing_rows", self.missing_keys),
            ("unexpected_rows", self.unexpected_keys),
            ("wrong_shard_rows", self.wrong_shard_keys),
        ):
            for key in keys:
                out.append(
                    _defect(
                        kind,
                        shard_id=self.shard_id,
                        key=key,
                        detail=f"{kind} at task {key.task_id} row {key.row_index}",
                    )
                )
        return tuple(out)


def audit_rows(rows: Iterable[Mapping[str, Any]], expectation: ShardExpectation) -> ShardAudit:
    """Detect duplicate, contradictory, missing, unexpected, and wrong-shard rows."""

    exp = validate_expectation(expectation)
    validated = sort_task_major(rows)
    expected = set(expected_keys(exp))
    groups: dict[LogicalRowKey, list[dict[str, Any]]] = {}
    wrong_shard: set[LogicalRowKey] = set()
    unexpected: set[LogicalRowKey] = set()
    for row in validated:
        key = LogicalRowKey(
            task_id=cast(str, row["task_id"]), row_index=cast(int, row["row_index"])
        )
        if row["shard_id"] != exp.shard_id:
            wrong_shard.add(key)
            continue
        if key not in expected:
            unexpected.add(key)
        groups.setdefault(key, []).append(row)

    duplicate: list[LogicalRowKey] = []
    contradictory: list[LogicalRowKey] = []
    for key in sorted(groups):
        occurrences = groups[key]
        if len(occurrences) <= 1:
            continue
        payload_hashes = [canonical_json(row["payload"]) for row in occurrences]
        distinct = set(payload_hashes)
        if len(distinct) < len(payload_hashes):
            duplicate.append(key)
        if len(distinct) > 1:
            contradictory.append(key)
    observed = set(groups)
    missing = sorted(expected - observed)
    return ShardAudit(
        shard_id=exp.shard_id,
        duplicate_keys=tuple(duplicate),
        contradictory_keys=tuple(contradictory),
        missing_keys=tuple(missing),
        unexpected_keys=tuple(sorted(unexpected)),
        wrong_shard_keys=tuple(sorted(wrong_shard)),
    )


@dataclass(frozen=True, slots=True)
class ShardDocument:
    """Parsed immutable control-only shard document."""

    shard_id: str
    writer_id: str
    rows: tuple[dict[str, Any], ...]


def shard_envelope_object(
    shard_id: str, writer_id: str, rows: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Build a deterministic control-only shard envelope object."""

    shard = require_safe_id(shard_id, "shard_id")
    writer = require_safe_id(writer_id, "writer_id")
    ordered = sort_task_major(rows)
    for row in ordered:
        if row["shard_id"] != shard:
            raise SchemaValidationError(
                f"row for shard {row['shard_id']} cannot be written by shard writer {shard}"
            )
    return {
        "schema": CONTROL_ONLY_SHARD_SCHEMA,
        "control_only": True,
        "shard_id": shard,
        "writer_id": writer,
        "row_count": len(ordered),
        "rows": list(ordered),
    }


def validate_shard_envelope(raw: Any) -> ShardDocument:
    """Validate an exact control-only shard envelope."""

    if not isinstance(raw, dict):
        raise SchemaValidationError("shard envelope must be a JSON object")
    keys = set(raw.keys())
    if keys != _SHARD_ENVELOPE_KEYS:
        missing = sorted(_SHARD_ENVELOPE_KEYS - keys)
        extra = sorted(keys - _SHARD_ENVELOPE_KEYS)
        raise SchemaValidationError(
            f"shard envelope keys mismatch: missing={missing}, extra={extra}"
        )
    if raw["schema"] != CONTROL_ONLY_SHARD_SCHEMA:
        raise SchemaValidationError("shard envelope schema mismatch")
    if raw["control_only"] is not True:
        raise SchemaValidationError("shard envelope control_only must be exactly true")
    shard = require_safe_id(raw["shard_id"], "shard_envelope.shard_id")
    writer = require_safe_id(raw["writer_id"], "shard_envelope.writer_id")
    row_count = require_exact_int(raw["row_count"], "shard_envelope.row_count", minimum=0)
    rows_raw = raw["rows"]
    if not isinstance(rows_raw, list):
        raise SchemaValidationError("shard_envelope.rows must be a JSON array")
    if len(rows_raw) != row_count:
        raise SchemaValidationError("shard_envelope.row_count does not equal len(rows)")
    rows = tuple(validate_row(row) for row in rows_raw)
    for row in rows:
        if row["shard_id"] != shard:
            raise SchemaValidationError("shard envelope contains a row for another shard")
    ordered = sort_task_major(rows)
    if [canonical_json(row) for row in rows] != [canonical_json(row) for row in ordered]:
        raise SchemaValidationError("shard envelope rows are not in task-major order")
    validate_json_value(
        {
            "schema": CONTROL_ONLY_SHARD_SCHEMA,
            "control_only": True,
            "shard_id": shard,
            "writer_id": writer,
            "row_count": row_count,
            "rows": list(rows),
        },
        path="$",
    )
    return ShardDocument(shard_id=shard, writer_id=writer, rows=rows)


def shard_envelope_bytes(shard_id: str, writer_id: str, rows: Iterable[Mapping[str, Any]]) -> bytes:
    """Serialize a shard envelope with deterministic byte reproduction."""

    return canonical_json_bytes(shard_envelope_object(shard_id, writer_id, rows))


def parse_shard_envelope_bytes(data: bytes | str) -> ShardDocument:
    """Parse strict bounded bytes as a control-only shard envelope."""

    return validate_shard_envelope(parse_strict_json_object(data, label="shard envelope"))


def shard_filename(shard_id: str) -> str:
    """The only filename a shard writer may publish for its shard."""

    return f"{require_safe_id(shard_id, 'shard_id')}.control-only-shard.json"


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes_immutable(path: Path, data: bytes) -> None:
    """Publish bytes atomically without overwrite, preserving interrupted temp files.

    The temporary file is written and fsynced in the destination directory, then
    atomically hard-linked into place. ``os.link`` never replaces an existing
    final path. If publication is interrupted before the link, the temp file is
    deliberately left behind as partial-artifact evidence; it is never treated
    as a complete shard.
    """

    if not isinstance(path, Path):
        raise SchemaValidationError("artifact path must be a pathlib.Path")
    if type(data) is not bytes:
        raise SchemaValidationError("artifact data must be exact bytes")
    if path.exists() or path.is_symlink():
        raise ImmutableArtifactError(f"immutable artifact already exists: {path}")
    parent = path.parent
    if not parent.is_dir() or parent.is_symlink():
        raise SchemaValidationError("artifact parent must be a real directory")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", dir=parent
    )
    temporary_path = Path(temporary_name)
    # Write errors and process interruption intentionally leave this temporary
    # file behind. It is scan-visible partial evidence, never a valid artifact.
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary_path, path)
    except FileExistsError as exc:
        temporary_path.unlink(missing_ok=True)
        raise ImmutableArtifactError(f"immutable artifact already exists: {path}") from exc
    # Non-FileExistsError publication/unlink failures also leave the temporary
    # file behind for fail-closed partial-artifact inspection.
    temporary_path.unlink()
    _fsync_directory(parent)


def _validate_partial_fields(
    path: Any, size_bytes: Any, sha256: Any, state: Any
) -> tuple[str, int | None, str | None, str]:
    """Validate the exact in-memory partial-artifact representation."""

    if not isinstance(path, str) or not path:
        raise SchemaValidationError("partial artifact path must be nonempty text")
    if size_bytes is not None:
        require_exact_int(size_bytes, "partial.size_bytes", minimum=0)
    if sha256 is not None and not (isinstance(sha256, str) and _HEX_RE.fullmatch(sha256)):
        raise SchemaValidationError("partial sha256 must be null or lowercase SHA-256 hex")
    if not isinstance(state, str) or state not in _PARTIAL_STATES:
        raise SchemaValidationError("partial artifact state is outside the control-only taxonomy")
    return path, size_bytes, sha256, state


@dataclass(frozen=True, slots=True)
class PartialArtifact:
    """Observed representation of an interrupted temporary artifact.

    Construction is fail-closed: malformed states, sizes, digests, or blank
    paths cannot enter a merge input and be discovered only during serialization.
    """

    path: str
    size_bytes: int | None
    sha256: str | None
    state: str

    def __post_init__(self) -> None:
        _validate_partial_fields(self.path, self.size_bytes, self.sha256, self.state)

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "state": self.state,
        }


def _validate_partial_artifact(partial: Any) -> PartialArtifact:
    """Validate a partial object at a merge boundary rather than trusting type."""

    if not isinstance(partial, PartialArtifact):
        raise SchemaValidationError("partial_artifacts must contain PartialArtifact objects")
    try:
        fields = _validate_partial_fields(
            partial.path, partial.size_bytes, partial.sha256, partial.state
        )
    except AttributeError as exc:
        raise SchemaValidationError("partial artifact is missing exact fields") from exc
    return PartialArtifact(*fields)


def _validate_partial_sequence(partials: Iterable[Any]) -> tuple[PartialArtifact, ...]:
    """Validate partial objects and reject repeated filesystem paths."""

    validated: list[PartialArtifact] = []
    seen_paths: set[str] = set()
    for partial in partials:
        exact = _validate_partial_artifact(partial)
        if exact.path in seen_paths:
            raise SchemaValidationError("partial artifact paths must be unique")
        seen_paths.add(exact.path)
        validated.append(exact)
    return tuple(sorted(validated, key=lambda item: item.path))


def scan_partial_artifacts(directory: Path) -> tuple[PartialArtifact, ...]:
    """Find temporary writes left by interruption in deterministic filename order."""

    if not directory.is_dir() or directory.is_symlink():
        raise SchemaValidationError("partial-artifact scan root must be a real directory")
    partials: list[PartialArtifact] = []
    for candidate in sorted(directory.iterdir(), key=lambda item: item.name):
        if not (candidate.name.startswith(".") and ".tmp-" in candidate.name):
            continue
        if candidate.is_symlink() or not candidate.is_file():
            partials.append(
                PartialArtifact(str(candidate), None, None, "partial_nonregular_or_symlink")
            )
            continue
        try:
            data = candidate.read_bytes()
        except OSError:
            partials.append(PartialArtifact(str(candidate), None, None, "partial_unreadable"))
            continue
        partials.append(
            PartialArtifact(
                str(candidate), len(data), sha256_hex(data), "partial_interrupted_write"
            )
        )
    return tuple(partials)


@dataclass(frozen=True, slots=True)
class ShardWriter:
    """Stateless writer abstraction bound to exactly one shard identifier."""

    shard_id: str
    writer_id: str

    def __post_init__(self) -> None:
        require_safe_id(self.shard_id, "writer.shard_id")
        require_safe_id(self.writer_id, "writer.writer_id")

    def write(self, directory: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
        """Atomically publish this writer's immutable shard; never overwrite."""

        path = directory / shard_filename(self.shard_id)
        atomic_write_bytes_immutable(
            path, shard_envelope_bytes(self.shard_id, self.writer_id, rows)
        )
        return path


def _validate_documents(documents: Sequence[ShardDocument]) -> tuple[ShardDocument, ...]:
    validated: list[ShardDocument] = []
    for document in documents:
        if not isinstance(document, ShardDocument):
            raise SchemaValidationError("merge input must contain ShardDocument objects")
        if not isinstance(document.rows, tuple):
            raise SchemaValidationError("ShardDocument.rows must be an exact tuple")
        rows = tuple(validate_row(row) for row in document.rows)
        ordered = sort_task_major(rows)
        if [canonical_json(row) for row in rows] != [canonical_json(row) for row in ordered]:
            raise SchemaValidationError("ShardDocument rows are not in task-major order")
        envelope = shard_envelope_object(document.shard_id, document.writer_id, rows)
        reparsed = validate_shard_envelope(envelope)
        validated.append(reparsed)
    return tuple(validated)


def _validate_expectations(
    expectations: Sequence[ShardExpectation],
) -> tuple[ShardExpectation, ...]:
    validated = tuple(validate_expectation(expectation) for expectation in expectations)
    if not validated:
        raise SchemaValidationError("merge requires at least one shard expectation")
    shard_ids = [expectation.shard_id for expectation in validated]
    if len(set(shard_ids)) != len(shard_ids):
        raise SchemaValidationError("merge expectations contain duplicate shard ids")
    assignments: dict[str, str] = {}
    for expectation in validated:
        for task_id in expectation.task_ids:
            prior = assignments.get(task_id)
            if prior is not None:
                raise SchemaValidationError(
                    f"task {task_id} is assigned to both shards {prior} and {expectation.shard_id}"
                )
            assignments[task_id] = expectation.shard_id
    return tuple(sorted(validated, key=lambda expectation: expectation.shard_id))


@dataclass(frozen=True, slots=True)
class MergeResult:
    """Fail-closed merge representation.

    ``rows`` is empty unless status is ``complete``. Consumers therefore cannot
    accidentally treat a partial or contradictory merge as a complete row set.
    """

    status: Literal["complete", "incomplete"]
    rows: tuple[dict[str, Any], ...]
    defects: tuple[dict[str, Any], ...]
    partial_artifacts: tuple[PartialArtifact, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": CONTROL_ONLY_MERGE_SCHEMA,
            "control_only": True,
            "status": self.status,
            "row_count": len(self.rows),
            "rows": list(self.rows),
            "defects": list(self.defects),
            "partial_artifacts": [partial.to_json() for partial in self.partial_artifacts],
        }


def merge_shard_documents(
    documents: Sequence[ShardDocument],
    expectations: Sequence[ShardExpectation],
    *,
    partial_artifacts: Sequence[PartialArtifact] = (),
) -> MergeResult:
    """Merge immutable shard documents only when every expectation is complete."""

    docs = _validate_documents(tuple(documents))
    exps = _validate_expectations(tuple(expectations))
    partials = _validate_partial_sequence(partial_artifacts)

    defects: list[dict[str, Any]] = []
    docs_by_shard = {document.shard_id: document for document in docs}
    if len(docs_by_shard) != len(docs):
        raise SchemaValidationError("merge input contains duplicate shard documents")

    for expectation in exps:
        document = docs_by_shard.get(expectation.shard_id)
        if document is None:
            defects.append(
                _defect(
                    "missing_shard",
                    shard_id=expectation.shard_id,
                    detail=f"expected shard {expectation.shard_id} is absent",
                )
            )
            continue
        defects.extend(audit_rows(document.rows, expectation).defects())

    expected_shards = {expectation.shard_id for expectation in exps}
    for shard_id in sorted(set(docs_by_shard) - expected_shards):
        defects.append(
            _defect(
                "unexpected_shard",
                shard_id=shard_id,
                detail=f"shard {shard_id} has no expectation",
            )
        )

    cross_groups: dict[LogicalRowKey, list[dict[str, Any]]] = {}
    for document in docs:
        for row in document.rows:
            key = LogicalRowKey(
                task_id=cast(str, row["task_id"]), row_index=cast(int, row["row_index"])
            )
            cross_groups.setdefault(key, []).append(row)
    for key in sorted(cross_groups):
        occurrences = cross_groups[key]
        shard_ids = {cast(str, row["shard_id"]) for row in occurrences}
        if len(shard_ids) <= 1:
            continue
        payloads = {canonical_json(row["payload"]) for row in occurrences}
        kind = (
            "contradictory_cross_shard_rows"
            if len(payloads) > 1
            else "duplicate_cross_shard_rows"
        )
        defects.append(
            _defect(
                kind,
                key=key,
                detail=f"{kind} across shards {sorted(shard_ids)}",
            )
        )

    for partial in partials:
        defects.append(
            _defect(
                "partial_artifact_present",
                path=partial.path,
                detail=f"interrupted partial artifact state {partial.state}",
            )
        )

    if defects:
        return MergeResult(
            status="incomplete",
            rows=(),
            defects=tuple(defects),
            partial_artifacts=partials,
        )
    rows = sort_task_major(row for document in docs for row in document.rows)
    return MergeResult(
        status="complete",
        rows=rows,
        defects=(),
        partial_artifacts=(),
    )


def _nullable_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaValidationError(f"{field} must be null or a string")
    return value


def _validate_defect(raw: Any) -> dict[str, Any]:
    """Validate the fixed machine-readable defect object shape."""

    if not isinstance(raw, dict):
        raise SchemaValidationError("merge defect must be a JSON object")
    keys = set(raw.keys())
    if keys != _DEFECT_KEYS:
        missing = sorted(_DEFECT_KEYS - keys)
        extra = sorted(keys - _DEFECT_KEYS)
        raise SchemaValidationError(f"merge defect keys mismatch: missing={missing}, extra={extra}")
    kind = raw["kind"]
    if not isinstance(kind, str) or kind not in _DEFECT_KINDS:
        raise SchemaValidationError("merge defect kind is outside the control-only taxonomy")
    shard_id = _nullable_text(raw["shard_id"], "defect.shard_id")
    task_id = _nullable_text(raw["task_id"], "defect.task_id")
    path = _nullable_text(raw["path"], "defect.path")
    detail = raw["detail"]
    if not isinstance(detail, str) or not detail:
        raise SchemaValidationError("defect.detail must be nonempty text")
    if shard_id is not None:
        require_safe_id(shard_id, "defect.shard_id")
    if task_id is not None:
        require_safe_id(task_id, "defect.task_id")
    row_index = raw["row_index"]
    if row_index is not None:
        require_exact_int(row_index, "defect.row_index", minimum=0)
    return {
        "kind": kind,
        "shard_id": shard_id,
        "task_id": task_id,
        "row_index": row_index,
        "path": path,
        "detail": detail,
    }


def validate_merge_envelope(raw: Any) -> MergeResult:
    """Validate an exact control-only merge envelope."""

    if not isinstance(raw, dict):
        raise SchemaValidationError("merge envelope must be a JSON object")
    keys = set(raw.keys())
    if keys != _MERGE_ENVELOPE_KEYS:
        missing = sorted(_MERGE_ENVELOPE_KEYS - keys)
        extra = sorted(keys - _MERGE_ENVELOPE_KEYS)
        raise SchemaValidationError(
            f"merge envelope keys mismatch: missing={missing}, extra={extra}"
        )
    if raw["schema"] != CONTROL_ONLY_MERGE_SCHEMA:
        raise SchemaValidationError("merge envelope schema mismatch")
    if raw["control_only"] is not True:
        raise SchemaValidationError("merge envelope control_only must be exactly true")
    if not isinstance(raw["status"], str) or raw["status"] not in {"complete", "incomplete"}:
        raise SchemaValidationError("merge envelope status must be complete or incomplete")
    row_count = require_exact_int(raw["row_count"], "merge_envelope.row_count", minimum=0)
    rows_raw = raw["rows"]
    defects_raw = raw["defects"]
    partials_raw = raw["partial_artifacts"]
    if (
        not isinstance(rows_raw, list)
        or not isinstance(defects_raw, list)
        or not isinstance(partials_raw, list)
    ):
        raise SchemaValidationError("merge rows, defects, and partial_artifacts must be arrays")
    rows = tuple(validate_row(row) for row in rows_raw)
    ordered_rows = sort_task_major(rows)
    if [canonical_json(row) for row in rows] != [canonical_json(row) for row in ordered_rows]:
        raise SchemaValidationError("merge envelope rows are not in task-major order")
    if len(rows) != row_count:
        raise SchemaValidationError("merge_envelope.row_count does not equal len(rows)")
    if raw["status"] == "complete":
        if not rows:
            raise SchemaValidationError("complete merge must contain at least one row")
        logical_keys = {
            LogicalRowKey(
                task_id=cast(str, row["task_id"]), row_index=cast(int, row["row_index"])
            )
            for row in rows
        }
        if len(logical_keys) != len(rows):
            raise SchemaValidationError("complete merge repeats a logical row key")
    if raw["status"] == "incomplete" and rows:
        raise SchemaValidationError("incomplete merge must not expose rows")
    defects = tuple(_validate_defect(item) for item in defects_raw)
    parsed_partials: list[PartialArtifact] = []
    for item in partials_raw:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256", "state"}:
            raise SchemaValidationError("partial artifact representation has invalid keys")
        parsed_partials.append(
            PartialArtifact(item["path"], item["size_bytes"], item["sha256"], item["state"])
        )
    partials = list(_validate_partial_sequence(parsed_partials))
    if raw["status"] == "complete" and (defects or partials):
        raise SchemaValidationError("complete merge must not carry defects or partial artifacts")
    if raw["status"] == "incomplete" and not defects:
        raise SchemaValidationError(
            "incomplete merge must carry at least one machine-readable defect"
        )
    result = MergeResult(
        status=cast(Literal["complete", "incomplete"], raw["status"]),
        rows=rows,
        defects=defects,
        partial_artifacts=tuple(partials),
    )
    validate_json_value(result.to_json(), path="$")
    return result


def merge_result_bytes(result: MergeResult) -> bytes:
    """Serialize a merge result with deterministic byte reproduction."""

    if not isinstance(result, MergeResult):
        raise SchemaValidationError("merge result must be a MergeResult")
    validated = validate_merge_envelope(result.to_json())
    return canonical_json_bytes(validated.to_json())


def parse_merge_result_bytes(data: bytes | str) -> MergeResult:
    """Parse strict bounded bytes as a control-only merge representation."""

    return validate_merge_envelope(parse_strict_json_object(data, label="merge envelope"))


def write_merge_result_atomic(path: Path, result: MergeResult) -> Path:
    """Atomically publish an immutable merge representation without overwrite."""

    atomic_write_bytes_immutable(path, merge_result_bytes(result))
    return path


def partition_budget_units(total_units: int, weights: Mapping[str, Any]) -> dict[str, int]:
    """Partition exact integer budget units by deterministic largest remainder.

    All inputs and outputs are integer units. Bool, float, negative, blank, and
    nonpositive-total-weight inputs fail closed. Ties are resolved by shard id,
    so input mapping order cannot change the allocation.
    """

    total = require_exact_int(total_units, "budget.total_units", minimum=0)
    if not isinstance(weights, dict) or not weights:
        raise SchemaValidationError("budget weights must be a nonempty object")
    validated: dict[str, int] = {}
    for shard_id, weight in weights.items():
        shard = require_safe_id(shard_id, "budget weight shard id")
        validated[shard] = require_exact_int(weight, f"budget weight {shard}", minimum=0)
    weight_sum = sum(validated.values())
    if weight_sum <= 0:
        raise SchemaValidationError("at least one budget weight must be positive")

    allocations = {shard: (total * weight) // weight_sum for shard, weight in validated.items()}
    remaining = total - sum(allocations.values())
    positive = [shard for shard in sorted(validated) if validated[shard] > 0]
    remainder_order = sorted(
        positive,
        key=lambda shard: (-((total * validated[shard]) % weight_sum), shard),
    )
    for shard in remainder_order[:remaining]:
        allocations[shard] += 1
    return {shard: allocations[shard] for shard in sorted(validated)}


__all__ = [
    "CONTROL_ONLY_MERGE_SCHEMA",
    "CONTROL_ONLY_SHARD_SCHEMA",
    "ImmutableArtifactError",
    "LogicalRowKey",
    "MAX_JSON_DEPTH",
    "MergeResult",
    "PartialArtifact",
    "SchemaValidationError",
    "ShardAudit",
    "ShardDocument",
    "ShardExpectation",
    "ShardMachineryError",
    "ShardWriter",
    "atomic_write_bytes_immutable",
    "audit_rows",
    "canonical_json_bytes",
    "expected_keys",
    "make_expectation",
    "merge_result_bytes",
    "merge_shard_documents",
    "parse_merge_result_bytes",
    "parse_shard_envelope_bytes",
    "parse_strict_json_object",
    "partition_budget_units",
    "require_exact_int",
    "require_safe_id",
    "scan_partial_artifacts",
    "shard_envelope_bytes",
    "shard_envelope_object",
    "shard_filename",
    "sort_task_major",
    "task_major_key",
    "validate_json_value",
    "validate_merge_envelope",
    "validate_shard_envelope",
    "write_merge_result_atomic",
]
