"""Zero-inference tests for generic control-only shard machinery.

All rows and shards in this file are synthetic fixtures. They are control-only
machinery inputs, not finance-v2 tasks, endpoint outcomes, smoke outcomes, or
measurement evidence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from lossbench.run import sharding
from lossbench.run.sharding import (
    ImmutableArtifactError,
    SchemaValidationError,
    ShardDocument,
    ShardWriter,
    audit_rows,
    make_expectation,
    merge_result_bytes,
    merge_shard_documents,
    parse_merge_result_bytes,
    parse_shard_envelope_bytes,
    parse_strict_json_object,
    partition_budget_units,
    scan_partial_artifacts,
    shard_envelope_object,
    validate_row,
)


def _row(shard: str, task: str, index: int = 0, value: str = "ok") -> dict[str, Any]:
    return {
        "shard_id": shard,
        "task_id": task,
        "row_index": index,
        "payload": {"value": value},
    }


def _manual_complete_envelope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": sharding.CONTROL_ONLY_MERGE_SCHEMA,
        "control_only": True,
        "status": "complete",
        "row_count": len(rows),
        "rows": rows,
        "defects": [],
        "partial_artifacts": [],
    }


def _manual_incomplete_envelope(partials: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": sharding.CONTROL_ONLY_MERGE_SCHEMA,
        "control_only": True,
        "status": "incomplete",
        "row_count": 0,
        "rows": [],
        "defects": [
            {
                "kind": "missing_shard",
                "shard_id": "shard-a",
                "task_id": None,
                "row_index": None,
                "path": None,
                "detail": "synthetic missing shard fixture",
            }
        ],
        "partial_artifacts": partials,
    }


def test_one_writer_per_shard_atomic_merge_and_task_major_order(tmp_path: Path) -> None:
    shard_a_rows = [_row("shard-a", "task-002"), _row("shard-a", "task-001")]
    shard_b_rows = [_row("shard-b", "task-003", 1), _row("shard-b", "task-003", 0)]
    path_a = ShardWriter("shard-a", "writer-a").write(tmp_path, shard_a_rows)
    path_b = ShardWriter("shard-b", "writer-b").write(tmp_path, shard_b_rows)

    assert path_a.name == "shard-a.control-only-shard.json"
    assert path_b.name == "shard-b.control-only-shard.json"
    assert path_a.read_bytes() == sharding.shard_envelope_bytes("shard-a", "writer-a", shard_a_rows)
    assert path_b.read_bytes() == sharding.shard_envelope_bytes("shard-b", "writer-b", shard_b_rows)

    documents = [
        parse_shard_envelope_bytes(path_b.read_bytes()),
        parse_shard_envelope_bytes(path_a.read_bytes()),
    ]
    expectations = [
        make_expectation("shard-b", ["task-003"], 2),
        make_expectation("shard-a", ["task-001", "task-002"], 1),
    ]
    merged = merge_shard_documents(documents, expectations)
    assert merged.status == "complete"
    assert merged.defects == ()
    assert [(row["task_id"], row["row_index"]) for row in merged.rows] == [
        ("task-001", 0),
        ("task-002", 0),
        ("task-003", 0),
        ("task-003", 1),
    ]

    reverse_merged = merge_shard_documents(list(reversed(documents)), expectations)
    assert reverse_merged.rows == merged.rows
    assert merge_result_bytes(merged) == merge_result_bytes(reverse_merged)
    reparsed = parse_merge_result_bytes(merge_result_bytes(merged))
    assert reparsed.status == "complete"
    assert reparsed.rows == merged.rows


def test_immutable_shard_never_overwrites_and_bytes_are_unchanged(tmp_path: Path) -> None:
    writer = ShardWriter("shard-a", "writer-a")
    path = writer.write(tmp_path, [_row("shard-a", "task-001")])
    before = path.read_bytes()
    with pytest.raises(ImmutableArtifactError):
        writer.write(tmp_path, [_row("shard-a", "task-001", value="changed")])
    with pytest.raises(ImmutableArtifactError):
        ShardWriter("shard-a", "writer-other").write(
            tmp_path, [_row("shard-a", "task-001", value="changed")]
        )
    assert path.read_bytes() == before


def test_interrupted_atomic_write_leaves_fail_closed_partial_representation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted_link(src: str | Path, dst: str | Path) -> None:
        raise OSError("simulated interruption before atomic publish")

    monkeypatch.setattr(sharding.os, "link", interrupted_link)
    with pytest.raises(OSError, match="simulated interruption"):
        ShardWriter("shard-a", "writer-a").write(tmp_path, [_row("shard-a", "task-001")])

    final_path = tmp_path / "shard-a.control-only-shard.json"
    assert not final_path.exists()
    partials = scan_partial_artifacts(tmp_path)
    assert len(partials) == 1
    assert partials[0].state == "partial_interrupted_write"
    assert partials[0].size_bytes is not None and partials[0].size_bytes > 0
    assert partials[0].sha256 is not None

    document = sharding.validate_shard_envelope(
        shard_envelope_object("shard-a", "writer-a", [_row("shard-a", "task-001")])
    )
    merged = merge_shard_documents(
        [document],
        [make_expectation("shard-a", ["task-001"], 1)],
        partial_artifacts=partials,
    )
    assert merged.status == "incomplete"
    assert merged.rows == ()
    assert [defect["kind"] for defect in merged.defects] == ["partial_artifact_present"]
    encoded = merge_result_bytes(merged)
    assert parse_merge_result_bytes(encoded).status == "incomplete"


def test_duplicate_missing_contradictory_and_unexpected_rows_fail_closed() -> None:
    duplicate = _row("shard-a", "task-001", value="same")
    rows = [
        duplicate,
        dict(duplicate),
        _row("shard-a", "task-001", value="different"),
        _row("shard-a", "task-999"),
    ]
    expectation = make_expectation("shard-a", ["task-001", "task-002"], 1)
    audit = audit_rows(rows, expectation)
    assert not audit.complete
    assert audit.duplicate_keys[0].task_id == "task-001"
    assert audit.contradictory_keys[0].task_id == "task-001"
    assert [key.task_id for key in audit.missing_keys] == ["task-002"]
    assert [key.task_id for key in audit.unexpected_keys] == ["task-999"]

    document = sharding.validate_shard_envelope(shard_envelope_object("shard-a", "writer-a", rows))
    merged = merge_shard_documents([document], [expectation])
    assert merged.status == "incomplete"
    assert merged.rows == ()
    kinds = [defect["kind"] for defect in merged.defects]
    assert kinds == [
        "duplicate_rows",
        "contradictory_rows",
        "missing_rows",
        "unexpected_rows",
    ]


def test_missing_shard_and_cross_shard_contradiction_fail_closed() -> None:
    rows_a = [_row("shard-a", "task-001", value="a")]
    rows_b = [_row("shard-b", "task-001", value="b")]
    documents = [
        sharding.validate_shard_envelope(shard_envelope_object("shard-a", "writer-a", rows_a)),
        sharding.validate_shard_envelope(shard_envelope_object("shard-b", "writer-b", rows_b)),
    ]
    with pytest.raises(SchemaValidationError, match="assigned to both shards"):
        merge_shard_documents(
            documents,
            [
                make_expectation("shard-a", ["task-001"], 1),
                make_expectation("shard-b", ["task-001"], 1),
            ],
        )

    merged = merge_shard_documents(
        [documents[0]],
        [
            make_expectation("shard-a", ["task-001"], 1),
            make_expectation("shard-c", ["task-002"], 1),
        ],
    )
    assert merged.status == "incomplete"
    assert merged.rows == ()
    assert [defect["kind"] for defect in merged.defects] == ["missing_shard"]


def test_cross_shard_contradiction_is_machine_readable_and_rows_are_withheld() -> None:
    rows_a = [
        _row("shard-a", "task-a", value="expected"),
        _row("shard-a", "task-b", value="left"),
    ]
    rows_b = [_row("shard-b", "task-b", value="right")]
    documents = [
        sharding.validate_shard_envelope(shard_envelope_object("shard-a", "writer-a", rows_a)),
        sharding.validate_shard_envelope(shard_envelope_object("shard-b", "writer-b", rows_b)),
    ]
    merged = merge_shard_documents(
        documents,
        [
            make_expectation("shard-a", ["task-a"], 1),
            make_expectation("shard-b", ["task-b"], 1),
        ],
    )
    assert merged.status == "incomplete"
    assert merged.rows == ()
    kinds = [defect["kind"] for defect in merged.defects]
    assert "unexpected_rows" in kinds
    assert "contradictory_cross_shard_rows" in kinds


def test_strict_json_rejects_duplicates_nonfinite_deep_nesting_and_type_confusion() -> None:
    with pytest.raises(SchemaValidationError, match="duplicate JSON object key"):
        parse_strict_json_object(b'{"a":1,"a":2}', label="fixture")
    with pytest.raises(SchemaValidationError, match="non-finite JSON constant"):
        parse_strict_json_object(b'{"a":NaN}', label="fixture")
    deep_text = "[" * 40 + "0" + "]" * 40
    with pytest.raises(SchemaValidationError, match="exceeds maximum JSON depth"):
        parse_strict_json_object(deep_text, label="fixture")
    with pytest.raises(SchemaValidationError, match="finite JSON number"):
        validate_row(_row("shard-a", "task-001") | {"payload": {"value": float("inf")}})
    with pytest.raises(SchemaValidationError, match="exact integer"):
        validate_row(_row("shard-a", "task-001") | {"row_index": True})
    with pytest.raises(SchemaValidationError, match="keys mismatch"):
        validate_row(_row("shard-a", "task-001") | {"extra": 1})
    with pytest.raises(SchemaValidationError, match="non-JSON type"):
        validate_row(_row("shard-a", "task-001") | {"payload": {"bytes": b"x"}})


def test_ids_are_path_safe_nonempty_and_not_owner_blank() -> None:
    with pytest.raises(SchemaValidationError):
        ShardWriter("../shard-a", "writer-a")
    with pytest.raises(SchemaValidationError):
        ShardWriter("shard-a", "")
    with pytest.raises(SchemaValidationError):
        make_expectation("shard-a", [""], 1)
    with pytest.raises(SchemaValidationError):
        make_expectation("shard-a", ["task-001", "task-001"], 1)


def test_budget_partition_is_exact_deterministic_and_rejects_bad_types() -> None:
    weights = {"shard-c": 1, "shard-a": 1, "shard-b": 1, "shard-zero": 0}
    reversed_weights = dict(reversed(list(weights.items())))
    assert partition_budget_units(10, weights) == {
        "shard-a": 4,
        "shard-b": 3,
        "shard-c": 3,
        "shard-zero": 0,
    }
    assert partition_budget_units(11, weights) == {
        "shard-a": 4,
        "shard-b": 4,
        "shard-c": 3,
        "shard-zero": 0,
    }
    # Equal positive remainders are assigned in shard-id order; mapping order is irrelevant.
    assert partition_budget_units(1, {"shard-b": 1, "shard-a": 1, "shard-z": 0}) == {
        "shard-a": 1,
        "shard-b": 0,
        "shard-z": 0,
    }
    first = partition_budget_units(1, {"shard-b": 1, "shard-a": 1, "shard-z": 0})
    second = partition_budget_units(1, {"shard-z": 0, "shard-a": 1, "shard-b": 1})
    assert first == second
    assert partition_budget_units(11, weights) == partition_budget_units(11, reversed_weights)
    with pytest.raises(SchemaValidationError, match="exact integer"):
        partition_budget_units(True, {"shard-a": 1})
    with pytest.raises(SchemaValidationError, match="exact integer"):
        partition_budget_units(1, {"shard-a": True})
    with pytest.raises(SchemaValidationError, match="exact integer"):
        partition_budget_units(1, {"shard-a": 1.0})
    with pytest.raises(SchemaValidationError, match="at least 0"):
        partition_budget_units(1, {"shard-a": -1})
    with pytest.raises(SchemaValidationError, match="positive"):
        partition_budget_units(1, {"shard-a": 0})


def test_document_constructor_cannot_smuggle_malformed_rows() -> None:
    bad_document = ShardDocument(
        shard_id="shard-a",
        writer_id="writer-a",
        rows=(_row("shard-b", "task-001"),),
    )
    with pytest.raises(SchemaValidationError):
        merge_shard_documents([bad_document], [make_expectation("shard-a", ["task-001"], 1)])


def test_merge_envelope_rejects_contradictory_status_unsorted_rows_and_bad_defects() -> None:
    rows = [_row("shard-a", "task-001"), _row("shard-a", "task-002")]
    document = sharding.validate_shard_envelope(shard_envelope_object("shard-a", "writer-a", rows))
    merged = merge_shard_documents(
        [document], [make_expectation("shard-a", ["task-001", "task-002"], 1)]
    )
    envelope = json.loads(merge_result_bytes(merged).decode("utf-8"))
    assert envelope["status"] == "complete"

    unsorted = json.loads(merge_result_bytes(merged).decode("utf-8"))
    unsorted["rows"] = list(reversed(unsorted["rows"]))
    with pytest.raises(SchemaValidationError, match="task-major order"):
        sharding.validate_merge_envelope(unsorted)

    contradiction = json.loads(merge_result_bytes(merged).decode("utf-8"))
    contradiction["defects"] = [
        {
            "kind": "missing_rows",
            "shard_id": "shard-a",
            "task_id": "task-001",
            "row_index": 0,
            "path": None,
            "detail": "synthetic contradictory fixture",
        }
    ]
    with pytest.raises(SchemaValidationError, match="complete merge"):
        sharding.validate_merge_envelope(contradiction)

    incomplete = json.loads(merge_result_bytes(merged).decode("utf-8"))
    incomplete["status"] = "incomplete"
    incomplete["rows"] = []
    incomplete["row_count"] = 0
    with pytest.raises(SchemaValidationError, match="at least one machine-readable defect"):
        sharding.validate_merge_envelope(incomplete)

    bad_defect = json.loads(merge_result_bytes(merged).decode("utf-8"))
    bad_defect["status"] = "incomplete"
    bad_defect["rows"] = []
    bad_defect["row_count"] = 0
    bad_defect["defects"] = [
        {
            "kind": ["not-text"],
            "shard_id": "shard-a",
            "task_id": "task-001",
            "row_index": 0,
            "path": None,
            "detail": "synthetic malformed fixture",
        }
    ]
    with pytest.raises(SchemaValidationError, match="defect kind"):
        sharding.validate_merge_envelope(bad_defect)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                _row("shard-a", "task-001", value="same"),
                _row("shard-a", "task-001", value="same"),
            ],
            id="exact-duplicate-same-shard",
        ),
        pytest.param(
            [
                _row("shard-a", "task-001", value="a"),
                _row("shard-a", "task-001", value="b"),
            ],
            id="contradictory-same-shard",
        ),
        pytest.param(
            [
                _row("shard-a", "task-001", value="same"),
                _row("shard-b", "task-001", value="same"),
            ],
            id="exact-duplicate-cross-shard",
        ),
        pytest.param(
            [
                _row("shard-a", "task-001", value="a"),
                _row("shard-b", "task-001", value="b"),
            ],
            id="contradictory-cross-shard",
        ),
    ],
)
def test_manual_complete_merge_rejects_any_repeated_logical_row_key(
    rows: list[dict[str, Any]],
) -> None:
    envelope = _manual_complete_envelope(rows)
    with pytest.raises(SchemaValidationError, match="repeats a logical row key"):
        sharding.validate_merge_envelope(envelope)
    with pytest.raises(SchemaValidationError, match="repeats a logical row key"):
        parse_merge_result_bytes(sharding.canonical_json_bytes(envelope))


def test_manual_empty_complete_merge_is_rejected_without_empty_suite_governance() -> None:
    envelope = _manual_complete_envelope([])
    with pytest.raises(SchemaValidationError, match="at least one row"):
        sharding.validate_merge_envelope(envelope)
    with pytest.raises(SchemaValidationError, match="at least one row"):
        parse_merge_result_bytes(sharding.canonical_json_bytes(envelope))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("path", ""),
        ("size_bytes", -1),
        ("size_bytes", True),
        ("size_bytes", 1.0),
        ("size_bytes", "0"),
        ("sha256", "A" * 64),
        ("sha256", "0" * 63),
        ("sha256", "g" * 64),
        ("sha256", 0),
        ("state", "bogus"),
    ],
)
def test_partial_artifact_constructor_rejects_malformed_input(field: str, value: Any) -> None:
    fields: dict[str, Any] = {
        "path": "partial.tmp",
        "size_bytes": None,
        "sha256": None,
        "state": "partial_interrupted_write",
    }
    fields[field] = value
    with pytest.raises(SchemaValidationError):
        sharding.PartialArtifact(**fields)


def test_merge_input_revalidates_partial_objects_and_rejects_duplicate_paths() -> None:
    document = sharding.validate_shard_envelope(
        shard_envelope_object("shard-a", "writer-a", [_row("shard-a", "task-001")])
    )
    expectations = [make_expectation("shard-a", ["task-001"], 1)]
    mutated = sharding.PartialArtifact(
        "partial-a.tmp", None, None, "partial_interrupted_write"
    )
    object.__setattr__(mutated, "state", "bogus")
    with pytest.raises(SchemaValidationError, match="outside the control-only taxonomy"):
        merge_shard_documents([document], expectations, partial_artifacts=[mutated])

    uninitialized = object.__new__(sharding.PartialArtifact)
    with pytest.raises(SchemaValidationError, match="missing exact fields"):
        merge_shard_documents([document], expectations, partial_artifacts=[uninitialized])

    first = sharding.PartialArtifact(
        "duplicate.tmp", None, None, "partial_interrupted_write"
    )
    second = sharding.PartialArtifact(
        "duplicate.tmp", 0, None, "partial_nonregular_or_symlink"
    )
    with pytest.raises(SchemaValidationError, match="paths must be unique"):
        merge_shard_documents([document], expectations, partial_artifacts=[first, second])

    with pytest.raises(SchemaValidationError, match="PartialArtifact objects"):
        merge_shard_documents(
            [document],
            expectations,
            partial_artifacts=[{"path": "not-a-partial-object"}],
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("path", ""),
        ("size_bytes", -1),
        ("size_bytes", True),
        ("size_bytes", 1.0),
        ("size_bytes", "0"),
        ("sha256", "A" * 64),
        ("sha256", "0" * 63),
        ("sha256", "g" * 64),
        ("sha256", 0),
        ("state", "bogus"),
    ],
)
def test_merge_envelope_rejects_malformed_partial_representations(
    field: str, value: Any
) -> None:
    partial = {
        "path": "partial.tmp",
        "size_bytes": None,
        "sha256": None,
        "state": "partial_interrupted_write",
    }
    partial[field] = value
    with pytest.raises(SchemaValidationError):
        sharding.validate_merge_envelope(_manual_incomplete_envelope([partial]))


def test_merge_envelope_rejects_duplicate_partial_paths() -> None:
    partial = {
        "path": "duplicate.tmp",
        "size_bytes": None,
        "sha256": None,
        "state": "partial_interrupted_write",
    }
    with pytest.raises(SchemaValidationError, match="paths must be unique"):
        sharding.validate_merge_envelope(_manual_incomplete_envelope([partial, dict(partial)]))


def test_atomic_write_rejects_non_bytes_and_existing_symlink(tmp_path: Path) -> None:
    target = tmp_path / "artifact.json"
    with pytest.raises(SchemaValidationError, match="exact bytes"):
        sharding.atomic_write_bytes_immutable(target, bytearray(b"{}"))
    real = tmp_path / "real"
    real.write_bytes(b"occupied")
    link = tmp_path / "link"
    os.symlink(real, link)
    with pytest.raises(ImmutableArtifactError):
        sharding.atomic_write_bytes_immutable(link, b"{}")
