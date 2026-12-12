"""Zero-inference tests for control-only evidence-chain machinery.

The chains here link only synthetic local fixture bytes. They are not endpoint
attestations, run evidence, smoke evidence, or measurement evidence.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from lossbench.run.evidence_chain import (
    CONTROL_ONLY_CHAIN_SCHEMA,
    GENESIS_HASH,
    EvidenceChainError,
    append_event,
    audit_fact_consistency,
    build_chain,
    chain_bytes,
    empty_chain,
    link_shard_artifact,
    parse_chain_bytes,
    validate_chain,
    validate_event,
    verify_chain,
    verify_shard_artifact_link,
)
from lossbench.run.sharding import shard_envelope_bytes


def test_chain_build_append_verify_and_byte_reproduction() -> None:
    entries = [
        ("shard_planned", "shard-a", {"rows": 2}),
        ("merge_planned", "merge-a", {"shards": ["shard-a", "shard-b"]}),
    ]
    chain = build_chain(entries)
    verify_chain(chain)
    assert chain["schema"] == CONTROL_ONLY_CHAIN_SCHEMA
    assert chain["control_only"] is True
    assert chain["event_count"] == 2
    assert chain["events"][0]["previous_hash"] == GENESIS_HASH
    assert chain["head_hash"] != GENESIS_HASH

    encoded = chain_bytes(chain)
    assert encoded == chain_bytes(chain)
    assert parse_chain_bytes(encoded) == validate_chain(chain)

    before = copy.deepcopy(chain)
    extended = append_event(chain, "merge_written", "merge-a", {"complete": True})
    assert chain == before
    assert extended["event_count"] == 3
    assert extended["head_hash"] != chain["head_hash"]
    verify_chain(extended)


def test_tampered_index_link_head_or_schema_fails_closed() -> None:
    chain = build_chain([("fact", "subject-a", {"value": 1})])
    mutated = copy.deepcopy(chain)
    mutated["events"][0]["index"] = 1
    with pytest.raises(EvidenceChainError, match="position"):
        verify_chain(mutated)

    mutated = copy.deepcopy(chain)
    mutated["events"][0]["previous_hash"] = "1" * 64
    with pytest.raises(EvidenceChainError, match="previous_hash"):
        verify_chain(mutated)

    mutated = copy.deepcopy(chain)
    mutated["head_hash"] = "1" * 64
    with pytest.raises(EvidenceChainError, match="head_hash"):
        verify_chain(mutated)

    mutated = copy.deepcopy(chain)
    mutated["control_only"] = False
    with pytest.raises(EvidenceChainError, match="exactly true"):
        verify_chain(mutated)

    mutated = copy.deepcopy(chain)
    mutated["unexpected"] = "attacker-field"
    with pytest.raises(EvidenceChainError, match="keys mismatch"):
        verify_chain(mutated)


def test_chain_json_admission_rejects_duplicate_nonfinite_depth_and_bool_int() -> None:
    with pytest.raises(EvidenceChainError, match="duplicate JSON object key"):
        parse_chain_bytes(b'{"a":1,"a":2}')
    with pytest.raises(EvidenceChainError, match="non-finite JSON constant"):
        parse_chain_bytes(b'{"a":Infinity}')

    payload: dict[str, Any] = {"value": 0}
    cursor = payload
    for _ in range(40):
        cursor["nested"] = {}
        cursor = cursor["nested"]
    with pytest.raises(EvidenceChainError, match="exceeds maximum JSON depth"):
        append_event(empty_chain(), "fact", "subject-a", payload)

    with pytest.raises(EvidenceChainError, match="exact integer"):
        validate_event(
            {
                "index": False,
                "kind": "fact",
                "subject_id": "subject-a",
                "payload": {},
                "previous_hash": GENESIS_HASH,
            }
        )
    with pytest.raises(EvidenceChainError, match="finite JSON number"):
        append_event(empty_chain(), "fact", "subject-a", {"value": float("nan")})
    with pytest.raises(EvidenceChainError, match="keys mismatch"):
        validate_event(
            {
                "index": 0,
                "kind": "fact",
                "subject_id": "subject-a",
                "payload": {},
                "previous_hash": GENESIS_HASH,
                "extra": None,
            }
        )


def test_fact_consistency_audit_detects_exact_duplicates_and_contradictions() -> None:
    chain = build_chain(
        [
            ("fact", "subject-a", {"value": 1}),
            ("fact", "subject-a", {"value": 1}),
            ("fact", "subject-b", {"value": 1}),
            ("fact", "subject-b", {"value": 2}),
        ]
    )
    defects = audit_fact_consistency(chain)
    assert [defect["kind"] for defect in defects] == ["duplicate_fact", "contradictory_fact"]
    assert defects[0]["subject_id"] == "subject-a"
    assert defects[1]["subject_id"] == "subject-b"
    verify_chain(chain)


def test_shard_artifact_link_verifies_hash_and_length_exactly() -> None:
    artifact = shard_envelope_bytes(
        "shard-a",
        "writer-a",
        [
            {
                "shard_id": "shard-a",
                "task_id": "task-001",
                "row_index": 0,
                "payload": {"value": "ok"},
            }
        ],
    )
    chain = link_shard_artifact(empty_chain(), "shard-a", artifact)
    verify_shard_artifact_link(chain, "shard-a", artifact)

    with pytest.raises(EvidenceChainError, match="hash mismatch"):
        verify_shard_artifact_link(chain, "shard-a", artifact + b"x")
    with pytest.raises(EvidenceChainError, match="exactly one"):
        verify_shard_artifact_link(empty_chain(), "shard-a", artifact)

    duplicated = link_shard_artifact(chain, "shard-a", artifact)
    with pytest.raises(EvidenceChainError, match="exactly one"):
        verify_shard_artifact_link(duplicated, "shard-a", artifact)
    assert any(defect["kind"] == "duplicate_fact" for defect in audit_fact_consistency(duplicated))

    tampered = copy.deepcopy(chain)
    tampered["events"][0]["payload"]["byte_length"] = len(artifact) + 1
    # Repairing the head hash is intentionally impossible without recomputing the chain,
    # so this mutation is already rejected as a hash-link failure.
    with pytest.raises(EvidenceChainError, match="head_hash"):
        verify_shard_artifact_link(tampered, "shard-a", artifact)


def test_chain_bytes_are_stable_json_and_do_not_depend_on_input_order() -> None:
    payload_a = {"z": 1, "a": [True, None, 2]}
    payload_b = {"a": [True, None, 2], "z": 1}
    chain_a = build_chain([("fact", "subject-a", payload_a)])
    chain_b = build_chain([("fact", "subject-a", payload_b)])
    assert chain_bytes(chain_a) == chain_bytes(chain_b)
    decoded = json.loads(chain_bytes(chain_a).decode("utf-8"))
    assert list(decoded.keys()) == sorted(decoded.keys())
