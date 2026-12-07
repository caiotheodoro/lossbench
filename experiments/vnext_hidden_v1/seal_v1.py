"""Seal D034 evidence after scoring by refreshing anchors and manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot_v1 import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    utc_now,
    verify_chain,
)  # noqa: E402
from experiments.vnext_hidden_v1.preflight_v1 import build_manifest  # noqa: E402

CHAIN_FILES = (
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "completions_health.jsonl",
    "completions_eval.jsonl",
    "completions_repeat.jsonl",
    "dispatch_accounting.jsonl",
    "cap_terminal_rows.jsonl",
)


def seal(evidence: Path) -> dict:
    heads = {}
    for name in CHAIN_FILES:
        path = evidence / name
        if path.exists():
            ok, head = verify_chain(read_jsonl(path))
            if not ok:
                raise SystemExit(f"hash chain {name} failed before sealing: {head}")
            heads[name] = head
    anchors = {
        "schema_version": "d034-evidence-anchors-v1",
        "created_at": utc_now(),
        "freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json"),
        "chain_heads": heads,
        "anchor_meaning": "procedural checkpoint anchored to the external freeze object; not protection against a motivated pre-anchor operator",
    }
    atomic_write_json(evidence / "evidence_anchors.json", anchors)
    manifest = build_manifest(evidence)
    atomic_write_json(evidence / "artifact_manifest.json", manifest)
    supermanifest = {
        "schema_version": "d034-artifact-supermanifest-v1",
        "artifact_manifest_sha256": sha256_file(evidence / "artifact_manifest.json"),
        "evidence_anchors_sha256": sha256_file(evidence / "evidence_anchors.json"),
        "evidence_file_count": len(manifest["files"]),
        "created_at": utc_now(),
    }
    atomic_write_json(evidence / "artifact_supermanifest.json", supermanifest)
    return supermanifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    result = seal(args.evidence)
    print({"artifact_manifest_sha256": result["artifact_manifest_sha256"]})


if __name__ == "__main__":
    main()
