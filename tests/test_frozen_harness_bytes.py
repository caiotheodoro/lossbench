import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FREEZE = (
    REPO
    / "experiments/hsr_micro_v1/results"
    / "model_hsr_micro_v1_qwen15_r45_corrective/protocol_freeze.json"
)


def test_hsr_r45_harness_files_still_match_their_freeze():
    record = json.loads(FREEZE.read_text())["harness_files"]
    drift = [
        p
        for p, rec in record.items()
        if hashlib.sha256((REPO / p).read_bytes()).hexdigest() != rec["sha256"]
    ]
    assert drift == [], f"frozen harness bytes changed without a dated decision: {drift}"
