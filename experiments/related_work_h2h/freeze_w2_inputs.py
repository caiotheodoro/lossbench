"""One-time author of the frozen W2 trained-classifier control inputs.

This command is pre-merge input authoring, not artifact reproduction. It
refits the sklearn controls on the machine that runs it; the reproduction
path intentionally loads the committed JSON instead, because those fits are
platform-sensitive. Do not rerun to "repair" a reproduction mismatch after
outcomes are inspected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy
import sklearn

from experiments.h1_control.run import FROZEN
from experiments.related_work_h2h.run import OUT, _train_w2_classifier_rows

ROOT = Path(__file__).resolve().parents[2]
TARGET = OUT / "w2_d003_frozen_inputs.json"


def build_payload() -> dict:
    trained = _train_w2_classifier_rows()
    tasks = trained["tasks"]
    rows = []
    for arm, records in trained["arms"].items():
        for i, record in enumerate(records):
            rows.append(
                {
                    "arm": arm,
                    "task_index": i,
                    "task_id": record["task"].id,
                    "answer": record["parsed"],
                    "error": bool(record["error"]),
                    "pred_severity": record["pred_severity"].value,
                }
            )
    task_rows = []
    for i, task in enumerate(tasks):
        task_rows.append(
            {
                "task_index": i,
                "task_id": task.id,
                "domain": task.domain,
                "severity": task.severity.value,
                "signature": task.signature,
                "prompt_sha256": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
            }
        )
    return {
        "schema": "lossbench.related-work-h2h-w2-inputs.v1",
        "status": "frozen_control_inputs",
        "label": (
            "frozen D003 trained-local classifier outputs; control-only inputs, "
            "not model evidence"
        ),
        "frozen": dict(FROZEN),
        "generation": {
            "command": "uv run python -m experiments.related_work_h2h.freeze_w2_inputs",
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": numpy.__version__,
            "h1_control_sha256": hashlib.sha256(
                (ROOT / "experiments/h1_control/run.py").read_bytes()
            ).hexdigest(),
            "note": (
                "One-time pre-merge freeze of classifier control outputs. Artifact reproduction "
                "loads these frozen rows; it does not retrain classifiers."
            ),
        },
        "tasks": task_rows,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
            "--force", action="store_true", help="overwrite the existing frozen input file"
        )
    args = parser.parse_args()
    if TARGET.exists() and not args.force:
        raise SystemExit(
            f"refusing to overwrite {TARGET}; pass --force only before outcome inspection"
        )
    rendered = json.dumps(build_payload(), sort_keys=True, separators=(",", ":")) + "\n"
    TARGET.write_text(rendered, encoding="utf-8")
    print(f"wrote {TARGET} ({len(rendered.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
