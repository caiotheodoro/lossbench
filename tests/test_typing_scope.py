import hashlib
import json
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FREEZE = (
    REPO
    / "experiments/hsr_micro_v1/results"
    / "model_hsr_micro_v1_qwen15_r45_corrective/protocol_freeze.json"
)


def test_mypy_exemptions_are_exactly_the_matching_frozen_src_files():
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    exempt = {
        module
        for override in cfg["tool"]["mypy"]["overrides"]
        if override.get("ignore_errors")
        for module in override["module"]
    }
    frozen = json.loads(FREEZE.read_text())["harness_files"]
    matching = {
        path
        for path, rec in frozen.items()
        if path.startswith("src/lossbench/")
        and hashlib.sha256((REPO / path).read_bytes()).hexdigest() == rec["sha256"]
    }
    as_modules = {p[len("src/") : -len(".py")].replace("/", ".") for p in matching}
    # audit_verifier_v1 is the post hoc D036 successor prototype rather than a
    # byte-matching HSR freeze file. It is excluded under the same do-not-edit
    # governance hold because mypy reports four errors there (recorded in the
    # implementation report) and a maintainer must decide whether to repair it.
    assert exempt == as_modules | {"lossbench.vnext.audit_verifier_v1"}
