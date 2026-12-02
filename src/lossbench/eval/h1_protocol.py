"""Is a run directory the run docs/DECISIONS.md D005 describes?

``docs/CLAIMS.md`` may mark H1 ``measured`` only from an artifact for which
``protocol_violations`` returns an empty list. The check reads files; it
calls no model and scores nothing.

What it can and cannot establish. It establishes that the artifact has the
pre-registered size and configuration, that its model ids were declared
before the run, that it is complete, single-shot and not a replay, that the
endpoint, sampling parameters and provider-reported model ids are on record,
and that the stored completions are the ones the run recorded. It cannot
establish that the endpoint behind ``base_url`` is a language model: a
scripted server that follows the protocol passes every check here. That
remains a reviewer's job, and the recorded ``base_url``, provider model ids
and ``completions.jsonl`` are what the reviewer reads.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from lossbench.runners.recording import COMPLETIONS_FILE, file_sha256

# docs/DECISIONS.md D005.
D005_SEED = 7
D005_N_TASKS = 3000
D005_TRIALS = 1
D005_MAX_STEPS = 1
D005_N_MODEL_ARMS = 2
MODEL_ARM_CLASS = "llm_endpoint"
REAL_RUNNER = "openai_compat"

# The line a decision entry uses to name the two arms before the first call.
DECLARATION_RE = re.compile(r"^H1-RUN-MODELS:\s*(.+?)\s*$", re.M)


def declared_models(decisions_text: str) -> list[str] | None:
    """Model ids declared for the D005 run, or None if none are declared.

    The last ``H1-RUN-MODELS:`` line wins, so a later decision entry can
    replace an arm (D005 allows one replacement after the smoke).
    """
    found = DECLARATION_RE.findall(decisions_text)
    if not found:
        return None
    ids = [part.strip().strip("`") for part in found[-1].split(",")]
    return [i for i in ids if i]


def _load(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def protocol_violations(run_dir: Path, declared: list[str] | None) -> list[str]:
    """Every way ``run_dir`` departs from D005. Empty means it conforms."""
    run_dir = Path(run_dir)
    leaderboard = _load(run_dir / "leaderboard.json")
    runconfig = _load(run_dir / "runconfig.json")
    intervals = _load(run_dir / "intervals.json")
    if leaderboard is None or runconfig is None or intervals is None:
        return ["leaderboard.json, runconfig.json or intervals.json is missing or unreadable"]
    out: list[str] = []

    for name, doc in (("leaderboard", leaderboard), ("runconfig", runconfig),
                      ("intervals", intervals)):
        if doc.get("runner") != REAL_RUNNER:
            out.append(f"{name}.runner is {doc.get('runner')!r}, not {REAL_RUNNER!r}")
    if leaderboard.get("partial"):
        out.append("the run is partial (stub or budget-aborted)")
    if runconfig.get("git_dirty") is not False:
        out.append("the run was not made from a clean, recorded git revision")

    expected = {
        "seed": D005_SEED,
        "n_tasks": D005_N_TASKS,
        "trials": D005_TRIALS,
        "max_steps": D005_MAX_STEPS,
    }
    for key, want in expected.items():
        for name, doc in (("runconfig", runconfig), ("leaderboard", leaderboard)):
            if doc.get(key) != want:
                out.append(f"{name}.{key} is {doc.get(key)!r}; D005 fixes it at {want}")
    if runconfig.get("metric_mode") != "single_shot":
        out.append("the run is retry-assisted; H1 is read from single-shot runs only")

    model_ids = runconfig.get("model_ids") or []
    scored = [row.get("model_id") for row in leaderboard.get("models", [])]
    if len(model_ids) != D005_N_MODEL_ARMS:
        out.append(f"{len(model_ids)} model arms; D005 fixes {D005_N_MODEL_ARMS}")
    if scored != model_ids:
        out.append("the leaderboard does not score exactly the configured model arms")
    if declared is None:
        out.append(
            "no 'H1-RUN-MODELS:' line in docs/DECISIONS.md: the arms were not "
            "declared before the run"
        )
    elif sorted(declared) != sorted(model_ids):
        out.append(f"model arms {model_ids} are not the declared arms {declared}")

    classes = intervals.get("arm_class") or {}
    for arm in model_ids:
        if classes.get(arm) != MODEL_ARM_CLASS:
            out.append(f"arm {arm} has class {classes.get(arm)!r}, not {MODEL_ARM_CLASS!r}")
    h1 = intervals.get("h1") or {}
    if h1.get("evidence") != "model" or h1.get("status") != "tested":
        out.append("the H1 block is not a tested model-evidence block")
    if h1.get("n_tasks") != D005_N_TASKS or h1.get("trials") != D005_TRIALS:
        out.append("the H1 block was not computed on the D005 suite size and trials")
    if h1.get("n_supported", 0) + h1.get("n_not_observed", 0) < 1:
        out.append("no pair reached a verdict (supported or not observed)")
    for arm in model_ids:
        row = (h1.get("arms") or {}).get(arm) or {}
        if "runner_error_rate" not in row or "parse_rate" not in row:
            out.append(f"the H1 block carries no runner error rate or parse rate for {arm}")

    endpoint = runconfig.get("endpoint")
    if not isinstance(endpoint, dict):
        out.append("runconfig records no endpoint block")
        return out
    if not endpoint.get("base_url"):
        out.append("runconfig.endpoint records no base_url")
    for key in ("temperature", "max_tokens"):
        if key not in endpoint:
            out.append(f"runconfig.endpoint does not record {key}")
    provider = endpoint.get("provider_model_ids") or {}
    for arm in model_ids:
        if not provider.get(arm):
            out.append(f"no provider-reported model id on record for {arm}")
    completions = run_dir / COMPLETIONS_FILE
    recorded = (endpoint.get("completions") or {}).get("sha256")
    if not completions.exists():
        out.append(f"{COMPLETIONS_FILE} is not in the run directory")
    elif not recorded or file_sha256(completions) != recorded:
        out.append(f"{COMPLETIONS_FILE} does not match the hash the run recorded")
    return out


__all__ = [
    "D005_MAX_STEPS",
    "D005_N_MODEL_ARMS",
    "D005_N_TASKS",
    "D005_SEED",
    "D005_TRIALS",
    "declared_models",
    "protocol_violations",
]
