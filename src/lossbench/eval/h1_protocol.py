"""Is a run directory the run docs/DECISIONS.md D005 describes?

``docs/CLAIMS.md`` may mark H1 ``measured`` only from an artifact for which
``protocol_violations`` returns an empty list. The check reads files; it
calls no model and scores nothing.

What it can and cannot establish. It establishes that the artifact has the
pre-registered size and configuration, that its model ids were declared
before the run, that it is complete, single-shot and not a replay, that the
endpoint, sampling parameters and provider-reported model ids are on record,
and that the stored completions are the ones the run recorded. Since D007 it
also establishes that ``completions.jsonl`` holds exactly one row per arm,
task and trial, that its provider-failure rows agree with the H1 block, that
no arm's runner error rate is above the D007 threshold, that the H1 block
carries the D007 sensitivity analysis and tail guard, and (given ``repo``)
that the arms were declared in docs/DECISIONS.md AT THE REVISION THE RUN
RECORDED, not only in the working tree. Since D008 it also establishes that
every stated rate is a finite number equal to what ``completions.jsonl``
gives (failure rows, rows that parse, rows without an answer), that no arm's
no-answer rate is above the D008 threshold, that the H1 block carries the
D008 sensitivity analysis, that it holds exactly one pair (the two model
arms) and that its verdict counts are the counts of its pair rows. It reads
each completion to see whether it is an answer; it does not score any
against the gold, and it does not re-score the pair;
``make artifact-check`` does. It cannot
establish that the endpoint behind ``base_url`` is a language model: a
scripted server that follows the protocol passes every check here. That
remains a reviewer's job, and the recorded ``base_url``, provider model ids
and ``completions.jsonl`` are what the reviewer reads.
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

from lossbench.eval.harness import is_answer, is_blank_completion, parse_outcome
from lossbench.metrics.h1 import MAX_NO_ANSWER_RATE, MAX_RUNNER_ERROR_RATE
from lossbench.run.regimes import (
    REGIME_STAMP_KEYS,
    nested_regime_key_paths,
    oracle_free_run_metadata,
    regime_values_match,
)
from lossbench.runners.recording import COMPLETIONS_FILE, file_sha256
from lossbench.util.strict_json import strict_json_loads

DECISIONS_PATH = "docs/DECISIONS.md"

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


def declared_models_at_revision(
    repo: Path, revision: str | None
) -> tuple[list[str] | None, str | None]:
    """(declared ids, problem) read from docs/DECISIONS.md at ``revision``.

    ``problem`` is None when the file was read at that revision (the ids may
    still be None: no declaration there). When ``repo`` is not a git
    checkout the revision cannot be read at all; that returns
    ``(None, "not a git checkout")`` and the caller falls back to the
    working tree, which is all an unpacked source archive has.
    """
    def git(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(repo), *argv], capture_output=True, text=True, check=False
        )

    try:
        if git("rev-parse", "--git-dir").returncode != 0:
            return None, "not a git checkout"
    except OSError:
        return None, "not a git checkout"
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None, f"recorded git_revision {revision!r} is not a full commit id"
    shown = git("show", f"{revision}:{DECISIONS_PATH}")
    if shown.returncode != 0:
        return None, (
            f"{DECISIONS_PATH} cannot be read at the recorded revision {revision} "
            "(the commit is not in this repository)"
        )
    return declared_models(shown.stdout), None


def _exact_json_object(text: str) -> dict | None:
    """Strict oracle-free completion parse; unlike legacy, no extraction."""

    try:
        value = strict_json_loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _row_outcome(row: dict, *, exact_json: bool = False) -> tuple[bool, bool, bool]:
    """(provider failure, parsed, no answer) for one completions row.

    Stamped-current oracle-free evidence uses the strict raw-object contract;
    fully blank pre-regime evidence keeps the frozen legacy extraction parser.
    Reads the text; scores nothing.
    """
    text = row.get("text") if row.get("text_was_string", True) else None
    failed = row.get("error") is not None or is_blank_completion(text)
    if failed or not isinstance(text, str):
        parsed = None
    elif exact_json:
        parsed = _exact_json_object(text)
    else:
        parsed = parse_outcome(text)
    return failed, parsed is not None, failed or not is_answer(parsed)


def _is_rate(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _completion_violations(
    path: Path,
    model_ids: list[str],
    expected_per_arm: int,
    h1_arms: dict,
    recorded: dict,
    documented_current_regime: bool = False,
) -> list[str]:
    """Row-level checks on completions.jsonl (D007, D008). Reads, never scores."""
    out: list[str] = []
    per_arm: dict[str, int] = {}
    errors: dict[str, int] = {}
    parsed: dict[str, int] = {}
    unanswered: dict[str, int] = {}
    seen: set[tuple] = set()
    duplicates = 0
    regime_identity = tuple(key for key in REGIME_STAMP_KEYS if key != "max_steps")
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [strict_json_loads(ln) for ln in lines]
    except (OSError, ValueError):
        return [f"{COMPLETIONS_FILE} is not readable JSON lines"]
    row_has_regime_stamp = any(
        isinstance(row, dict) and any(key in row for key in regime_identity)
        for row in rows
    )
    require_current_rows = documented_current_regime or row_has_regime_stamp
    bad_regime_rows: list[int] = []
    nested_regime_rows: list[int] = []
    expected_regime = oracle_free_run_metadata(D005_MAX_STEPS)
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            return [f"{COMPLETIONS_FILE} holds a row that is not an object"]
        if nested_regime_key_paths(row):
            nested_regime_rows.append(row_index)
        if require_current_rows and not regime_values_match(row, expected_regime):
            bad_regime_rows.append(row_index)
        arm = row.get("arm")
        if not isinstance(arm, str):
            out.append(f"{COMPLETIONS_FILE} holds a row with a missing or non-string arm")
            continue
        key = (arm, row.get("task_id"), row.get("seed"), row.get("step"))
        duplicates += key in seen
        seen.add(key)
        per_arm[arm] = per_arm.get(arm, 0) + 1
        failed, parse_ok, no_answer = _row_outcome(row, exact_json=require_current_rows)
        errors[arm] = errors.get(arm, 0) + failed
        parsed[arm] = parsed.get(arm, 0) + parse_ok
        unanswered[arm] = unanswered.get(arm, 0) + no_answer
    if nested_regime_rows:
        out.append(
            f"{COMPLETIONS_FILE} holds nested regime provenance keys in "
            f"{len(nested_regime_rows)} rows (first row {nested_regime_rows[0]})"
        )
    if bad_regime_rows:
        out.append(
            f"{COMPLETIONS_FILE} holds {len(bad_regime_rows)} rows whose regime "
            "provenance is missing, partial, or not exact oracle-free single-shot "
            f"metadata (first row {bad_regime_rows[0]})"
        )
    if duplicates:
        out.append(f"{COMPLETIONS_FILE} holds {duplicates} duplicate (arm, task, seed, step) rows")
    stray = sorted(str(a) for a in per_arm if a not in model_ids)
    if stray:
        out.append(f"{COMPLETIONS_FILE} holds rows for arms that are not in the run: {stray}")
    for arm in model_ids:
        if per_arm.get(arm, 0) != expected_per_arm:
            out.append(
                f"{COMPLETIONS_FILE} holds {per_arm.get(arm, 0)} rows for {arm}; "
                f"D005 fixes {expected_per_arm} calls per arm"
            )
        stated_arm = h1_arms.get(arm) or {}
        stated = stated_arm.get("runner_errored_trials")
        if stated != errors.get(arm, 0):
            out.append(
                f"{COMPLETIONS_FILE} has {errors.get(arm, 0)} provider-failure rows for "
                f"{arm}; the H1 block states {stated}"
            )
        stated = stated_arm.get("no_answer_trials")
        if stated != unanswered.get(arm, 0):
            out.append(
                f"{COMPLETIONS_FILE} has {unanswered.get(arm, 0)} rows without an answer "
                f"for {arm}; the H1 block states {stated}"
            )
        # The stated rates must be the row counts over the D005 call count.
        for field, count in (
            ("runner_error_rate", errors.get(arm, 0)),
            ("parse_rate", parsed.get(arm, 0)),
            ("no_answer_rate", unanswered.get(arm, 0)),
        ):
            value = stated_arm.get(field)
            if _is_rate(value) and isinstance(value, (int, float)) and abs(
                value - count / expected_per_arm
            ) > 1e-9:
                out.append(
                    f"the H1 block states {field} {value:.6f} for {arm}; "
                    f"{COMPLETIONS_FILE} gives {count}/{expected_per_arm}"
                )
    if recorded.get("n_calls") != len(rows):
        out.append(
            f"{COMPLETIONS_FILE} holds {len(rows)} rows; the run recorded "
            f"{recorded.get('n_calls')} calls"
        )
    return out


def _load(path: Path) -> dict | None:
    try:
        doc = strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _regime_surfaces_stamped(runconfig: dict, leaderboard: dict, intervals: dict) -> bool:
    """Whether any flat provenance surface presents this as a stamped run."""

    identity = [key for key in REGIME_STAMP_KEYS if key != "max_steps"]
    docs = (runconfig, leaderboard, intervals)
    rows_value = leaderboard.get("models", [])
    rows = list(rows_value) if isinstance(rows_value, list) else []
    floors_value = leaderboard.get("floors", [])
    if isinstance(floors_value, list):
        rows.extend(floors_value)
    return any(key in doc for doc in docs for key in identity) or any(
        isinstance(row, dict) and any(key in row for key in identity)
        for row in rows
    )


def _nested_regime_provenance_violations(
    runconfig: dict, leaderboard: dict, intervals: dict
) -> list[str]:
    """Reject nested provenance-looking keys on H1 admission surfaces."""

    out: list[str] = []
    for name, doc in (("runconfig", runconfig), ("intervals", intervals)):
        paths = nested_regime_key_paths(doc)
        if paths:
            out.append(f"{name}.json carries nested regime provenance keys: {paths[:3]}")
    leaderboard_shell = {
        key: value for key, value in leaderboard.items() if key not in {"models", "floors"}
    }
    paths = nested_regime_key_paths(leaderboard_shell)
    if paths:
        out.append(f"leaderboard.json carries nested regime provenance keys: {paths[:3]}")
    rows_value = leaderboard.get("models", [])
    rows = list(rows_value) if isinstance(rows_value, list) else []
    floors_value = leaderboard.get("floors", [])
    if isinstance(floors_value, list):
        rows.extend(floors_value)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        paths = nested_regime_key_paths(row)
        if paths:
            out.append(
                f"leaderboard row {index} carries nested regime provenance keys: {paths[:3]}"
            )
    return out


def _regime_provenance_violations(runconfig: dict, leaderboard: dict, intervals: dict) -> list[str]:
    """Fail closed on stamped regime mismatch; immutable legacy may be blank.

    D005's historical artifact predates the stamp schema, so complete absence is
    the legacy case. Any partial or present stamp must be the exact oracle-free
    single-shot metadata, matching across the three H1 admission surfaces.
    """

    docs = {"runconfig": runconfig, "leaderboard": leaderboard, "intervals": intervals}
    rows_value = leaderboard.get("models", [])
    rows = list(rows_value) if isinstance(rows_value, list) else []
    floors_value = leaderboard.get("floors", [])
    if isinstance(floors_value, list):
        rows.extend(floors_value)
    if not _regime_surfaces_stamped(runconfig, leaderboard, intervals):
        return _nested_regime_provenance_violations(runconfig, leaderboard, intervals)
    try:
        expected = oracle_free_run_metadata(D005_MAX_STEPS)
    except (TypeError, ValueError) as exc:  # defensive; D005_MAX_STEPS is constant
        return [f"internal H1 regime expectation is invalid: {exc}"]
    out: list[str] = _nested_regime_provenance_violations(runconfig, leaderboard, intervals)
    for name, doc in docs.items():
        missing = sorted(set(REGIME_STAMP_KEYS) - set(doc))
        if missing:
            out.append(f"{name}.json has partial regime provenance: missing {missing}")
            continue
        if not regime_values_match(doc, expected):
            out.append(f"{name}.json is not exact oracle-free single-shot provenance")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if not regime_values_match(row, expected):
            out.append(f"leaderboard model row {index} regime provenance is absent or mismatched")
    return out


def protocol_violations(
    run_dir: Path, declared: list[str] | None, *, repo: Path | None = None
) -> list[str]:
    """Every way ``run_dir`` departs from D005 and D007. Empty means it conforms.

    ``declared`` is the declaration in the working tree. With ``repo`` (the
    repository root) the declaration is also read from docs/DECISIONS.md at
    ``runconfig.git_revision``, the commit the run was made from, and must
    name the same arms: a line added after the run does not count. The claims
    gate (tests/test_claims.py) always passes ``repo``.
    """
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
            if type(doc.get(key)) is not type(want) or doc.get(key) != want:
                out.append(f"{name}.{key} is {doc.get(key)!r}; D005 fixes it at {want}")
    if runconfig.get("metric_mode") != "single_shot":
        out.append("the run is retry-assisted; H1 is read from single-shot runs only")
    stamped_regime_evidence = _regime_surfaces_stamped(runconfig, leaderboard, intervals)
    out.extend(_regime_provenance_violations(runconfig, leaderboard, intervals))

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
    if repo is not None:
        at_run, problem = declared_models_at_revision(repo, runconfig.get("git_revision"))
        if problem == "not a git checkout":
            pass  # nothing to read the revision from; the working tree stands
        elif problem is not None:
            out.append(f"cannot check that the arms were declared before the run: {problem}")
        elif at_run is None:
            out.append(
                f"no 'H1-RUN-MODELS:' line in {DECISIONS_PATH} at the recorded revision "
                f"{runconfig.get('git_revision')}: the arms were declared after the run"
            )
        elif sorted(at_run) != sorted(model_ids):
            out.append(
                f"model arms {model_ids} are not the arms declared at the recorded "
                f"revision ({at_run})"
            )

    classes = intervals.get("arm_class") or {}
    for arm in model_ids:
        if classes.get(arm) != MODEL_ARM_CLASS:
            out.append(f"arm {arm} has class {classes.get(arm)!r}, not {MODEL_ARM_CLASS!r}")
    h1 = intervals.get("h1") or {}
    if h1.get("evidence") != "model" or h1.get("status") != "tested":
        out.append("the H1 block is not a tested model-evidence block")
    if h1.get("n_tasks") != D005_N_TASKS or h1.get("trials") != D005_TRIALS:
        out.append("the H1 block was not computed on the D005 suite size and trials")
    pairs = h1.get("pairs")
    pairs = pairs if isinstance(pairs, list) else []
    pairs = [p for p in pairs if isinstance(p, dict)]
    # D008: the counts are read off the pair rows, never taken on trust.
    counted = {
        f"n_{verdict}": sum(p.get("verdict") == verdict for p in pairs)
        for verdict in ("supported", "not_observed", "no_verdict", "ineligible")
    }
    for key, count in counted.items():
        if type(h1.get(key)) is not int or h1.get(key) != count:
            out.append(
                f"the H1 block states {key} = {h1.get(key)!r}; its pair rows give {count}"
            )
    pair_arms = [sorted(str(p.get(k)) for k in ("arm_a", "arm_b")) for p in pairs]
    if pair_arms != [sorted(str(a) for a in model_ids)]:
        out.append(
            f"the H1 block holds pairs {pair_arms}; D005 has exactly one, the two model arms"
        )
    if counted["n_supported"] + counted["n_not_observed"] < 1:
        out.append("no pair reached a verdict (supported or not observed)")
    for arm in model_ids:
        row = (h1.get("arms") or {}).get(arm) or {}
        if "runner_error_rate" not in row or "parse_rate" not in row:
            out.append(f"the H1 block carries no runner error rate or parse rate for {arm}")
            continue
        if "no_answer_rate" not in row:
            out.append(f"the H1 block carries no D008 no-answer rate for {arm}")
        for field in ("runner_error_rate", "parse_rate", "no_answer_rate"):
            if field in row and not _is_rate(row[field]):
                out.append(
                    f"the {field.replace('_', ' ')} for {arm} is not a number between "
                    f"0 and 1: {row[field]!r}"
                )
        rate = row["runner_error_rate"]
        if _is_rate(rate) and isinstance(rate, (int, float)) and rate > MAX_RUNNER_ERROR_RATE:
            out.append(
                f"runner error rate for {arm} is {rate:.4f}, above the D007 threshold "
                f"{MAX_RUNNER_ERROR_RATE}: its errors are not all the model's"
            )
        rate = row.get("no_answer_rate")
        if _is_rate(rate) and isinstance(rate, (int, float)) and rate > MAX_NO_ANSWER_RATE:
            out.append(
                f"no-answer rate for {arm} is {rate:.4f}, above the D008 threshold "
                f"{MAX_NO_ANSWER_RATE}: its errors may not all be the model's"
            )
    # D007: the block must come from the rule that carries the runner-error
    # sensitivity analysis and the tail guard; an older block has neither.
    if h1.get("max_runner_error_rate") != MAX_RUNNER_ERROR_RATE:
        out.append("the H1 block does not state the D007 runner error threshold")
    # D008: ... and the no-answer threshold and sensitivity analysis.
    if h1.get("max_no_answer_rate") != MAX_NO_ANSWER_RATE:
        out.append("the H1 block does not state the D008 no-answer threshold")
    if h1.get("no_answer_sensitivity") != "computed":
        out.append("the H1 block does not carry the D008 no-answer sensitivity analysis")
    for pair in pairs:
        name = f"{pair.get('arm_a')} vs {pair.get('arm_b')}"
        for key, label, entry in (
            ("runner_error_sensitivity", "runner-error", "D007"),
            ("no_answer_sensitivity", "no-answer", "D008"),
        ):
            sens = pair.get(key)
            if not isinstance(sens, dict) or "dropped_tasks" not in sens:
                out.append(f"pair {name} carries no {entry} {label} sensitivity analysis")
            elif pair.get("verdict") in ("supported", "not_observed") and sens.get(
                "verdict"
            ) != pair.get("verdict"):
                out.append(
                    f"pair {name} is {pair.get('verdict')} but its {label} sensitivity "
                    f"analysis says {sens.get('verdict')}"
                )
        for pid, cell in (pair.get("profiles") or {}).items():
            guard = cell.get("tail_guard") if isinstance(cell, dict) else None
            if not isinstance(guard, dict) or "clears" not in guard:
                out.append(f"pair {name}, {pid}: no D007 tail guard on record")
            elif cell.get("flip") and not guard["clears"]:
                out.append(f"pair {name}, {pid}: flip is set but the tail guard does not clear")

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
    if completions.exists():
        out.extend(
            _completion_violations(
                completions,
                list(model_ids),
                D005_N_TASKS * D005_TRIALS * D005_MAX_STEPS,
                h1.get("arms") or {},
                endpoint.get("completions") or {},
                stamped_regime_evidence,
            )
        )
    return out


__all__ = [
    "D005_MAX_STEPS",
    "D005_N_MODEL_ARMS",
    "D005_N_TASKS",
    "D005_SEED",
    "D005_TRIALS",
    "declared_models",
    "declared_models_at_revision",
    "protocol_violations",
]
