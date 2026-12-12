"""H1 validity annex: is a verdict about competence, or about output format?

Declared in docs/DECISIONS.md D011 before any seed-7 model call. It reads a
finished real run (``runconfig.json`` and ``completions.jsonl``) and writes
figures that sit BESIDE the H1 verdict. It never changes the verdict: that
is the ``h1`` block of ``intervals.json``, from the frozen scorer.

What it reports, per run:

- ``strict``: each model arm's pass rate and loss under the frozen scorer,
  recomputed from the completions (it must equal the run's own figures).
- ``lenient``: the same under a reading that changes representation only.
  It is ``format_audit``'s lenient reading (single-quoted objects, letter
  case, "true"/"false", "null") plus one more step: a bare word written as
  a value (``"verdict": EXCEPTION``) is put in quotes before parsing. The
  D002 rule is then applied to the lenient error vectors with the same
  resamples; that verdict is ``lenient.h1_verdict``.
- ``format_robust``: true when the strict and lenient verdicts are the same
  word. A ``supported`` verdict that is not format robust is reported as
  format sensitive wherever it is quoted.
- ``comparator``: the zero-parameter lookup table
  (``runners.comparators.CheapLookupRunner``) and the three reference arms
  on the same tasks, in the same table as the model arms.
- ``by_domain``: strict and lenient pass rates per domain.

    python -m lossbench.scoring.h1_validity RUN_DIR
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lossbench.costs.registry import load_cost_profile
from lossbench.eval import EvalHarness
from lossbench.eval.harness import domain_verifier, is_answer, is_blank_completion, parse_outcome
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import pinned_prompt_version
from lossbench.metrics.h1 import H1_PROFILES, MODEL_CLASSES, h1_report
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.runners.comparators import CheapLookupRunner
from lossbench.runners.floors import FLOOR_ARMS, make_floor_runner
from lossbench.schema import Task
from lossbench.scoring.format_audit import lenient_parse, normalize_outcome
from lossbench.util.strict_json import strict_json_loads

LABEL = (
    "validity annex declared in D011 before the run; reported beside the H1 "
    "verdict and never in place of it"
)
PROFILES = ("flat", *H1_PROFILES)
_JSON_WORDS = frozenset({"true", "false", "null"})
# A value position holding a bare word: after a colon, before a comma, a
# closing brace or a line end. Words JSON already knows are left alone.
_BARE_VALUE_RE = re.compile(r'(:\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*(?:,|\}|\n|$))')


def quote_bare_words(text: str) -> str:
    """Put a bare word in a value position in double quotes. Guesses nothing:
    the word is kept as written, and the verifier still has to accept it."""

    def repl(match: re.Match) -> str:
        word = match.group(2)
        if word in _JSON_WORDS:
            return match.group(0)
        return f'{match.group(1)}"{word}"{match.group(3)}'

    return _BARE_VALUE_RE.sub(repl, text)


def strict_pass(task: Task, row: Mapping[str, Any]) -> tuple[bool, bool]:
    """(passed, no answer) under the frozen scorer's reading."""
    text = row.get("text") if row.get("text_was_string", True) else None
    if row.get("error") is not None or is_blank_completion(text):
        return False, True
    if not isinstance(text, str):  # is_blank_completion already excludes this
        return False, True
    parsed = parse_outcome(text)
    if not isinstance(parsed, dict) or not is_answer(parsed):
        return False, True
    return bool(domain_verifier(task, parsed)), False


def lenient_pass(task: Task, row: Mapping[str, Any]) -> tuple[bool, bool]:
    """(passed, no answer) under the lenient reading. Strict passes stay passes."""
    passed, unanswered = strict_pass(task, row)
    if passed:
        return True, False
    text = row.get("text") if row.get("text_was_string", True) else None
    if row.get("error") is not None or is_blank_completion(text):
        return False, True
    if not isinstance(text, str):  # is_blank_completion already excludes this
        return False, True
    for candidate in (text, quote_bare_words(text)):
        parsed = lenient_parse(candidate)
        if isinstance(parsed, dict) and is_answer(parsed):
            return bool(domain_verifier(task, normalize_outcome(task.domain, parsed))), False
    return False, unanswered


def _reference_errors(arm: str, tasks: list[Task]) -> list[bool]:
    errors: list[bool] = []
    for domain in DOMAINS:
        subset = [t for t in tasks if t.domain == domain]
        runner = (
            CheapLookupRunner(domain) if arm == "cheap_lookup" else make_floor_runner(arm, domain)
        )
        results = EvalHarness(runner, max_steps=1).run_suite(subset, trials=1, seed=1)
        errors += [not r.success for r in results]
    return errors


def reference_errors(arm: str, tasks: list[Task]) -> list[bool]:
    """Reference-arm errors on the supplied ordered tasks, with zero model calls."""

    return _reference_errors(arm, tasks)


def _arm_row(errors: list[bool], tasks: list[Task]) -> dict[str, Any]:
    severities = [t.severity for t in tasks]
    return {
        "pass_rate": 1.0 - sum(errors) / len(errors),
        "errors": int(sum(errors)),
        "critical_errors": sum(
            1 for e, s in zip(errors, severities, strict=True) if e and s.value == "CRITICAL"
        ),
        "loss": {
            p: severity_weighted_loss(errors, severities, load_cost_profile(p)) for p in PROFILES
        },
        "pass_rate_by_domain": {
            d: 1.0
            - sum(e for e, t in zip(errors, tasks, strict=True) if t.domain == d)
            / max(1, sum(t.domain == d for t in tasks))
            for d in DOMAINS
        },
    }


def _verdict(
    errors: dict[str, list[bool]],
    no_answer: dict[str, list[bool]],
    floor_errors: list[bool],
    tasks: list[Task],
) -> dict[str, Any]:
    arms = list(errors)
    diagnostics = {
        a: {
            "runner_error_rate": 0.0,
            "runner_errored_trials": 0,
            "parse_rate": 1.0 - sum(no_answer[a]) / len(tasks),
            "no_answer_rate": sum(no_answer[a]) / len(tasks),
            "no_answer_trials": int(sum(no_answer[a])),
        }
        for a in arms
    }
    report = h1_report(
        {a: [float(e) for e in errors[a]] for a in arms},
        {a: MODEL_CLASSES[0] for a in arms},
        [t.severity for t in tasks],
        [t.domain for t in tasks],
        {p: load_cost_profile(p) for p in H1_PROFILES},
        1.0 - sum(floor_errors) / len(floor_errors),
        arm_diagnostics=diagnostics,
        runner_errors={a: [False] * len(tasks) for a in arms},
        no_answer=no_answer,
    )
    pair = report["pairs"][0] if report["pairs"] else {}
    return {
        "verdict": pair.get("verdict"),
        "verdict_reason": pair.get("verdict_reason"),
        "error_rate_diff": pair.get("error_rate_diff"),
        "error_rate_diff_ci": pair.get("error_rate_diff_ci"),
        "profiles": {
            name: {k: cell.get(k) for k in ("loss_diff", "loss_diff_ci", "p_flip_holm", "flip")}
            for name, cell in (pair.get("profiles") or {}).items()
        },
    }


def load_suite_tasks(config: Mapping[str, Any]) -> list[Task]:
    """Regenerate the suite under the prompt version its runconfig recorded.

    A missing key is the pre-D011 historical encoding of prompt version 1.
    The pin is mandatory replay provenance: the current default version must
    never rewrite the prompt condition of a stored-completion artifact.
    """

    recorded = config.get("prompt_version", 1)
    if type(recorded) is not int:
        raise ValueError(f"runconfig prompt_version must be an integer, got {recorded!r}")
    tasks: list[Task] = []
    with pinned_prompt_version(recorded):
        for domain in DOMAINS:
            tasks += generate_suite(
                domain, seed=int(config["seed"]), n_tasks=int(config["n_tasks"]) // len(DOMAINS)
            )
    return tasks


def annex(run_dir: Path) -> dict[str, Any]:
    """The validity annex of one real run directory."""
    config = strict_json_loads((run_dir / "runconfig.json").read_text())
    tasks = load_suite_tasks(config)
    by_id = {t.id: i for i, t in enumerate(tasks)}
    rows: dict[str, list[Mapping[str, Any] | None]] = {
        arm: [None] * len(tasks) for arm in config["model_ids"]
    }
    for line in (run_dir / "completions.jsonl").read_text().splitlines():
        if line.strip():
            row = strict_json_loads(line)
            rows[row["arm"]][by_id[row["task_id"]]] = row
    missing = {arm: sum(r is None for r in arm_rows) for arm, arm_rows in rows.items()}
    if any(missing.values()):
        raise ValueError(f"completions missing for tasks: {missing}")
    readings: dict[str, dict[str, Any]] = {}
    for name, reader in (("strict", strict_pass), ("lenient", lenient_pass)):
        errors, unanswered = {}, {}
        for arm, arm_rows in rows.items():
            if any(row is None for row in arm_rows):  # completeness checked above
                raise AssertionError("completion coverage check was bypassed")
            complete_rows = [row for row in arm_rows if row is not None]
            scored = [reader(t, r) for t, r in zip(tasks, complete_rows, strict=True)]
            errors[arm] = [not ok for ok, _ in scored]
            unanswered[arm] = [na for _, na in scored]
        readings[name] = {"errors": errors, "no_answer": unanswered}
    reference = {arm: _reference_errors(arm, tasks) for arm in (*FLOOR_ARMS, "cheap_lookup")}
    out: dict[str, Any] = {
        "label": LABEL,
        "run_id": config.get("run_id"),
        "seed": config["seed"],
        "n_tasks": len(tasks),
        "prompt_version": config.get("prompt_version", 1),
        "comparator": {arm: _arm_row(errs, tasks) for arm, errs in reference.items()},
    }
    for name, reading in readings.items():
        out[name] = {
            "arms": {
                arm: {
                    **_arm_row(reading["errors"][arm], tasks),
                    "no_answer": int(sum(reading["no_answer"][arm])),
                }
                for arm in rows
            },
        }
        if len(rows) == 2:
            out[name]["h1"] = _verdict(
                reading["errors"], reading["no_answer"], reference["modal_constant"], tasks
            )
    out["format_only_rescued"] = {
        arm: out["strict"]["arms"][arm]["errors"] - out["lenient"]["arms"][arm]["errors"]
        for arm in rows
    }
    if len(rows) == 2:
        out["format_robust"] = out["strict"]["h1"]["verdict"] == out["lenient"]["h1"]["verdict"]
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    print(json.dumps(annex(Path(args[0])), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
