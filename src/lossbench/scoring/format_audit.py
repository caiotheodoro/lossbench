"""Format audit: how many scored failures are format, not judgement.

The scorer compares enum strings and booleans exactly (frozen protocol), so
`"match"` for `"MATCH"` or `"true"` for `true` is scored wrong. That would
confound a model's formatting with its competence. This module re-reads
completions under a lenient reading and sorts every completion into one of:

- ``pass_strict``: the scorer passed it.
- ``format_only``: the scorer failed it, the lenient reading passes it.
- ``wrong``: an answer that fails under both readings.
- ``no_answer``: nothing that reads as an answer under either reading.

The lenient reading changes representation only: it never guesses a value.
It (1) accepts a Python-literal object (single quotes) where JSON fails,
(2) strips and upper/lower-cases enum strings to the one allowed value they
equal case-insensitively, (3) reads the strings "null"/"none"/"" as null for
keys whose gold value can be null, and (4) reads "true"/"false" as booleans.

The audit is a diagnostic. It does not feed the leaderboard or the H1 block
(docs/DECISIONS.md D009); a result computed from it is post hoc.

    python -m lossbench.scoring.format_audit RUN_DIR
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from lossbench.eval.harness import (
    _first_object,
    domain_verifier,
    is_answer,
    is_blank_completion,
    parse_outcome,
)
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import OUTPUT_SCHEMAS
from lossbench.schema import Task
from lossbench.util.strict_json import strict_json_loads

CATEGORIES = ("pass_strict", "format_only", "wrong", "no_answer")
_NULL_STRINGS = frozenset({"null", "none", ""})
_BOOL_STRINGS = {"true": True, "false": False}


def lenient_parse(text: Any) -> dict[str, Any] | None:
    """The scorer's parse, then a Python-literal parse of the first object."""
    if is_blank_completion(text):
        return None
    parsed = parse_outcome(text)
    if parsed is not None:
        return parsed
    candidate = _first_object(text.split("</think>")[-1])
    if not candidate:
        return None
    try:
        value = ast.literal_eval(candidate)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def normalize_outcome(domain: str, outcome: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite representation only; an unrecognised value is left as it is."""
    schema = OUTPUT_SCHEMAS.get(domain, {})
    result: dict[str, Any] = {}
    for key, value in outcome.items():
        allowed = schema.get(key)
        if isinstance(value, str):
            stripped = value.strip()
            folded = stripped.casefold()
            if allowed is not None:
                matches = [a for a in allowed if a.casefold() == folded]
                if len(matches) == 1:
                    value = matches[0]
                elif folded in _NULL_STRINGS:
                    value = None
            elif folded in _BOOL_STRINGS:
                value = _BOOL_STRINGS[folded]
            elif folded in _NULL_STRINGS:
                value = None
        result[key] = value
    return result


def classify(task: Task, text: Any) -> str:
    """One of CATEGORIES for one completion of one task."""
    strict = None if is_blank_completion(text) else parse_outcome(text)
    if isinstance(strict, dict) and is_answer(strict) and domain_verifier(task, strict):
        return "pass_strict"
    lenient = lenient_parse(text)
    if not isinstance(lenient, dict) or not is_answer(lenient):
        return "no_answer"
    if domain_verifier(task, normalize_outcome(task.domain, lenient)):
        return "format_only"
    return "wrong"


def audit_rows(tasks: Iterable[Task], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-arm category counts for completion rows (``arm``, ``task_id``, ``text``)."""
    by_id = {task.id: task for task in tasks}
    counts: dict[str, Counter] = {}
    for row in rows:
        task = by_id.get(row["task_id"])
        if task is None:
            raise ValueError(f"completion for unknown task {row['task_id']!r}")
        category = "no_answer" if row.get("error") else classify(task, row.get("text"))
        counts.setdefault(row["arm"], Counter())[category] += 1
    arms = {}
    for arm, counter in sorted(counts.items()):
        n = sum(counter.values())
        failures = n - counter["pass_strict"]
        arms[arm] = {
            "n": n,
            **{category: counter[category] for category in CATEGORIES},
            "strict_pass_rate": counter["pass_strict"] / n,
            "lenient_pass_rate": (counter["pass_strict"] + counter["format_only"]) / n,
            "format_only_share_of_failures": (
                counter["format_only"] / failures if failures else 0.0
            ),
        }
    return {
        "label": "post hoc diagnostic; not part of the scored protocol or the H1 block",
        "arms": arms,
    }


def audit_run_dir(run_dir: Path) -> dict[str, Any]:
    """Audit a real run directory from its runconfig.json and completions.jsonl."""
    config = strict_json_loads((run_dir / "runconfig.json").read_text())
    tasks: list[Task] = []
    for domain in DOMAINS:
        tasks += generate_suite(
            domain, seed=config["seed"], n_tasks=config["n_tasks"] // len(DOMAINS)
        )
    rows = [
        strict_json_loads(line)
        for line in (run_dir / "completions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    report = audit_rows(tasks, rows)
    report["run_id"] = config.get("run_id")
    report["seed"] = config["seed"]
    return report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    print(json.dumps(audit_run_dir(Path(args[0])), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
