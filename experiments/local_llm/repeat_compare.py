"""Read a finished repeat check against a committed run: what differs, and does it matter.

`repeat_check.py` prints which regenerated texts differ from the cached
ones. This module reads the regenerated responses (the file a repeat server
wrote with `--cache` pointed at a new, empty file, so that every call is a
miss and the text is kept), compares them with the run's `completions.jsonl`
and scores both texts with the frozen scorer's reading. It calls no model.
Recorded in docs/DECISIONS.md D013.

    python -m experiments.local_llm.repeat_compare RUN_DIR REPEAT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.local_llm.prefetch import request_body, suite_prompts
from experiments.local_llm.repeat_check import SAMPLE_SEED, sample_positions
from experiments.local_llm.serve import cache_key, load_cache
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import pinned_prompt_version
from lossbench.scoring.h1_validity import strict_pass


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(run_dir: Path, repeat_dir: Path) -> dict:
    """Per arm: texts that differ, and passes and no-answers before and after."""
    config = json.loads((run_dir / "runconfig.json").read_text())
    seed, n_tasks = config["seed"], config["n_tasks"]
    max_tokens = config["endpoint"]["max_tokens"]
    per_domain = n_tasks // len(DOMAINS)
    recorded_version = config.get("prompt_version", 1)
    with pinned_prompt_version(recorded_version):
        tasks = {
            t.id: t for d in DOMAINS for t in generate_suite(d, seed=seed, n_tasks=per_domain)
        }
        prompts = suite_prompts(seed, n_tasks)
    stored = {(r["arm"], r["task_id"]): r for r in _rows(run_dir / "completions.jsonl")}
    regenerated = load_cache(repeat_dir / "regenerated.jsonl")
    weights = {r["model"]: r["weights_sha256"] for r in _rows(repeat_dir / "regenerated.jsonl")}
    calls = _rows(repeat_dir / "server_calls.jsonl")
    positions = sample_positions(len(prompts))
    arms = {}
    for arm in config["model_ids"]:
        rows = []
        for position in positions:
            task_id, prompt = prompts[position]
            key = cache_key(weights[arm], request_body(arm, prompt, max_tokens))
            again = regenerated[key]["choices"][0]
            text = again["message"]["content"]
            first = stored[(arm, task_id)]
            was = strict_pass(tasks[task_id], first)
            now = strict_pass(
                tasks[task_id], {**first, "text": text, "finish_reason": again["finish_reason"]}
            )
            row = {
                "position": position,
                "task_id": task_id,
                "identical": text == first["text"],
                "stored_pass": was[0],
                "stored_no_answer": was[1],
                "regenerated_pass": now[0],
                "regenerated_no_answer": now[1],
            }
            if not row["identical"]:
                row["stored_text"] = first["text"]
                row["regenerated_text"] = text
            rows.append(row)
        own = [c for c in calls if c["model"] == arm]
        arms[arm] = {
            "weights_sha256": weights[arm],
            "compared": len(rows),
            "differ": sum(not r["identical"] for r in rows),
            "pass_changed": sum(r["stored_pass"] != r["regenerated_pass"] for r in rows),
            "no_answer_changed": sum(
                r["stored_no_answer"] != r["regenerated_no_answer"] for r in rows
            ),
            "stored_passes": sum(r["stored_pass"] for r in rows),
            "regenerated_passes": sum(r["regenerated_pass"] for r in rows),
            "stored_no_answers": sum(r["stored_no_answer"] for r in rows),
            "regenerated_no_answers": sum(r["regenerated_no_answer"] for r in rows),
            "generated_calls": sum(c["cache"] == "miss" for c in own),
            "cache_hits": sum(c["cache"] != "miss" for c in own),
            "cpu_s": round(sum(c["cpu_s"] for c in own), 2),
            "wall_s_in_model": round(sum(c["wall_s"] for c in own), 2),
            "prompt_tokens": sum(c["usage"]["prompt_tokens"] for c in own),
            "completion_tokens": sum(c["usage"]["completion_tokens"] for c in own),
            "loadavg_1m_min": round(min(c["loadavg_1m"] for c in own), 2),
            "loadavg_1m_max": round(max(c["loadavg_1m"] for c in own), 2),
            "rows": rows,
        }
    return {
        "run": run_dir.name,
        "suite_seed": seed,
        "n_tasks": n_tasks,
        "sample_seed": SAMPLE_SEED,
        "positions": positions,
        "compared": sum(a["compared"] for a in arms.values()),
        "differ": sum(a["differ"] for a in arms.values()),
        "pass_changed": sum(a["pass_changed"] for a in arms.values()),
        "no_answer_changed": sum(a["no_answer_changed"] for a in arms.values()),
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> int:
    run_dir, repeat_dir = (Path(p) for p in (argv if argv is not None else sys.argv[1:]))
    print(json.dumps(summarise(run_dir, repeat_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
