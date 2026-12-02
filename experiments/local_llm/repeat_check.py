"""Generate a fixed sample of cached requests again and compare the texts.

The repeat check of docs/DECISIONS.md D011 part 5. For one arm it takes the
seed-7 tasks at positions `random.Random(20261202).sample(range(n), 30)` in
suite order, sends each request to a server started WITHOUT `--cache`, and
compares the text with the one stored in the cache files. It prints counts
and the positions that differ. It scores nothing.

    python -m experiments.local_llm.repeat_check --seed 7 --n-tasks 3000 \\
        --model ID --weights-sha256 HEX --base-url http://127.0.0.1:18760/v1 \\
        --max-tokens 96 --cache arm.cache.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

from experiments.local_llm.prefetch import request_body, suite_prompts
from experiments.local_llm.serve import cache_key, load_cache

SAMPLE_SEED = 20261202
SAMPLE_SIZE = 30


def sample_positions(n_tasks: int, size: int = SAMPLE_SIZE) -> list[int]:
    return sorted(random.Random(SAMPLE_SEED).sample(range(n_tasks), min(size, n_tasks)))


def _text(response: dict) -> str | None:
    return response["choices"][0]["message"].get("content")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-tasks", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--cache", action="append", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    cached: dict[str, dict] = {}
    for path in args.cache:
        cached.update(load_cache(path))
    prompts = suite_prompts(args.seed, args.n_tasks)
    url = args.base_url.rstrip("/") + "/chat/completions"
    differ, absent = [], []
    positions = sample_positions(len(prompts))
    for position in positions:
        task_id, prompt = prompts[position]
        body = request_body(args.model, prompt, args.max_tokens)
        key = cache_key(args.weights_sha256, body)
        if key not in cached:
            absent.append(task_id)
            continue
        request = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            again = json.loads(response.read())
        if _text(again) != _text(cached[key]):
            differ.append(task_id)
    print(
        json.dumps(
            {
                "model": args.model,
                "sample_seed": SAMPLE_SEED,
                "sampled": len(positions),
                "not_in_cache": absent,
                "compared": len(positions) - len(absent),
                "differ": differ,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
