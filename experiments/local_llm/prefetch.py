"""Generate the completions of one arm into the server's response cache.

A long run on a CPU is done in two stages (docs/DECISIONS.md D011):

1. this script sends, for one model, the request `scripts.full_run` will
   send for every task of a suite (one user message holding the task prompt,
   `temperature` 0, the same `max_tokens`) to a `serve.py --cache FILE`
   endpoint. The server stores each response. The script can be stopped and
   started again; requests already answered come back from the cache.
2. `scripts.full_run` is then run once against a server that reads the
   cache files. It is the scored run. Any request it sends that is not in
   the cache is generated on the spot.

This script scores nothing, reads no gold answer and prints no completion:
its only output is how many requests were answered and how many of those
came from the cache. Stage 1 exists so two arms can be generated at the same
time by two servers and so a stop does not lose work.

    python -m experiments.local_llm.prefetch --seed 7 --n-tasks 3000 \\
        --model llama-3.2-3b-instruct-q4_k_m --base-url http://127.0.0.1:18742/v1 \\
        --max-tokens 96
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import pinned_prompt_version


def request_body(model: str, prompt: str, max_tokens: int) -> dict:
    """The body `OpenAICompatRunner.decide` sends, as far as the cache key reads it."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }


def suite_prompts(
    seed: int, n_tasks: int, *, version: int | None = None
) -> list[tuple[str, str]]:
    """(task id, prompt) in the order `scripts.full_run` builds the suite.

    ``version`` is the explicit historical replay condition when reconstructing
    a committed run; ``None`` intentionally uses the current prompt default for
    a future run.
    """

    def build() -> list[tuple[str, str]]:
        per_domain = n_tasks // len(DOMAINS)
        return [
            (task.id, task.prompt)
            for domain in DOMAINS
            for task in generate_suite(domain, seed=seed, n_tasks=per_domain)
        ]

    if version is None:
        return build()
    with pinned_prompt_version(version):
        return build()


def shard(prompts: list[tuple[str, str]], spec: str) -> list[tuple[str, str]]:
    """The tasks of shard ``I/N``: suite positions p with p % N == I."""
    index, _, count = spec.partition("/")
    i, n = int(index), int(count)
    if not 0 <= i < n:
        raise ValueError(f"--shard must be I/N with 0 <= I < N, got {spec!r}")
    return prompts[i::n]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-tasks", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--shard",
        default="0/1",
        help="I/N: send only the tasks at suite positions p with p %% N == I, so "
        "N servers with N cache files can generate one arm at the same time",
    )
    args = parser.parse_args(argv)
    url = args.base_url.rstrip("/") + "/chat/completions"
    prompts = shard(suite_prompts(args.seed, args.n_tasks), args.shard)
    start = time.time()
    for done, (task_id, prompt) in enumerate(prompts, start=1):
        data = json.dumps(request_body(args.model, prompt, args.max_tokens)).encode()
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                response.read()
        except (urllib.error.URLError, OSError) as exc:
            print(f"stopped at {task_id} ({done - 1}/{len(prompts)} answered): {exc}", flush=True)
            return 1
        if done % args.progress_every == 0 or done == len(prompts):
            print(f"{done}/{len(prompts)} answered, {time.time() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
