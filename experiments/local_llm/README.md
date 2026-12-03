# Local open-weight arms

`serve.py` puts GGUF models behind the one endpoint shape
`scripts/full_run.py` speaks, on `llama-cpp-python`, CPU only. It checks each
file's SHA-256 before it opens the port and logs wall seconds, CPU seconds
and token counts for every call. The arms and files are fixed in
`docs/DECISIONS.md` D009; the outcome of the first smoke is D010.

    # models: see D009 for repositories, file names and hashes
    python experiments/local_llm/serve.py --port 18741 --threads 6 \
        --log calls.jsonl \
        --model qwen2.5-1.5b-instruct-q4_k_m=q15.gguf@6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e \
        --model qwen2.5-3b-instruct-q4_k_m=q3.gguf@626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d

    LOSSBENCH_API_KEY=local-no-key uv run python -m scripts.full_run \
        --out OUT --seed 101 --n-tasks 120 --trials 1 \
        --models qwen2.5-1.5b-instruct-q4_k_m,qwen2.5-3b-instruct-q4_k_m \
        --base-url http://127.0.0.1:18741/v1 --unmetered --temperature 0 --max-tokens 96

`serve.py` needs `llama-cpp-python` (0.3.38 was used), which is not in
`uv.lock`; run it from its own environment.

## `results/smoke-seed101-2026-12-02/`

The D005 smoke, run once from a clean clone at commit `3373c87` (the commit
that declares the arms). Seed 101 is the train seed: nothing here is H1
evidence, and the contamination certificate is `valid: false` for that
reason.

| Arm | Parse rate | pass@1 | Modal floor | Smoke gate |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 1.000 | 0.333 (40/120) | 0.208 | pass |
| `qwen2.5-3b-instruct-q4_k_m` | 0.542 | 0.258 (31/120) | 0.208 | fail (parse < 0.95) |

Files: `completions.jsonl` (all 240 completions; replay with
`--replay-completions`), `runconfig.json`, `leaderboard.json`,
`intervals.json`, `report.md`, `model_cards/`, `server_calls.jsonl`
(per-call wall, CPU, tokens, load average), `full_run.log`,
`format_audit.json`. `workload.duckdb` is not committed.

## Long runs: cache, prefetch, repeat check (D011)

A 3,000-task run is 6,000 calls and tens of CPU-hours. It is generated in
a way that can be stopped and continued, and scored once.

```bash
# Stage 1. One caching server per arm; both generate at the same time.
python experiments/local_llm/serve.py --port 18742 --threads 4 \
    --log arm-a.calls.jsonl --cache arm-a.cache.jsonl --model ID_A=a.gguf@<sha256>
uv run python -m experiments.local_llm.prefetch --seed 7 --n-tasks 3000 \
    --model ID_A --base-url http://127.0.0.1:18742/v1 --max-tokens 96
# Stop either process at any time. Start both again with the same arguments:
# requests already answered come back from the cache file.

# Stage 2. The scored run, from a clean checkout, against a server that
# reads both cache files. A request missing from the cache is generated.
python experiments/local_llm/serve.py --port 18741 --threads 6 --log run.calls.jsonl \
    --cache run.cache.jsonl --cache arm-a.cache.jsonl --cache arm-b.cache.jsonl \
    --model ID_A=a.gguf@<sha256> --model ID_B=b.gguf@<sha256>
LOSSBENCH_API_KEY=local-no-key uv run python -m scripts.full_run --out artifacts \
    --seed 7 --n-tasks 3000 --trials 1 --models ID_A,ID_B \
    --base-url http://127.0.0.1:18741/v1 --unmetered --temperature 0 --max-tokens 96

# Afterwards: regenerate a fixed sample of 30 requests per arm with no cache.
uv run python -m experiments.local_llm.repeat_check --seed 7 --n-tasks 3000 \
    --model ID_A --weights-sha256 <sha256> --base-url http://127.0.0.1:18760/v1 \
    --max-tokens 96 --cache arm-a.cache.jsonl
# And the validity annex, which sits beside the verdict and never replaces it.
uv run python -m lossbench.scoring.h1_validity artifacts/<run>
```

The prefetch prints counts only. Nothing is scored before stage 2.

## `results/smoke-seed101-v2-2026-12-02/`

The D011 smoke: prompt version 2, the 1.5B Qwen arm and the replacement
Llama 3.2 3B arm, same 120 train-seed tasks. Both fail the gate (D012):

| Arm | Parse | Pass | Passes by domain (payment repair, reconciliation, settlement; 40 each) |
|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 1.000 | 0.158 | 3, 16, 0 |
| `llama-3.2-3b-instruct-q4_k_m` | 0.908 | 0.317 | 16, 16, 6 |
| lookup table (no parameters) | n/a | 0.625 | 29, 21, 25 |
| modal floor | n/a | 0.208 | 4, 16, 5 |

The H1 attempt ended here. No seed-7 call was made. `h1_validity.json` is
the annex (strict and lenient readings, comparator); `server_calls.jsonl`
is every call of the three generating servers and of the scoring server
(`"cache": "hit"` rows cost nothing). Replay:

```bash
uv run python -m scripts.full_run --out /tmp/replay --seed 101 --n-tasks 120 --trials 1 \
    --models qwen2.5-1.5b-instruct-q4_k_m,llama-3.2-3b-instruct-q4_k_m \
    --replay-completions experiments/local_llm/results/smoke-seed101-v2-2026-12-02/completions.jsonl
```

## `results/repeat-check-smoke-v2-2026-12-03/`

The D011 repeat check, run against the version 2 smoke (D013, post hoc):
30 of the 120 tasks per arm generated again by a fresh server per arm, 2
threads, and compared with the texts the smoke was scored from.

| Arm | Compared | Texts that differ | Pass changed | No-answer changed |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 30 | 2 | 0 | 0 |
| `llama-3.2-3b-instruct-q4_k_m` | 30 | 3 | 0 | 0 |

Temperature-0 output is not repeatable from the weights on this machine.
The smoke tables above are single draws; the stored completions replay
exactly, a regeneration need not. Files: `regenerated.jsonl` (the 60
responses, in the server's cache format; each repeat server was given a
new empty `--cache` file so the texts are kept, and every call is a miss),
`server_calls.jsonl`, `repeat_check_stdout.json` (what `repeat_check.py`
printed for each arm), `summary.json`. To recompute the summary without a
model:

```bash
uv run python -m experiments.local_llm.repeat_compare \
    experiments/local_llm/results/smoke-seed101-v2-2026-12-02 \
    experiments/local_llm/results/repeat-check-smoke-v2-2026-12-03
```

## `results/smoke-seed101-attempt2-2026-12-03/`

The smoke of the second H1 attempt (D014 arms, outcome in D015): prompt
version 2, the same 120 train-seed tasks, run once from a clean clone at
commit `c5684d4`. Both arms pass the gate. Nothing here is H1 evidence.

| Arm | Parse | Pass | Passes by domain (payment repair, reconciliation, settlement; 40 each) |
|---|---|---|---|
| `qwen2.5-7b-instruct-q4_k_m` | 1.000 | 0.617 | 19, 27, 28 |
| `phi-4-mini-instruct-q4_k_m` | 1.000 | 0.683 | 24, 24, 34 |
| lookup table (no parameters) | n/a | 0.625 | 29, 21, 25 |
| modal floor | n/a | 0.208 | 4, 16, 5 |

The 7B arm passes one task fewer than the lookup table. Each figure is one
draw (D013); this smoke was not regenerated. `intervals.json` and
`h1_validity.json` carry a D002 block because the code computes one for any
two model arms; on the train seed it is not the H1 verdict (D015).
`server_calls.jsonl` is the two generating servers' logs (240 misses, 4
threads) followed by the scoring server's (240 hits). Replay:

```bash
uv run python -m scripts.full_run --out /tmp/replay --seed 101 --n-tasks 120 --trials 1 \
    --models qwen2.5-7b-instruct-q4_k_m,phi-4-mini-instruct-q4_k_m \
    --replay-completions experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/completions.jsonl
```

## The seed-7 run of the second attempt: started, not finished

D015's go decision was followed. Stage 1 (generation into the cache) was
started on 2026-12-03 at 22:55 UTC from a clean clone of commit `2e07d85`,
one caching server per arm, 4 threads each. Nothing from it is scored, read
or committed, and H1 is `unmeasured`. By D014's interruption rule this
section holds only the cost, the call count and where the checkpoint is.

Snapshot at 23:03 UTC (observed, from the server logs):

| Arm | Requests in the cache, of 3,000 | Wall seconds in the model | CPU-seconds | Prompt tokens | Completion tokens |
|---|---|---|---|---|---|
| `qwen2.5-7b-instruct-q4_k_m` | 13 | 448.5 | 1,735.2 | 8,461 | 359 |
| `phi-4-mini-instruct-q4_k_m` | 25 | 450.8 | 1,764.1 | 15,080 | 785 |

The machine was quieter than during the smoke (1-minute load 3.7 to 8.1),
so calls took about 35 and 18 wall seconds. At that rate the two arms need
about 29 and 15 hours; D015's 5-day figure assumed the smoke's load. Both
are estimates.

The checkpoint is on the machine that ran it, outside the repository:
`/tmp/lb-r6/seed7/q7.cache.jsonl` and `/tmp/lb-r6/seed7/phi.cache.jsonl`,
with the server logs beside them and the clone at `/tmp/lb-r6/clone7`. To
continue after a stop, start the servers and `prefetch.py` again with the
same arguments (the block under "Long runs" above, `--seed 7 --n-tasks
3000`). Stage 2, the annex and the repeat check run once, after both
caches hold 3,000 requests, from that clone. Their outcome is a dated
entry in `docs/DECISIONS.md`, whatever it is.
