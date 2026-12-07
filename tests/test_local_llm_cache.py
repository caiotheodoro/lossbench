"""The response cache and the prefetch request (D011). No model is loaded."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # experiments/ is not installed

from experiments.local_llm import prefetch, repeat_check, serve  # noqa: E402
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402

BODY = {"model": "m", "messages": [{"role": "user", "content": "p"}], "max_tokens": 96}


def test_key_depends_on_weights_and_request_and_not_on_number_spelling():
    key = serve.cache_key("a" * 64, {**BODY, "temperature": 0})
    assert key == serve.cache_key("a" * 64, {**BODY, "temperature": 0.0})
    assert key == serve.cache_key("a" * 64, {**BODY, "temperature": 0, "model": "other-name"})
    assert key != serve.cache_key("b" * 64, {**BODY, "temperature": 0})
    assert key != serve.cache_key("a" * 64, {**BODY, "temperature": 0, "max_tokens": 97})
    changed = {**BODY, "temperature": 0, "messages": [{"role": "user", "content": "q"}]}
    assert key != serve.cache_key("a" * 64, changed)


def test_optional_serving_fingerprint_changes_cache_identity():
    body = {**BODY, "temperature": 0}
    legacy = serve.cache_key("a" * 64, body)
    assert legacy == serve.cache_key("a" * 64, body, None)
    assert legacy != serve.cache_key("a" * 64, body, "fingerprint")


def test_only_greedy_requests_are_cached():
    assert serve.cacheable({**BODY, "temperature": 0.0})
    assert not serve.cacheable({**BODY, "temperature": 0.7})
    assert not serve.cacheable(BODY)  # endpoint default: not repeatable


def test_a_torn_last_line_is_dropped(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text(json.dumps({"key": "k1", "response": {"a": 1}}) + "\n" + '{"key": "k2", "resp')
    assert serve.load_cache(path) == {"k1": {"a": 1}}
    assert serve.load_cache(tmp_path / "absent.jsonl") == {}


def test_prefetch_sends_what_the_runner_sends(monkeypatch):
    """Same key for the prefetch body and the body OpenAICompatRunner posts."""
    from lossbench.runners.openai_compat import OpenAICompatRunner

    seen = {}

    class _Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

    monkeypatch.setenv("K", "x")
    runner = OpenAICompatRunner(model_id="m", api_key_env="K", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(runner._client.chat, "completions", _Completions())
    try:
        runner.decide("the prompt", temperature=0.0, max_tokens=96)
    except RuntimeError:
        pass
    sent = {k: seen[k] for k in ("model", "messages", "max_tokens", "temperature")}
    assert serve.cache_key("a" * 64, sent) == serve.cache_key(
        "a" * 64, prefetch.request_body("m", "the prompt", 96)
    )


def test_prefetch_walks_the_suite_full_run_scores():
    prompts = prefetch.suite_prompts(7, 30)
    tasks = [t for d in DOMAINS for t in generate_suite(d, seed=7, n_tasks=10)]
    assert prompts == [(t.id, t.prompt) for t in tasks]


def test_the_repeat_sample_is_fixed():
    positions = repeat_check.sample_positions(3000)
    assert len(positions) == 30 == len(set(positions))
    assert positions == repeat_check.sample_positions(3000)
    assert positions[:3] == sorted(positions)[:3]


def test_shards_partition_the_suite():
    prompts = prefetch.suite_prompts(7, 30)
    parts = [prefetch.shard(prompts, f"{i}/4") for i in range(4)]
    assert sorted(sum(parts, [])) == sorted(prompts)
    assert sum(len(p) for p in parts) == len(prompts)
    assert prefetch.shard(prompts, "0/1") == prompts
    for bad in ("4/4", "-1/2"):
        try:
            prefetch.shard(prompts, bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_the_effort_log_row_records_the_thread_count():
    """D014: sessions of one run may use different thread counts."""
    row = serve.call_log_row(
        model_id="m", session="s", hit=False, key="k", wall_s=1.23456, cpu_s=4.56789,
        usage={"prompt_tokens": 1}, body={**BODY, "temperature": 0}, threads=3,
    )
    assert row["threads"] == 3 and row["cache"] == "miss"
    assert (row["wall_s"], row["cpu_s"]) == (1.2346, 4.5679)
    assert row["temperature"] == 0 and row["max_tokens"] == 96
    assert serve.call_log_row(
        model_id="m", session="s", hit=True, key="k", wall_s=0, cpu_s=0,
        usage={}, body=BODY, threads=1,
    )["cache"] == "hit"
    assert serve.call_log_row(
        model_id="m", session="s", hit=False, key=None, wall_s=0, cpu_s=0,
        usage={}, body=BODY, threads=1,
    )["cache"] == "off"
