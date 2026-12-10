"""D007: what a paid call costs when the provider does not say, and which
failures are retried.

THE CLIENT HERE IS A TEST PROBE, NOT A MODEL. Before D007 a completion
without ``usage`` raised inside the runner after the provider had answered:
the completion was discarded, the call was sent three times, the task scored
as an error, and nothing was charged, so ``--max-cost`` could never fire
(note 13, defect 2). Each test names the part of that it pins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402
from lossbench.runners import openai_compat, retry  # noqa: E402
from lossbench.runners.base import CompletedCallError, compute_cost  # noqa: E402
from lossbench.runners.budget import BudgetedRunner, BudgetExceeded, BudgetTracker  # noqa: E402
from lossbench.runners.openai_compat import (  # noqa: E402
    TEMPLATE_TOKEN_ALLOWANCE,
    OpenAICompatRunner,
)
from lossbench.runners.recording import (  # noqa: E402
    COMPLETIONS_FILE,
    CompletionLog,
    RecordingRunner,
)
from lossbench.runners.retry import RetryingRunner  # noqa: E402

PROMPT = "p" * 100
MAX_TOKENS = 50
PRICE_IN_1K, PRICE_OUT_1K = 0.001, 0.004
BOUND = compute_cost(
    {"prompt_tokens": len(PROMPT) + TEMPLATE_TOKEN_ALLOWANCE, "completion_tokens": MAX_TOKENS},
    PRICE_IN_1K,
    PRICE_OUT_1K,
)


class _StatusError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


USAGE = SimpleNamespace(prompt_tokens=10, completion_tokens=5)


def _response(content="{}", usage=USAGE):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
        model_dump=lambda: {"model": "probe-x", "choices": []},
    )


class _Client:
    """Stands in for openai.OpenAI. Plays ``script`` in order, then answers."""

    script: list = []
    requests = 0

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        cls = type(self)
        cls.requests += 1
        step = cls.script.pop(0) if cls.script else _response()
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def stack(monkeypatch, tmp_path):
    """The wrapper stack full_run builds: budget(recording(retry(endpoint)))."""
    monkeypatch.setenv("LOSSBENCH_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setattr(openai_compat.openai, "OpenAI", _Client)
    monkeypatch.setattr(retry.time, "sleep", lambda _s: None)
    _Client.script, _Client.requests = [], 0
    tracker = BudgetTracker(ceiling_usd=1.0)
    log = CompletionLog(tmp_path / COMPLETIONS_FILE)
    endpoint = OpenAICompatRunner(
        model_id="probe-x",
        api_key_env="LOSSBENCH_API_KEY",
        cost_per_1k_in=PRICE_IN_1K,
        cost_per_1k_out=PRICE_OUT_1K,
        max_tokens=MAX_TOKENS,
    )
    runner = BudgetedRunner(RecordingRunner(RetryingRunner(endpoint, attempts=3), log), tracker)
    return runner, tracker, log, tmp_path / COMPLETIONS_FILE


def _records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "usage",
    [None, SimpleNamespace(), SimpleNamespace(prompt_tokens=None, completion_tokens=None)],
    ids=["no usage", "empty usage", "null counts"],
)
def test_a_completion_without_usage_is_kept_sent_once_and_charged_the_bound(stack, usage):
    runner, tracker, log, path = stack
    _Client.script = [_response('{"kept": true}', usage=usage)]
    result = runner.decide(PROMPT)
    assert result.text == '{"kept": true}'  # the completion is not discarded
    assert _Client.requests == 1  # ... and the call is not sent again
    assert result.usage_reported is False and result.token_usage == {}
    assert result.cost == pytest.approx(BOUND) and BOUND > 0
    assert tracker.spent == pytest.approx(BOUND)  # budget accounting is not inert
    assert tracker.spent_upper_bound == pytest.approx(BOUND)
    assert tracker.n_unmetered_completions == 1
    (record,) = _records(path)
    assert record["error"] is None and record["text"] == '{"kept": true}'
    assert record["usage_reported"] is False
    assert log.n_without_usage == 1


def test_a_metered_completion_is_charged_what_the_provider_reported(stack):
    runner, tracker, _log, path = stack
    result = runner.decide(PROMPT)
    metered = compute_cost(
        {"prompt_tokens": 10, "completion_tokens": 5}, PRICE_IN_1K, PRICE_OUT_1K
    )
    assert result.usage_reported is True
    assert tracker.spent == pytest.approx(metered) and tracker.spent_upper_bound == 0.0
    assert _records(path)[0]["usage_reported"] is True


def test_the_ceiling_fires_when_no_completion_reports_usage(stack):
    runner, tracker, _log, _path = stack
    tracker.ceiling_usd = 3.5 * BOUND
    _Client.script = [_response(usage=None) for _ in range(10)]
    for _ in range(3):
        runner.decide(PROMPT)
    with pytest.raises(BudgetExceeded):
        runner.decide(PROMPT)
    assert _Client.requests == 3


def test_a_response_with_no_choices_is_not_retried_and_is_charged(stack):
    runner, tracker, _log, path = stack
    _Client.script = [SimpleNamespace(choices=[], usage=None)]
    with pytest.raises(CompletedCallError):
        runner.decide(PROMPT)
    assert _Client.requests == 1
    assert tracker.spent == pytest.approx(BOUND)
    assert tracker.n_possibly_billed_failures == 1
    (record,) = _records(path)
    assert record["error"].startswith("CompletedCallError")
    assert record["possible_charge"] == pytest.approx(BOUND)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_a_rejection_is_not_retried_and_not_charged(stack, status):
    runner, tracker, _log, path = stack
    _Client.script = [_StatusError(status)]
    with pytest.raises(_StatusError):
        runner.decide(PROMPT)
    assert _Client.requests == 1
    assert tracker.spent == 0.0 and tracker.n_possibly_billed_failures == 0
    assert _records(path)[0]["possible_charge"] == 0.0


@pytest.mark.parametrize(
    ("failure", "charged_attempts"),
    [
        (lambda: TimeoutError("timed out"), 3),
        (lambda: _StatusError(503), 3),
        (lambda: _StatusError(429), 0),  # rate limited: retried, not billed
    ],
    ids=["timeout", "503", "429"],
)
def test_a_transient_failure_is_retried_and_every_possibly_billed_attempt_charged(
    stack, failure, charged_attempts
):
    runner, tracker, _log, path = stack
    _Client.script = [failure() for _ in range(3)]
    with pytest.raises(Exception, match="timed out|HTTP"):
        runner.decide(PROMPT)
    assert _Client.requests == 3
    assert tracker.spent == pytest.approx(charged_attempts * BOUND)
    assert tracker.spent_upper_bound == pytest.approx(charged_attempts * BOUND)
    assert _records(path)[0]["possible_charge"] == pytest.approx(charged_attempts * BOUND)


def test_a_timeout_followed_by_an_answer_charges_both(stack):
    runner, tracker, _log, path = stack
    _Client.script = [TimeoutError("timed out")]
    result = runner.decide(PROMPT)
    metered = compute_cost(
        {"prompt_tokens": 10, "completion_tokens": 5}, PRICE_IN_1K, PRICE_OUT_1K
    )
    assert _Client.requests == 2 and result.failed_attempt_charge == pytest.approx(BOUND)
    assert tracker.spent == pytest.approx(metered + BOUND)
    assert tracker.spent - tracker.spent_upper_bound == pytest.approx(metered)
    assert _records(path)[0]["failed_attempt_charge"] == pytest.approx(BOUND)


# end to end -------------------------------------------------------------------


class _NoUsageClient:
    """Answers every prompt with its gold decision and never reports usage."""

    requests = 0
    by_prompt: dict = {}

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, timeout, **params):
        type(self).requests += 1
        content = type(self).by_prompt[messages[0]["content"]]
        dump = {"model": model, "choices": [{"message": {"content": content}}]}
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            model_dump=lambda: dump,
        )


def _no_usage_run(monkeypatch, out: Path, max_cost: str) -> dict:
    monkeypatch.setenv("LOSSBENCH_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setattr(openai_compat.openai, "OpenAI", _NoUsageClient)
    monkeypatch.setattr(retry.time, "sleep", lambda _s: None)
    _NoUsageClient.requests = 0
    for domain in DOMAINS:
        for task in generate_suite(domain, seed=101, n_tasks=20):
            _NoUsageClient.by_prompt[task.prompt] = json.dumps(task.gold, sort_keys=True)
    full_run.main(
        [
            "--out", str(out), "--seed", "101", "--n-tasks", "60", "--trials", "1",
            "--models", "probe-x", "--base-url", "http://127.0.0.1:9/v1",
            "--max-cost", max_cost, "--price", "probe-x=1000,4000",
            "--price-source", "probe-x=2026-12-10=scripted test fixture rate card",
            "--max-tokens", "64",
        ]
    )
    (run_dir,) = [p for p in out.iterdir() if p.is_dir()]
    return {
        "dir": run_dir,
        "leaderboard": json.loads((run_dir / "leaderboard.json").read_text()),
        "endpoint": json.loads((run_dir / "runconfig.json").read_text())["endpoint"],
        "records": _records(run_dir / COMPLETIONS_FILE),
    }


def test_a_run_against_an_endpoint_without_usage_scores_the_completions(
    monkeypatch, tmp_path
):
    """Before D007: 180 requests for 60 tasks, pass rate 0, spend $0."""
    run = _no_usage_run(monkeypatch, tmp_path, "1000")
    assert _NoUsageClient.requests == 60  # one request per task
    (row,) = run["leaderboard"]["models"]
    assert row["pass_at_1"] == 1.0 and row["error_rate"] == 0.0
    endpoint = run["endpoint"]
    assert endpoint["n_completions_without_usage"] == 60
    assert endpoint["completions"]["n_without_usage"] == 60
    assert endpoint["spend_usd"] > 0
    assert endpoint["spend_upper_bound_part_usd"] == pytest.approx(endpoint["spend_usd"])
    assert "spend_upper_bound_part_usd" in endpoint["spend_note"]
    assert all(r["error"] is None and r["usage_reported"] is False for r in run["records"])


def test_the_ceiling_stops_a_run_whose_endpoint_reports_no_usage(monkeypatch, tmp_path):
    """Before D007 the ceiling could not fire: every call was charged 0."""
    run = _no_usage_run(monkeypatch, tmp_path, "5")
    assert 0 < _NoUsageClient.requests < 60
    assert run["leaderboard"]["partial"] is True
    assert run["leaderboard"]["banner"] == "PARTIAL RUN — BUDGET-ABORTED"
    assert 0 < run["endpoint"]["spend_usd"] <= 5.0
