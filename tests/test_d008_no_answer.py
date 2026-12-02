"""D008: one HTTP request per attempt, and a provider that fails without
raising cannot decide H1.

THE SERVER HERE IS A TEST PROBE, NOT A MODEL. It is a local HTTP server on
127.0.0.1 that looks the gold answer up by prompt and misbehaves on request.
The client is the real ``openai`` SDK, because the defect was in how the
runner configured it: with the SDK's default ``max_retries`` (2) every
RetryingRunner attempt was three requests, so a failing call was nine
requests of which three were charged. A stub client cannot see that.

What is pinned:

1. One ``decide`` is one HTTP request. A 5xx, a dropped connection or a 429
   is sent ``attempts`` times in all, and every possibly billed request is
   charged.
2. A completion with null or blank content is a provider failure: counted in
   the runner error rate, not retried, and charged what the provider metered.
3. A provider that answers HTTP 200 with an error message instead of an
   answer (as text, as null content, or as a JSON error object) on tasks of
   one severity gets ``no_verdict``, above and below the no-answer threshold.
   Before D008 the same run was ``supported`` with ``evidence: model``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.eval.h1_protocol import protocol_violations  # noqa: E402
from lossbench.eval.harness import ANSWER_FIELD, EvalHarness  # noqa: E402
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402
from lossbench.metrics.h1 import MAX_NO_ANSWER_RATE, MAX_RUNNER_ERROR_RATE  # noqa: E402
from lossbench.runners import retry  # noqa: E402
from lossbench.runners.base import compute_cost  # noqa: E402
from lossbench.runners.budget import BudgetedRunner, BudgetTracker  # noqa: E402
from lossbench.runners.openai_compat import (  # noqa: E402
    TEMPLATE_TOKEN_ALLOWANCE,
    OpenAICompatRunner,
)
from lossbench.runners.recording import (  # noqa: E402
    COMPLETIONS_FILE,
    CompletionLog,
    RecordingRunner,
)
from lossbench.runners.retry import DEFAULT_ATTEMPTS, RetryingRunner  # noqa: E402

SEED = 7
N_TASKS = 900
PROMPT = "p" * 100
MAX_TOKENS = 50
PRICE_IN_1K, PRICE_OUT_1K = 0.001, 0.004
BOUND = compute_cost(
    {"prompt_tokens": len(PROMPT) + TEMPLATE_TOKEN_ALLOWANCE, "completion_tokens": MAX_TOKENS},
    PRICE_IN_1K,
    PRICE_OUT_1K,
)
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
METERED = compute_cost(USAGE, PRICE_IN_1K, PRICE_OUT_1K)
SOFT_FAILURE_TEXT = "upstream overloaded, try again"


# arm id -> (what the provider returns instead of an answer, on which
# severity, on what percentage of those tasks). Otherwise the arm is right.
SOFT_ARMS = {
    "softtext-high20": ("text", "HIGH", 20),
    "softnull-high20": ("null", "HIGH", 20),
    "softtext-crit40": ("text", "CRITICAL", 40),
    "softjson-crit40": ("json", "CRITICAL", 40),
}


def _bucket(task_id: str, modulus: int) -> int:
    return int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16) % modulus


class _Probe(BaseHTTPRequestHandler):
    """Scripted by model id. A lookup table and a fault injector."""

    protocol_version = "HTTP/1.1"
    wbufsize = 1 << 16  # one write per response; unbuffered writes stall on delayed ACK
    requests: dict[str, int] = {}
    by_prompt: dict[str, object] = {}
    lock = threading.Lock()

    def log_message(self, *_args):  # keep pytest output clean
        pass

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _completion(self, model: str, content) -> None:
        self._send(
            200,
            {
                "id": "probe",
                "object": "chat.completion",
                "created": 0,
                "model": model + "-probe",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": USAGE,
            },
        )

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body["model"]
        with self.lock:
            self.requests[model] = self.requests.get(model, 0) + 1
        prompt = body["messages"][0]["content"]
        task = self.by_prompt.get(prompt)
        gold = json.dumps(task.gold, sort_keys=True) if task is not None else "{}"
        severity = task.severity.value if task is not None else None
        bucket = _bucket(task.id, 100) if task is not None else 0
        if model == "e500":
            self._send(500, {"error": {"message": "upstream failed"}})
        elif model == "e429":
            self._send(429, {"error": {"message": "slow down"}})
        elif model == "e400":
            self._send(400, {"error": {"message": "bad request"}})
        elif model == "drop":
            self.close_connection = True
            self.connection.close()
        elif model in ("null", "empty", "blank"):
            self._completion(model, {"null": None, "empty": "", "blank": " \n\t"}[model])
        elif model in SOFT_ARMS:
            kind, where, share = SOFT_ARMS[model]
            if severity == where and bucket < share:
                content = {
                    "text": SOFT_FAILURE_TEXT,
                    "null": None,
                    "json": json.dumps({"error": {"message": SOFT_FAILURE_TEXT, "code": 529}}),
                }[kind]
                self._completion(model, content)
            else:
                self._completion(model, gold)
        elif model == "lowskew":
            # The other arm: its own errors, all answer-shaped, mostly on LOW
            # and MEDIUM, a few on HIGH and CRITICAL (so that no severity band
            # is empty and the D007 tail guard has nothing to withhold).
            wrong = bucket < 60 if severity in ("LOW", "MEDIUM") else bucket >= 97
            self._completion(model, json.dumps({ANSWER_FIELD: "wrong"}) if wrong else gold)
        else:
            self._completion(model, gold)


@pytest.fixture(scope="module")
def server():
    for domain in DOMAINS:
        for task in generate_suite(domain, seed=SEED, n_tasks=N_TASKS // len(DOMAINS)):
            _Probe.by_prompt[task.prompt] = task
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Probe)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOSSBENCH_API_KEY", "sk-test-not-a-real-key")
        mp.delenv("LOSSBENCH_BASE_URL", raising=False)
        mp.setattr(retry.time, "sleep", lambda _s: None)
        yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def _stack(server: str, model: str, tmp_path: Path):
    _Probe.requests.pop(model, None)
    tracker = BudgetTracker(0.0)
    log = CompletionLog(tmp_path / COMPLETIONS_FILE)
    base = OpenAICompatRunner(
        model_id=model,
        api_key_env="LOSSBENCH_API_KEY",
        base_url=server,
        cost_per_1k_in=PRICE_IN_1K,
        cost_per_1k_out=PRICE_OUT_1K,
        max_tokens=MAX_TOKENS,
        timeout=10.0,
    )
    runner = BudgetedRunner(RecordingRunner(RetryingRunner(base), log), tracker)
    return base, runner, tracker


# 1. one request per attempt ------------------------------------------------------


def test_the_runner_is_built_on_the_real_sdk_with_its_retries_off(server, tmp_path):
    base, _runner, _tracker = _stack(server, "ok", tmp_path)
    assert isinstance(base._client, openai.OpenAI)  # not a stand-in
    assert openai.DEFAULT_MAX_RETRIES >= 1  # the default this test guards against
    assert base._client.max_retries == 0


@pytest.mark.parametrize(
    ("model", "requests", "charged_attempts"),
    [
        ("e500", DEFAULT_ATTEMPTS, DEFAULT_ATTEMPTS),  # may have been billed each time
        ("drop", DEFAULT_ATTEMPTS, DEFAULT_ATTEMPTS),
        ("e429", DEFAULT_ATTEMPTS, 0),  # retried, a rejection is not billed
        ("e400", 1, 0),  # not retried
    ],
)
def test_a_failing_call_is_one_http_request_per_attempt(
    server, tmp_path, model, requests, charged_attempts
):
    """Before D008: 9 requests for e500, drop and e429, with 3 bounds charged."""
    _base, runner, tracker = _stack(server, model, tmp_path)
    with pytest.raises(openai.OpenAIError):
        runner.decide(PROMPT)
    assert _Probe.requests[model] == requests
    assert tracker.spent == pytest.approx(charged_attempts * BOUND)
    # every request that may have been billed is covered by one bound
    assert tracker.spent >= (requests if charged_attempts else 0) * BOUND - 1e-12


def test_a_successful_call_is_one_request_and_metered(server, tmp_path):
    _base, runner, tracker = _stack(server, "ok", tmp_path)
    result = runner.decide(PROMPT)
    assert _Probe.requests["ok"] == 1 and result.usage_reported is True
    assert tracker.spent == pytest.approx(METERED) and tracker.spent_upper_bound == 0.0


# 2. empty content is a provider failure --------------------------------------------


@pytest.mark.parametrize("model", ["null", "empty", "blank"])
def test_a_completion_with_no_content_is_a_provider_failure(server, tmp_path, model):
    _base, runner, tracker = _stack(server, model, tmp_path)
    task = generate_suite("settlement", seed=SEED, n_tasks=1)[0]
    trial = EvalHarness(runner).run_task(task)
    assert _Probe.requests[model] == 1  # the endpoint answered: not sent again
    assert trial.errored is True and trial.success is False
    assert trial.parse_ok is False and trial.answered is False
    assert tracker.spent == pytest.approx(METERED)  # billed as metered, once
    (row,) = [json.loads(x) for x in (tmp_path / COMPLETIONS_FILE).read_text().splitlines()]
    assert row["error"] is None and not (row["text"] or "").strip()


def test_every_gold_answer_carries_the_field_that_defines_an_answer():
    for domain in DOMAINS:
        for task in generate_suite(domain, seed=SEED, n_tasks=50):
            assert ANSWER_FIELD in task.gold and ANSWER_FIELD in task.prompt


# 3. a soft failure cannot decide H1 -----------------------------------------------


def _run(server: str, out: Path, arm: str) -> dict:
    full_run.main(
        [
            "--out", str(out), "--seed", str(SEED), "--n-tasks", str(N_TASKS),
            "--trials", "1", "--models", f"{arm},lowskew", "--base-url", server,
            "--unmetered", "--temperature", "0", "--max-tokens", "64",
        ]
    )
    (run_dir,) = [p for p in out.iterdir() if p.is_dir()]
    h1 = json.loads((run_dir / "intervals.json").read_text())["h1"]
    (pair,) = h1["pairs"]
    return {"dir": run_dir, "h1": h1, "pair": pair, "arm": h1["arms"][arm]}


@pytest.mark.parametrize(
    ("arm", "over_threshold"),
    [
        ("softtext-high20", True),
        ("softnull-high20", True),
        ("softtext-crit40", False),
        ("softjson-crit40", False),
    ],
)
def test_a_provider_that_fails_with_http_200_gets_no_model_verdict(
    server, tmp_path, arm, over_threshold
):
    """The arm's ONLY errors are the provider's: an error message, an error
    object or null content on a share of HIGH tasks. The other arm errs on
    LOW and MEDIUM, with a few of its own on HIGH and CRITICAL. Scored as
    model errors that is a rank flip."""
    run = _run(server, tmp_path, arm)
    h1, pair, row = run["h1"], run["pair"], run["arm"]
    assert h1["evidence"] == "model" and h1["status"] == "tested"
    assert h1["max_no_answer_rate"] == MAX_NO_ANSWER_RATE
    assert h1["no_answer_sensitivity"] == "computed"
    assert row["no_answer_trials"] > 0
    assert (row["no_answer_rate"] > MAX_NO_ANSWER_RATE) is over_threshold
    assert h1["arms"]["lowskew"]["no_answer_rate"] == 0.0
    if "null" in arm:  # null content is a provider failure outright
        assert row["runner_errored_trials"] == row["no_answer_trials"]
        assert row["runner_error_rate"] > MAX_RUNNER_ERROR_RATE
    else:  # an error message is a completion: the runner saw no failure
        assert row["runner_error_rate"] == 0.0
        assert pair["runner_error_sensitivity"]["dropped_tasks"] == 0
    sens = pair["no_answer_sensitivity"]
    assert sens["dropped_tasks"] == row["no_answer_trials"]
    assert pair["verdict"] == "no_verdict"
    assert h1["n_supported"] == 0 and h1["n_not_observed"] == 0
    if over_threshold:
        assert "D00" in pair["verdict_reason"] and "exceeds" in pair["verdict_reason"]
    else:
        # Under the threshold the first analysis still says supported: only
        # the sensitivity analysis stands between this run and a verdict.
        assert pair["verdict_reason"].startswith("all tasks: supported;")
        assert "must agree (D008)" in pair["verdict_reason"]
        assert sens["verdict"] == "no_verdict"  # the arm has no error of its own
        assert sens["erring_tasks_a"] == 0
    violations = protocol_violations(run["dir"], [arm, "lowskew"])
    assert any("no pair reached a verdict" in v for v in violations)
