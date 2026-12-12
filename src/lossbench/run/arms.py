"""Arm construction and evaluation for benchmark runs."""

import json
from collections.abc import Sequence
from typing import cast

from lossbench.eval import EvalHarness, TrialResult, summarize_suite
from lossbench.eval.oracle_free_harness import OracleFreeEvalHarness
from lossbench.generate import DOMAINS, generate_suite
from lossbench.run.common import CLASS_LLM, RUNNER_REPLAY, RUNNER_STUB
from lossbench.run.regimes import HARNESS_LEGACY_FROZEN, HARNESS_ORACLE_FREE
from lossbench.runners import make_runner, make_stub_runner
from lossbench.runners.base import ModelRunner
from lossbench.runners.budget import BudgetedRunner
from lossbench.runners.recording import RecordingRunner, ReplayRunner
from lossbench.runners.retry import RetryingRunner


def _runner_for(
    model_id: str,
    tasks,
    mode: str,
    tracker=None,
    base_url=None,
    prices=None,
    sampling=None,
    log=None,
    replay=None,
    unmetered: bool = False,
    record_provenance: dict | None = None,
):
    """Build the runner for one model.

    The stub is gold-keyed by task id, so it bypasses the prompt entirely
    and every model scores perfectly; it is a pipeline smoke path, never a
    result. Real runners are wrapped in BudgetedRunner so one ceiling
    covers the whole run rather than one ceiling per model, and in
    RecordingRunner so every completion is kept. ``model_id`` is sent to the
    provider verbatim. Prices are USD per 1M tokens from --price. A model
    without one raises here unless the caller explicitly declared the
    endpoint unmetered; absence of a rate is never a silent zero price.
    """
    if mode == RUNNER_STUB:
        return make_stub_runner(
            model_id, {t.id: json.dumps(t.gold, sort_keys=True) for t in tasks}
        )
    if mode == RUNNER_REPLAY:
        return ReplayRunner(model_id, replay)
    if prices is None or model_id not in prices:
        if not unmetered:
            raise ValueError(
                f"no token price for model {model_id!r}; pass an explicit sourced "
                "price or declare the endpoint unmetered"
            )
        price_in, price_out = 0.0, 0.0
    else:
        price_in, price_out = prices[model_id]
    runner = make_runner(
        "openai_compat",
        model_id=model_id,
        base_url=base_url,
        api_key_env="LOSSBENCH_API_KEY",
        cost_per_1k_in=price_in / 1000.0,
        cost_per_1k_out=price_out / 1000.0,
        **(sampling or {}),
    )
    runner = cast(ModelRunner, RetryingRunner(runner))
    if log is not None:
        runner = cast(
            ModelRunner,
            RecordingRunner(runner, log, record_provenance=record_provenance),
        )
    return runner if tracker is None else BudgetedRunner(runner, tracker)

def _evaluate_arm(
    runner_for_domain,
    seed: int,
    n_tasks: int,
    trials: int,
    max_steps: int,
    trial_seed_base: int | None = None,
    harness: str = HARNESS_ORACLE_FREE,
):
    """Evaluate one arm across all domains; returns (tasks, results, summary).

    ``runner_for_domain(domain, domain_tasks)`` builds the runner. Results
    are ordered task-major (all trials of task 0, then task 1, ...). The
    suite is generated with ``seed``; by default trial t is run with
    ``seed + t``. ``trial_seed_base`` exists only so a replay can address the
    seed values recorded in an old completions file; it is never a licence to
    relabel that file as a new run.
    """
    base = seed if trial_seed_base is None else trial_seed_base
    tasks = []
    results: list[TrialResult] = []
    for domain in DOMAINS:
        domain_tasks = generate_suite(domain, seed=seed, n_tasks=n_tasks // len(DOMAINS))
        runner = runner_for_domain(domain, domain_tasks)
        eval_harness: EvalHarness | OracleFreeEvalHarness
        if harness == HARNESS_ORACLE_FREE:
            eval_harness = OracleFreeEvalHarness(runner, max_steps=max_steps)
        elif harness == HARNESS_LEGACY_FROZEN:
            eval_harness = EvalHarness(runner, max_steps=max_steps)
        else:
            raise ValueError(f"unknown evaluation harness {harness!r}")
        tasks.extend(domain_tasks)
        results.extend(eval_harness.run_suite(domain_tasks, trials=trials, seed=base))
    return tasks, results, summarize_suite(results)

def _evaluate_model(
    model_id: str,
    seed: int,
    n_tasks: int,
    trials: int,
    mode: str,
    max_steps: int = 1,
    tracker=None,
    base_url=None,
    prices=None,
    sampling=None,
    log=None,
    replay=None,
    trial_seed_base: int | None = None,
    unmetered: bool = False,
    harness: str = HARNESS_ORACLE_FREE,
    record_provenance: dict | None = None,
):
    """Evaluate one model across all domains; returns (tasks, results, summary)."""
    return _evaluate_arm(
        lambda _domain, domain_tasks: _runner_for(
            model_id, domain_tasks, mode, tracker, base_url, prices, sampling, log, replay,
            unmetered=unmetered,
            record_provenance=record_provenance,
        ),
        seed,
        n_tasks,
        trials,
        max_steps,
        trial_seed_base=trial_seed_base,
        harness=harness,
    )

def _arm_classes(
    arm_ids: Sequence[str],
    references: set[str],
    use_stub: bool,
    model_class: str | None = None,
) -> dict:
    """Class of every arm: what kind of thing produced its answers.

    ``reference`` arms are the key-free floors and ceiling and ``stub`` is
    the gold-keyed smoke runner. A non-stub model arm has ``model_class``:
    ``llm_endpoint`` for a single-shot run against an OpenAI-compatible
    endpoint, ``llm_endpoint_retry_assisted`` when corrective retries were
    on (the retry tells the arm its answer failed, so its errors are not
    single-shot errors) and ``replayed_completions`` for a re-score from a
    completions file. Only ``llm_endpoint`` can count toward H1
    (``metrics.h1``).

    The class says which code path produced the answers. It does not prove
    that the endpoint is a language model; runconfig.json records the
    endpoint and the model ids the provider reported so that can be checked.
    """
    model = "stub" if use_stub else (model_class or CLASS_LLM)
    return {a: "reference" if a in references else model for a in arm_ids}

def _no_answer(result) -> bool:
    return bool(result.errored or not result.answered)

def _arm_diagnostics(arms: dict) -> dict:
    """Per-arm runner error rate and parse rate, over trials.

    A provider failure (after retries) is scored as an error. Reported in
    the H1 block so an arm's error count can be read against it.
    """
    out = {}
    for arm_id, (_tasks, results) in arms.items():
        n = len(results)
        out[arm_id] = {
            "runner_error_rate": sum(r.errored for r in results) / n if n else None,
            "runner_errored_trials": sum(r.errored for r in results),
            "parse_rate": sum(r.parse_ok for r in results) / n if n else None,
            # D008: a trial without an answer (failed call, empty content, no
            # JSON object, or an object with no verdict field).
            "no_answer_rate": sum(_no_answer(r) for r in results) / n if n else None,
            "no_answer_trials": sum(_no_answer(r) for r in results),
        }
    return out
