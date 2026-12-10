"""The paid-run path, driven end to end against a scripted client.

THE CLIENT HERE IS A TEST PROBE, NOT A MODEL. It looks answers up by prompt
hash and gets a fixed share of them wrong. Nothing these tests produce is
evidence about any model, and every run directory lives in a pytest tmp dir.

What is pinned:

1. A real run refuses to start when --max-cost is set and a model has no
   --price (an unpriced model was charged 0, so the ceiling never fired), and
   when it has neither a ceiling nor --unmetered.
2. Prices are USD per 1M tokens and the ceiling fires at the right spend.
3. runconfig.json records the endpoint, sampling parameters, the model id the
   provider reported and the hash of completions.jsonl; no credential is
   written.
4. Re-scoring from completions.jsonl reproduces the leaderboard rows and every
   paired comparison with zero calls, and is labelled a replay.
5. The H1 block carries each arm's runner error rate and parse rate.
6. A retry-assisted run yields no H1 evidence.
7. The claims gate (lossbench.eval.h1_protocol) rejects a run that is not the
   D005 run: wrong size, undeclared arms, replay, retry-assisted, missing or
   altered completions.
8. D007: an arm whose provider calls fail on about 10% of tasks gets no H1
   verdict and cannot pass the gate; a failed call that may have been billed
   is charged at its upper bound; the gate counts completions rows and reads
   the declaration at the recorded revision.
9. D008: the gate rejects rates that are not finite numbers or do not match
   the completions rows, an arm above the no-answer threshold, a missing or
   disagreeing no-answer sensitivity, and verdict counts that are not a
   recount of the pair rows. The scripted arms' wrong answers carry a
   `verdict` field, so they are answers under D008.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.artifact_manifest import verify_manifest  # noqa: E402
from lossbench.eval.h1_protocol import (  # noqa: E402
    D005_N_TASKS,
    declared_models,
    declared_models_at_revision,
    protocol_violations,
)
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402
from lossbench.runners import openai_compat, retry  # noqa: E402
from lossbench.runners.recording import COMPLETIONS_FILE, file_sha256  # noqa: E402
from scripts.check_artifact import check_real_artifact, compare_replay  # noqa: E402
from scripts.full_run import parse_prices, real_run_refusals  # noqa: E402

SEED = 7
N_TASKS = 300
ARMS = ("probe-a", "probe-b")
PROVIDER_SUFFIX = "-2026-01-snapshot"
PRICE_SOURCE_ARGS = [
    "--price-source", "probe-a=2026-12-10=scripted test fixture rate card",
    "--price-source", "probe-b=2026-12-10=scripted test fixture rate card",
]
PRICE_SOURCES = {
    "probe-a": {"date": "2026-12-10", "source": "scripted test fixture rate card"},
    "probe-b": {"date": "2026-12-10", "source": "scripted test fixture rate card"},
}
PROMPT_TOKENS = 500
COMPLETION_TOKENS = 40
SECRET = "sk-test-not-a-real-key"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bucket(task_id: str, modulus: int) -> int:
    return int(_sha(task_id)[:8], 16) % modulus


class _ScriptedClient:
    """Stands in for openai.OpenAI. A lookup table, not a model."""

    calls: list = []
    by_prompt: dict = {}
    # probe-a's provider call fails on 1 task in ``fail_modulus`` (and returns
    # no content on another). 20 is the flaky provider of the attack fixture;
    # the conforming 3,000-task fixture uses 500.
    fail_modulus = 20

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, timeout, **params):
        prompt = messages[0]["content"]
        task = type(self).by_prompt[_sha(prompt.split("\n\n", 1)[-1] if prompt.startswith(
            "Your previous answer") else prompt)]
        type(self).calls.append({"model": model, "task_id": task.id, "params": params})
        severity = task.severity.value
        bucket = _bucket(task.id, 20)
        fails = _bucket(task.id + "#fail", type(self).fail_modulus)
        if model == "probe-a" and fails == 0:
            raise RuntimeError("503 upstream unavailable")
        content: str | None = json.dumps(task.gold, sort_keys=True)
        if model == "probe-a" and fails == 1:
            content = None  # the provider returned no content
        elif model == "probe-a" and severity == "HIGH" and bucket < 10:
            content = json.dumps({"verdict": "wrong"})
        elif model == "probe-b" and severity in ("LOW", "MEDIUM") and bucket < 12:
            content = "I am not sure. " + json.dumps({"verdict": "wrong"})
        usage = SimpleNamespace(prompt_tokens=PROMPT_TOKENS, completion_tokens=COMPLETION_TOKENS)
        dump = {
            "model": model + PROVIDER_SUFFIX,
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
            model_dump=lambda: dump,
        )


def _index_suite(seed: int, n_tasks: int) -> None:
    for domain in DOMAINS:
        for task in generate_suite(domain, seed=seed, n_tasks=n_tasks // len(DOMAINS)):
            _ScriptedClient.by_prompt[_sha(task.prompt)] = task


def _only_run_dir(root: Path) -> Path:
    (run_dir,) = [p for p in root.iterdir() if p.is_dir()]
    return run_dir


def _docs(run_dir: Path) -> dict:
    return {
        name: json.loads((run_dir / f"{name}.json").read_text())
        for name in ("leaderboard", "runconfig", "intervals")
    }


@pytest.fixture(scope="module")
def patched():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOSSBENCH_API_KEY", SECRET)
        mp.delenv("LOSSBENCH_BASE_URL", raising=False)
        mp.setattr(openai_compat.openai, "OpenAI", _ScriptedClient)
        mp.setattr(retry.time, "sleep", lambda _s: None)
        _index_suite(SEED, N_TASKS)
        yield mp


@pytest.fixture(scope="module")
def real_run(patched, tmp_path_factory):
    out = tmp_path_factory.mktemp("real")
    _ScriptedClient.calls.clear()
    full_run.main(
        [
            "--out", str(out), "--seed", str(SEED), "--n-tasks", str(N_TASKS),
            "--trials", "1", "--models", ",".join(ARMS),
            "--base-url", f"http://user:{SECRET}@127.0.0.1:9/v1?api_key={SECRET}",
            "--max-cost", "5", "--price", "probe-a=1,4", "--price", "probe-b=2,8",
            *PRICE_SOURCE_ARGS, "--temperature", "0", "--max-tokens", "64",
        ]
    )
    run_dir = _only_run_dir(out)
    return run_dir, list(_ScriptedClient.calls)


# 1. refusals -----------------------------------------------------------------


def test_prices_parse_as_usd_per_million_tokens():
    assert parse_prices(["m=1,4", "n = 0.25,0.5"]) == {"m": (1.0, 4.0), "n": (0.25, 0.5)}
    for bad in ("m", "m=1", "m=1,2,3", "=1,2", "m=a,b", "m=-1,2", "m=nan,1"):
        with pytest.raises(ValueError):
            parse_prices([bad])
    with pytest.raises(ValueError, match="given twice"):
        parse_prices(["m=1,2", "m=2,3"])


def test_a_real_run_with_a_ceiling_refuses_an_unpriced_model():
    refusals = real_run_refusals(
        ["a", "b"], True, {"a": (1.0, 4.0)}, max_cost=10.0, unmetered=False, base_url="http://x/v1",
        price_sources={"a": {"date": "2026-12-10", "source": "test fixture rate card"}},
    )
    assert len(refusals) == 1 and "['b']" in refusals[0]
    assert "ceiling would never fire" in refusals[0]


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"max_cost": 0.0, "unmetered": False}, "needs a spend ceiling"),
        ({"max_cost": 5.0, "unmetered": True}, "mutually exclusive"),
        ({"models_given": False}, "placeholders"),
        ({"base_url": None}, "name its endpoint"),
        ({"prices": {"a": (0.0, 0.0), "b": (1.0, 1.0)}}, "priced at 0"),
        ({"prices": {"a": (1.0, 1.0), "b": (1.0, 1.0), "c": (1.0, 1.0)}}, "not in the run"),
    ],
)
def test_other_unsafe_real_run_configurations_are_refused(kwargs, needle):
    base = {
        "model_ids": ["a", "b"],
        "models_given": True,
        "prices": {"a": (1.0, 4.0), "b": (1.0, 4.0)},
        "max_cost": 5.0,
        "unmetered": False,
        "base_url": "http://x/v1",
        "price_sources": {
            "a": {"date": "2026-12-10", "source": "test fixture rate card"},
            "b": {"date": "2026-12-10", "source": "test fixture rate card"},
        },
    }
    refusals = real_run_refusals(**{**base, **kwargs})
    assert any(needle in r for r in refusals), refusals


def test_safe_real_run_configurations_are_not_refused():
    priced = {"a": (1.0, 4.0), "b": (1.0, 4.0)}
    assert real_run_refusals(
        ["a", "b"], True, priced, 5.0, False, "http://x/v1",
        {
            "a": {"date": "2026-12-10", "source": "test fixture rate card"},
            "b": {"date": "2026-12-10", "source": "test fixture rate card"},
        },
    ) == []
    assert real_run_refusals(["a", "b"], True, {}, 0.0, True, "http://x/v1") == []


def test_the_cli_refuses_before_any_call(patched, tmp_path, capsys):
    _ScriptedClient.calls.clear()
    with pytest.raises(SystemExit) as exc:
        full_run.main(
            [
                "--out", str(tmp_path), "--n-tasks", "30", "--trials", "1",
                "--models", "probe-a,probe-b", "--base-url", "http://127.0.0.1:9/v1",
                "--max-cost", "0.01", "--price", "probe-a=1,4",
                "--price-source", "probe-a=2026-12-10=scripted test fixture rate card",
            ]
        )
    assert exc.value.code == 2
    assert "have no --price: ['probe-b']" in capsys.readouterr().err
    assert _ScriptedClient.calls == []
    assert list(tmp_path.iterdir()) == []  # no run directory, nothing to mistake for a run


# 2. price units and the ceiling ------------------------------------------------


def test_spend_is_priced_per_million_tokens(real_run):
    run_dir, calls = real_run
    endpoint = _docs(run_dir)["runconfig"]["endpoint"]
    per_call = {
        "probe-a": (PROMPT_TOKENS * 1 + COMPLETION_TOKENS * 4) / 1e6,
        "probe-b": (PROMPT_TOKENS * 2 + COMPLETION_TOKENS * 8) / 1e6,
    }
    records = [json.loads(x) for x in (run_dir / COMPLETIONS_FILE).read_text().splitlines()]
    metered = sum(per_call[r["arm"]] for r in records if r["error"] is None)
    # D007: a failed call with no HTTP status may have been billed, so each of
    # its three attempts is charged at the upper bound (prompt bytes + 64
    # prompt tokens, max_tokens completion tokens). Metered spend is exact.
    failed = [r for r in records if r["error"] is not None]
    assert failed and all(r["possible_charge"] > 0 for r in failed)
    bound = sum(r["possible_charge"] for r in failed)
    assert endpoint["spend_upper_bound_part_usd"] == pytest.approx(bound)
    assert endpoint["spend_usd"] - endpoint["spend_upper_bound_part_usd"] == pytest.approx(metered)
    assert endpoint["n_possibly_billed_failures"] == len(failed)
    assert endpoint["n_completions_without_usage"] == 0
    assert 0.0 < endpoint["spend_usd"] < 1.0  # 600 calls of ~540 tokens are cents, not dollars


def test_the_ceiling_stops_the_run_at_the_priced_spend(patched, tmp_path):
    _index_suite(101, 60)
    _ScriptedClient.calls.clear()
    full_run.main(
        [
            "--out", str(tmp_path), "--seed", "101", "--n-tasks", "60", "--trials", "1",
            "--models", "probe-b", "--base-url", "http://127.0.0.1:9/v1",
            "--max-cost", "0.01", "--price", "probe-b=2,8",
            "--price-source", "probe-b=2026-12-10=scripted test fixture rate card",
        ]
    )
    per_call = (PROMPT_TOKENS * 2 + COMPLETION_TOKENS * 8) / 1e6
    assert len(_ScriptedClient.calls) == int(0.01 / per_call)  # 7, not 0 and not 60
    docs = _docs(_only_run_dir(tmp_path))
    assert docs["leaderboard"]["partial"] is True
    assert docs["leaderboard"]["banner"] == "PARTIAL RUN — BUDGET-ABORTED"
    assert docs["intervals"]["h1"]["evidence"] == "none"
    assert docs["runconfig"]["endpoint"]["completions"]["status"] == "budget-aborted"
    assert docs["runconfig"]["endpoint"]["provider_model_ids"] == {
        "probe-b": ["probe-b" + PROVIDER_SUFFIX]
    }
    assert protocol_violations(_only_run_dir(tmp_path), ["probe-b"])


# 3. provenance -----------------------------------------------------------------


def test_runconfig_records_endpoint_sampling_and_provider_model(real_run):
    run_dir, calls = real_run
    endpoint = _docs(run_dir)["runconfig"]["endpoint"]
    assert endpoint["base_url"] == "http://127.0.0.1:9/v1"
    assert endpoint["temperature"] == 0.0
    assert endpoint["max_tokens"] == 64
    assert endpoint["provider_model_ids"] == {a: [a + PROVIDER_SUFFIX] for a in ARMS}
    assert endpoint["prices_usd_per_1m_tokens"]["probe-b"] == {"prompt": 2.0, "completion": 8.0}
    assert endpoint["max_cost_usd"] == 5.0 and endpoint["unmetered"] is False
    reporting = endpoint["cost_reporting"]
    assert reporting["schema"] == "lossbench-token-cost-reporting-v1"
    assert reporting["rates_are_live_verified"] is False
    assert reporting["models"]["probe-b"]["rate_source"] == "scripted test fixture rate card"
    assert reporting["models"]["probe-b"]["rate_date"] == "2026-12-10"
    rows = _docs(run_dir)["leaderboard"]["models"]
    assert all("mean_token_cost_usd_per_task" in row and "total_cost" not in row for row in rows)
    card = (run_dir / "model_cards" / "probe-b.md").read_text()
    assert "mean endpoint token cost per task" in card
    assert "rate source: scripted test fixture rate card; rate date: 2026-12-10" in card
    assert {c["params"]["temperature"] for c in calls} == {0.0}
    assert {c["params"]["max_tokens"] for c in calls} == {64}
    assert {c["model"] for c in calls} == set(ARMS)  # the id is sent verbatim


def test_mean_token_cost_is_per_task_with_all_trials_not_per_trial(patched, tmp_path):
    _ScriptedClient.calls.clear()
    full_run.main(
        [
            "--out", str(tmp_path), "--seed", str(SEED), "--n-tasks", "3",
            "--trials", "2", "--models", "probe-b",
            "--base-url", "http://127.0.0.1:9/v1", "--max-cost", "1",
            "--price", "probe-b=2,8",
            "--price-source", "probe-b=2026-12-10=scripted test fixture rate card",
            "--temperature", "0", "--max-tokens", "64",
        ]
    )
    row = _docs(_only_run_dir(tmp_path))["leaderboard"]["models"][0]
    per_call = (PROMPT_TOKENS * 2 + COMPLETION_TOKENS * 8) / 1e6
    assert row["mean_token_cost_usd_per_task"] == pytest.approx(per_call * 2)


def test_no_credential_is_written_to_the_run_directory(real_run):
    run_dir, _calls = real_run
    for path in run_dir.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".md"):
            assert SECRET not in path.read_text(), path.name


def test_a_new_real_run_writes_a_valid_manifest(real_run):
    run_dir, _calls = real_run
    errors, _warnings = verify_manifest(run_dir)  # tmp dir: no git HEAD anchor exists
    assert errors == []
    manifest = json.loads((run_dir / "artifact_manifest.json").read_text())
    paths = {entry["path"] for entry in manifest["files"]}
    assert {
        "completions.jsonl",
        "contamination_certificate.json",
        "intervals.json",
        "leaderboard.json",
        "report.md",
        "runconfig.json",
        "model_cards/probe-a.md",
        "model_cards/probe-b.md",
    } <= paths
    assert "artifact_manifest.json" not in paths
    assert "workload.duckdb" not in paths


def test_every_call_is_persisted_with_its_outcome(real_run):
    run_dir, calls = real_run
    records = [json.loads(x) for x in (run_dir / COMPLETIONS_FILE).read_text().splitlines()]
    assert len(records) == 2 * N_TASKS
    completions = _docs(run_dir)["runconfig"]["endpoint"]["completions"]
    assert completions["sha256"] == file_sha256(run_dir / COMPLETIONS_FILE)
    assert completions["n_calls"] == 2 * N_TASKS
    errors = [r for r in records if r["error"] is not None]
    assert errors and all(r["arm"] == "probe-a" and r["text"] is None for r in errors)
    assert completions["n_provider_errors"] == len(errors)
    assert len(calls) == 2 * N_TASKS + 2 * len(errors)  # each failure was retried twice
    empty = [r for r in records if r["error"] is None and r["text"] is None]
    assert empty and all(r["text_was_string"] is False for r in empty)
    preamble = [r for r in records if (r["text"] or "").startswith("I am not sure.")]
    assert preamble, "the completion is stored as returned, not as parsed"


# 4. replay ---------------------------------------------------------------------


def test_rescoring_from_stored_completions_reproduces_the_run(real_run, tmp_path, monkeypatch):
    run_dir, _calls = real_run
    monkeypatch.delenv("LOSSBENCH_API_KEY")  # a replay needs no key
    _ScriptedClient.calls.clear()
    full_run.main(
        [
            "--out", str(tmp_path), "--seed", str(SEED), "--n-tasks", str(N_TASKS),
            "--trials", "1", "--models", ",".join(ARMS),
            "--replay-completions", str(run_dir / COMPLETIONS_FILE),
        ]
    )
    assert _ScriptedClient.calls == []
    original, replayed = _docs(run_dir), _docs(_only_run_dir(tmp_path))

    def rows(doc):
        return [
            {k: v for k, v in row.items() if k != "mean_duration_ms"}
            for row in doc["leaderboard"]["models"] + doc["leaderboard"]["floors"]
        ]

    assert rows(replayed) == rows(original)
    assert replayed["leaderboard"]["cost_reporting"] == original["leaderboard"]["cost_reporting"]
    replay_card = (_only_run_dir(tmp_path) / "model_cards" / "probe-b.md").read_text()
    assert "mean endpoint token cost per task" in replay_card
    assert compare_replay(run_dir, _only_run_dir(tmp_path))  # what `make artifact-check` runs
    assert replayed["intervals"]["comparisons"] == original["intervals"]["comparisons"]
    assert replayed["intervals"]["families"] == original["intervals"]["families"]
    for arm in ARMS:
        for key in ("pass_rate", "erring_tasks", "runner_error_rate", "parse_rate"):
            assert (
                replayed["intervals"]["h1"]["arms"][arm][key]
                == original["intervals"]["h1"]["arms"][arm][key]
            )
    # ... and it is labelled as a replay everywhere, never as a run.
    assert replayed["leaderboard"]["runner"] == "replay"
    assert replayed["leaderboard"]["partial"] is True
    assert "REPLAY" in replayed["leaderboard"]["banner"]
    assert replayed["intervals"]["runner"] == "replay"
    assert set(replayed["intervals"]["arm_class"][a] for a in ARMS) == {"replayed_completions"}
    assert replayed["intervals"]["h1"]["evidence"] == "none"
    # D007: the replay also re-scores the pairs under the endpoint-arm rule so
    # the original's pair rows and verdicts can be checked; never as evidence.
    rescored = replayed["intervals"]["h1_rescored_for_comparison"]
    assert rescored["evidence"] == "none" and "never cite" in rescored["status"]
    assert rescored["pairs"] == original["intervals"]["h1"]["pairs"]
    assert "endpoint" not in replayed["runconfig"]
    assert replayed["runconfig"]["replay"]["completions_sha256"] == file_sha256(
        run_dir / COMPLETIONS_FILE
    )
    assert protocol_violations(_only_run_dir(tmp_path), list(ARMS))


def test_a_replay_that_does_not_match_the_run_is_refused(real_run, tmp_path):
    run_dir, _calls = real_run
    with pytest.raises(SystemExit, match="does not reproduce the recorded run"):
        full_run.main(
            [
                "--out", str(tmp_path), "--seed", "8", "--n-tasks", "30", "--trials", "1",
                "--models", ",".join(ARMS),
                "--replay-completions", str(run_dir / COMPLETIONS_FILE),
            ]
        )
    assert not list(tmp_path.glob("*/leaderboard.json"))


def test_artifact_check_rejects_a_real_artifact_whose_completions_changed(
    real_run, tmp_path
):
    run_dir, _calls = real_run
    runconfig = _docs(run_dir)["runconfig"]
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    lines = (run_dir / COMPLETIONS_FILE).read_text().splitlines()
    (tampered / COMPLETIONS_FILE).write_text("\n".join(lines[:-1]) + "\n")
    assert check_real_artifact(tampered, runconfig, tmp_path / "out") is False
    assert check_real_artifact(tmp_path, {**runconfig, "endpoint": None}, tmp_path / "o2") is False


def test_artifact_check_rejects_an_h1_verdict_the_completions_do_not_give(
    d005_run, tmp_path, monkeypatch
):
    """D007. The replay compared arm rows only, so an edited pair verdict in
    intervals.json survived `make artifact-check`."""
    monkeypatch.delenv("LOSSBENCH_API_KEY")
    full_run.main(
        [
            "--out", str(tmp_path / "replay"), "--seed", str(SEED),
            "--n-tasks", str(D005_N_TASKS), "--trials", "1", "--models", ",".join(ARMS),
            "--replay-completions", str(d005_run / COMPLETIONS_FILE),
        ]
    )
    replayed = _only_run_dir(tmp_path / "replay")
    assert compare_replay(d005_run, replayed)
    forged = tmp_path / "forged"
    forged.mkdir()
    for name in ("leaderboard", "runconfig", "intervals"):
        doc = json.loads((d005_run / f"{name}.json").read_text())
        if name == "intervals":
            pair = _pair({"intervals": doc})
            assert pair["verdict"] == "supported"
            pair["verdict"] = "not_observed"
        (forged / f"{name}.json").write_text(json.dumps(doc))
    assert compare_replay(forged, replayed) is False


# 5. runner errors in the H1 block ------------------------------------------------


def test_h1_block_reports_runner_error_rate_and_parse_rate_per_arm(real_run):
    run_dir, _calls = real_run
    docs = _docs(run_dir)
    h1 = docs["intervals"]["h1"]
    records = [json.loads(x) for x in (run_dir / COMPLETIONS_FILE).read_text().splitlines()]
    # D008: a completion with null content is a provider failure like a call
    # that raised; the scripted client gives probe-a both kinds.
    raised = sum(r["error"] is not None for r in records)
    n_err = sum(r["error"] is not None or r["text"] is None for r in records)
    a, b = h1["arms"]["probe-a"], h1["arms"]["probe-b"]
    assert n_err > raised > 0
    assert a["runner_errored_trials"] == n_err > 0
    assert a["no_answer_trials"] == n_err and b["no_answer_rate"] == 0.0
    assert a["runner_error_rate"] == pytest.approx(n_err / N_TASKS)
    assert a["parse_rate"] < 1.0
    assert b["runner_error_rate"] == 0.0 and b["parse_rate"] == 1.0
    assert h1["arms"]["rule_oracle"]["runner_error_rate"] == 0.0
    by_id = {row["model_id"]: row for row in docs["leaderboard"]["models"]}
    assert by_id["probe-a"]["error_rate"] == pytest.approx(a["runner_error_rate"])
    assert h1["evidence"] == "model" and h1["status"] == "tested"
    assert docs["intervals"]["arm_class"]["probe-a"] == "llm_endpoint"


# 6. retry-assisted ---------------------------------------------------------------


def test_a_retry_assisted_run_is_not_h1_evidence(patched, tmp_path):
    _index_suite(SEED, 60)
    full_run.main(
        [
            "--out", str(tmp_path), "--seed", str(SEED), "--n-tasks", "60", "--trials", "1",
            "--max-steps", "3", "--models", ",".join(ARMS),
            "--base-url", "http://127.0.0.1:9/v1", "--unmetered",
        ]
    )
    run_dir = _only_run_dir(tmp_path)
    docs = _docs(run_dir)
    h1 = docs["intervals"]["h1"]
    assert h1["evidence"] == "none" and h1["pairs"] == []
    assert "retry-assisted" in h1["status"]
    assert set(docs["intervals"]["arm_class"][a] for a in ARMS) == {
        "llm_endpoint_retry_assisted"
    }
    assert docs["runconfig"]["endpoint"]["unmetered"] is True
    assert any("retry-assisted" in v for v in protocol_violations(run_dir, list(ARMS)))


# 7. the claims gate ----------------------------------------------------------------


def _pair(docs: dict) -> dict:
    (pair,) = [
        p for p in docs["intervals"]["h1"]["pairs"] if {p["arm_a"], p["arm_b"]} == set(ARMS)
    ]
    return pair


def _arm_row(docs: dict, arm: str = "probe-a") -> dict:
    return docs["intervals"]["h1"]["arms"][arm]


def test_declared_models_reads_the_last_declaration():
    assert declared_models("no declaration here") is None
    text = "x\nH1-RUN-MODELS: `a/b`, c\n\ny\nH1-RUN-MODELS: a/b, d\n"
    assert declared_models(text) == ["a/b", "d"]


def test_a_scripted_300_task_run_cannot_measure_h1(real_run):
    """The verifier's probe: a complete, non-partial openai_compat artifact
    with a tested model-evidence H1 block passed the old gate."""
    run_dir, _calls = real_run
    docs = _docs(run_dir)
    assert docs["leaderboard"]["runner"] == "openai_compat"
    assert docs["leaderboard"]["partial"] is False
    h1 = docs["intervals"]["h1"]
    assert h1["evidence"] == "model"
    undeclared = protocol_violations(run_dir, None)
    assert any("n_tasks" in v for v in undeclared)
    assert any("H1-RUN-MODELS" in v for v in undeclared)
    assert any("n_tasks" in v for v in protocol_violations(run_dir, list(ARMS)))


def test_a_flaky_provider_cannot_yield_a_model_verdict(real_run):
    """D007. probe-a's provider call fails on about 1 task in 20. Those
    failures score as errors, so before D007 this run reached a verdict with
    ``evidence: model`` on an error pattern that is partly the provider's."""
    run_dir, _calls = real_run
    h1 = _docs(run_dir)["intervals"]["h1"]
    assert h1["max_runner_error_rate"] == 0.01
    assert h1["arms"]["probe-a"]["runner_error_rate"] > h1["max_runner_error_rate"]
    assert h1["evidence"] == "model"
    assert h1["n_supported"] == 0 and h1["n_not_observed"] == 0
    (pair,) = [p for p in h1["pairs"] if {p["arm_a"], p["arm_b"]} == set(ARMS)]
    assert pair["verdict"] == "no_verdict"
    assert "exceeds 0.01 (D007)" in pair["verdict_reason"]
    assert pair["runner_error_sensitivity"]["dropped_tasks"] > 0
    violations = protocol_violations(run_dir, list(ARMS))
    assert any("above the D007 threshold" in v for v in violations)
    assert any("no pair reached a verdict" in v for v in violations)


@pytest.fixture(scope="module")
def d005_run(patched, tmp_path_factory):
    """A complete seed-7, 3,000-task, two-arm scripted run: the D005 shape.

    probe-a's provider fails on about 1 task in 500, under the D007
    threshold. STILL A LOOKUP TABLE, NOT A MODEL: the gate cannot tell, which
    is why docs/DECISIONS.md also asks for the arms to be declared.
    """
    out = tmp_path_factory.mktemp("d005")
    _index_suite(SEED, D005_N_TASKS)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_ScriptedClient, "fail_modulus", 500)
        full_run.main(
            [
                "--out", str(out), "--seed", str(SEED), "--n-tasks", str(D005_N_TASKS),
                "--trials", "1", "--models", ",".join(ARMS),
                "--base-url", "http://127.0.0.1:9/v1",
                "--max-cost", "50", "--price", "probe-a=1,4", "--price", "probe-b=2,8",
                *PRICE_SOURCE_ARGS,
                "--temperature", "0", "--max-tokens", "64",
            ]
        )
    return _only_run_dir(out)


def _conforming_copy(run_dir: Path, dest: Path) -> Path:
    """The 3,000-task scripted run with its git state EDITED to clean.

    The test tree is dirty whenever work is in progress; nothing else is
    edited. Used only to show which single departures the gate catches.
    """
    dest.mkdir()
    docs = _docs(run_dir)
    docs["runconfig"]["git_dirty"] = False
    for name, doc in docs.items():
        (dest / f"{name}.json").write_text(json.dumps(doc))
    (dest / COMPLETIONS_FILE).write_bytes((run_dir / COMPLETIONS_FILE).read_bytes())
    return dest


def test_the_d005_shaped_run_has_few_provider_failures_and_a_guarded_verdict(d005_run):
    h1 = _docs(d005_run)["intervals"]["h1"]
    rate = h1["arms"]["probe-a"]["runner_error_rate"]
    assert 0.0 < rate <= h1["max_runner_error_rate"]
    (pair,) = [p for p in h1["pairs"] if {p["arm_a"], p["arm_b"]} == set(ARMS)]
    sens = pair["runner_error_sensitivity"]
    assert sens["dropped_tasks"] == h1["arms"]["probe-a"]["runner_errored_trials"] > 0
    assert pair["verdict"] == sens["verdict"] == "supported"
    # D008: a completion with null content is a provider failure too, so the
    # count holds raised failures and null-content rows; every other
    # completion of both arms is an answer, right or wrong.
    rows = [
        json.loads(x) for x in (d005_run / COMPLETIONS_FILE).read_text().splitlines()
    ]
    raised = sum(r["arm"] == "probe-a" and r["error"] is not None for r in rows)
    null = sum(r["arm"] == "probe-a" and r["error"] is None and r["text"] is None for r in rows)
    assert raised > 0 and null > 0
    assert h1["arms"]["probe-a"]["runner_errored_trials"] == raised + null
    assert h1["arms"]["probe-a"]["no_answer_trials"] == raised + null
    assert h1["arms"]["probe-b"]["no_answer_rate"] == 0.0
    assert pair["no_answer_sensitivity"]["dropped_tasks"] == raised + null
    assert pair["no_answer_sensitivity"]["verdict"] == "supported"
    # Neither scripted arm errs on a CRITICAL task, so the tail guard applies:
    # the principal_risk interval has to clear what about three unseen
    # CRITICAL errors would cost. Here probe-a's HIGH errors are enough.
    risk = pair["profiles"]["principal_risk"]
    guard = risk["tail_guard"]
    assert "CRITICAL" in guard["zero_error_severities"] and guard["margin"] > 290_000
    assert guard["clears"] is True and min(map(abs, risk["loss_diff_ci"])) > guard["margin"]
    assert risk["flip"] is risk["flip_before_tail_guard"] is True


def _rewrite_completions(run_dir: Path, lines: list[str]) -> None:
    """Replace completions.jsonl and make runconfig agree with it, as someone
    hiding the change would."""
    (run_dir / COMPLETIONS_FILE).write_text("\n".join(lines) + "\n")
    runconfig = json.loads((run_dir / "runconfig.json").read_text())
    runconfig["endpoint"]["completions"].update(
        sha256=file_sha256(run_dir / COMPLETIONS_FILE), n_calls=len(lines)
    )
    (run_dir / "runconfig.json").write_text(json.dumps(runconfig))


def test_the_gate_counts_completions_rows(d005_run, tmp_path):
    """D007. The hash check alone passed a truncated completions.jsonl whose
    recorded hash had been rewritten to match."""
    lines = (d005_run / COMPLETIONS_FILE).read_text().splitlines()
    assert len(lines) == 2 * D005_N_TASKS
    rows = [json.loads(x) for x in lines]
    first_b = next(i for i, r in enumerate(rows) if r["arm"] == "probe-b")
    first_error = next(i for i, r in enumerate(rows) if r["error"] is not None)
    first_null = next(
        i for i, r in enumerate(rows) if r["error"] is None and r["text"] is None
    )
    healed = {**rows[first_error], "error": None, "text": "{}", "text_was_string": True}
    cases = {
        "truncated": (lines[:-1], "2999 rows for probe-b"),
        "short": (lines[:300], "rows for probe-a"),
        "duplicated": (lines[:-1] + [lines[first_b]], "duplicate (arm, task, seed, step)"),
        "stray arm": (
            lines[:-1] + [json.dumps({**rows[-1], "arm": "probe-c"})],
            "arms that are not in the run",
        ),
        "healed failure": (
            lines[:first_error] + [json.dumps(healed)] + lines[first_error + 1 :],
            "provider-failure rows for probe-a",
        ),
        "not json": (lines[:-1] + ["{not json"], "not readable JSON lines"),
        # D008: a null-content row rewritten into an answer, an answer blanked
        # out, and an answer replaced by a provider message.
        "healed null": (
            lines[:first_null]
            + [json.dumps({**rows[first_null], "text": "{}", "text_was_string": True})]
            + lines[first_null + 1 :],
            "provider-failure rows for probe-a",
        ),
        "blanked": (
            lines[:-1] + [json.dumps({**rows[-1], "text": "  "})],
            "provider-failure rows for probe-b",
        ),
        "soft failure": (
            lines[:-1] + [json.dumps({**rows[-1], "text": "upstream overloaded"})],
            "rows without an answer for probe-b",
        ),
        "error object": (
            lines[:-1] + [json.dumps({**rows[-1], "text": '{"error": "overloaded"}'})],
            "rows without an answer for probe-b",
        ),
    }
    for name, (new_lines, expected) in cases.items():
        bad = _conforming_copy(d005_run, tmp_path / name.replace(" ", "_"))
        assert protocol_violations(bad, list(ARMS)) == []
        _rewrite_completions(bad, new_lines)
        violations = protocol_violations(bad, list(ARMS))
        assert any(expected in v for v in violations), (name, violations)
        assert not any("does not match the hash" in v for v in violations), name


def _git(repo: Path, *argv: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", *argv],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def test_the_arms_must_be_declared_at_the_recorded_revision(d005_run, tmp_path):
    """D007. The declaration was read from the working tree only, so a line
    added after the run made the run look declared in advance."""
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    _git(repo, "init", "-q")
    decisions = repo / "docs" / "DECISIONS.md"
    decisions.write_text("# Decisions\n\nNo arms yet.\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "before")
    before = _git(repo, "rev-parse", "HEAD")
    decisions.write_text(f"# Decisions\n\nH1-RUN-MODELS: {', '.join(ARMS)}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "declare")
    declared_at = _git(repo, "rev-parse", "HEAD")
    decisions.write_text("# Decisions\n\nH1-RUN-MODELS: probe-a, someone-else\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "redeclare")
    redeclared = _git(repo, "rev-parse", "HEAD")

    assert declared_models_at_revision(repo, before) == (None, None)
    assert declared_models_at_revision(repo, declared_at) == (list(ARMS), None)
    assert declared_models_at_revision(tmp_path, before) == (None, "not a git checkout")

    def violations(revision, name: str) -> list[str]:
        run = _conforming_copy(d005_run, tmp_path / name)
        runconfig = json.loads((run / "runconfig.json").read_text())
        runconfig["git_revision"] = revision
        (run / "runconfig.json").write_text(json.dumps(runconfig))
        return protocol_violations(run, list(ARMS), repo=repo)

    assert violations(declared_at, "ok") == []
    assert any("declared after the run" in v for v in violations(before, "late"))
    assert any(
        "not the arms declared at the recorded revision" in v
        for v in violations(redeclared, "other")
    )
    assert any("not in this repository" in v for v in violations("0" * 40, "unknown"))
    assert any("not a full commit id" in v for v in violations("abc1234", "short"))
    assert any("not a full commit id" in v for v in violations(None, "none"))
    # Outside a git checkout there is no revision to read; the working tree stands.
    run = _conforming_copy(d005_run, tmp_path / "archive")
    assert protocol_violations(run, list(ARMS), repo=tmp_path / "archive") == []


def test_the_gate_passes_only_the_declared_d005_configuration(d005_run, tmp_path):
    good = _conforming_copy(d005_run, tmp_path / "good")
    assert protocol_violations(good, list(ARMS)) == []
    assert protocol_violations(good, ["probe-a", "someone-else"])
    assert protocol_violations(good, None)

    def broken(name: str, mutate) -> list[str]:
        bad = tmp_path / name
        bad.mkdir()
        docs = copy.deepcopy(_docs(good))
        mutate(docs)
        for doc_name, doc in docs.items():
            (bad / f"{doc_name}.json").write_text(json.dumps(doc))
        (bad / COMPLETIONS_FILE).write_bytes((good / COMPLETIONS_FILE).read_bytes())
        return protocol_violations(bad, list(ARMS))

    mutations = {
        "seed": lambda d: d["runconfig"].update(seed=8),
        "trials": lambda d: d["leaderboard"].update(trials=3),
        "steps": lambda d: d["runconfig"].update(max_steps=8),
        "mode": lambda d: d["runconfig"].update(metric_mode="retry_assisted"),
        "partial": lambda d: d["leaderboard"].update(partial=True),
        "stub": lambda d: d["leaderboard"].update(runner="stub"),
        "replay": lambda d: d["intervals"].update(runner="replay"),
        "dirty": lambda d: d["runconfig"].update(git_dirty=True),
        "class": lambda d: d["intervals"]["arm_class"].update({"probe-a": "trained_local"}),
        "control": lambda d: d["intervals"]["h1"].update(evidence="positive_control"),
        "noverdict": lambda d: d["intervals"]["h1"].update(n_supported=0, n_not_observed=0),
        "noerr": lambda d: d["intervals"]["h1"]["arms"]["probe-a"].pop("runner_error_rate"),
        "noendpoint": lambda d: d["runconfig"].pop("endpoint"),
        "nourl": lambda d: d["runconfig"]["endpoint"].update(base_url=None),
        "notemp": lambda d: d["runconfig"]["endpoint"].pop("temperature"),
        "noprovider": lambda d: d["runconfig"]["endpoint"]["provider_model_ids"].update(
            {"probe-b": []}
        ),
        "hash": lambda d: d["runconfig"]["endpoint"]["completions"].update(sha256="0" * 64),
        "threearms": lambda d: d["runconfig"]["model_ids"].append("probe-c"),
        "ntasks": lambda d: d["runconfig"].update(n_tasks=300),
        # D007
        "errrate": lambda d: d["intervals"]["h1"]["arms"]["probe-a"].update(
            runner_error_rate=0.05
        ),
        "nothreshold": lambda d: d["intervals"]["h1"].pop("max_runner_error_rate"),
        "nosensitivity": lambda d: _pair(d).update(runner_error_sensitivity=None),
        "sensitivitydiffers": lambda d: _pair(d)["runner_error_sensitivity"].update(
            verdict="not_observed"
        ),
        "notailguard": lambda d: _pair(d)["profiles"]["principal_risk"].pop("tail_guard"),
        "tailoverride": lambda d: _pair(d)["profiles"]["principal_risk"]["tail_guard"].update(
            clears=False
        ),
        "ncalls": lambda d: d["runconfig"]["endpoint"]["completions"].update(n_calls=600),
        "errcount": lambda d: d["intervals"]["h1"]["arms"]["probe-a"].update(
            runner_errored_trials=0
        ),
        # D008
        "nanrate": lambda d: _arm_row(d).update(runner_error_rate=float("nan")),
        "nanparse": lambda d: _arm_row(d).update(parse_rate=float("nan")),
        "nannoanswer": lambda d: _arm_row(d).update(no_answer_rate=float("nan")),
        "boolrate": lambda d: _arm_row(d).update(runner_error_rate=False),
        "ratenotcount": lambda d: _arm_row(d).update(runner_error_rate=0.0),
        "parsenotcount": lambda d: _arm_row(d).update(parse_rate=1.0),
        "noanswernotcount": lambda d: _arm_row(d).update(no_answer_rate=0.0),
        "noanswercount": lambda d: _arm_row(d).update(no_answer_trials=0),
        "noanswerrate": lambda d: _arm_row(d).update(no_answer_rate=0.06),
        "nonoanswer": lambda d: _arm_row(d).pop("no_answer_rate"),
        "nonoanswerthreshold": lambda d: d["intervals"]["h1"].pop("max_no_answer_rate"),
        "nonoanswerblock": lambda d: d["intervals"]["h1"].pop("no_answer_sensitivity"),
        "nonoanswersens": lambda d: _pair(d).pop("no_answer_sensitivity"),
        "noanswersensdiffers": lambda d: _pair(d)["no_answer_sensitivity"].update(
            verdict="not_observed"
        ),
        "pairsemptied": lambda d: d["intervals"]["h1"].update(pairs=[]),
        "pairsnone": lambda d: d["intervals"]["h1"].update(pairs=None),
        "countinflated": lambda d: d["intervals"]["h1"].update(n_supported=2),
        "countbool": lambda d: d["intervals"]["h1"].update(n_supported=True),
        "verdictrewritten": lambda d: _pair(d).update(verdict="no_verdict"),
        "pairdoubled": lambda d: d["intervals"]["h1"]["pairs"].append(
            copy.deepcopy(_pair(d))
        ),
        "otherpair": lambda d: _pair(d).update(arm_b="rule_oracle"),
    }
    expected = {
        "nanrate": "not a number between 0 and 1",
        "nanparse": "not a number between 0 and 1",
        "nannoanswer": "not a number between 0 and 1",
        "boolrate": "not a number between 0 and 1",
        "ratenotcount": "states runner_error_rate",
        "parsenotcount": "states parse_rate",
        "noanswernotcount": "states no_answer_rate",
        "noanswercount": "rows without an answer for probe-a",
        "noanswerrate": "above the D008 threshold",
        "nonoanswer": "no D008 no-answer rate",
        "nonoanswerthreshold": "does not state the D008 no-answer threshold",
        "nonoanswerblock": "does not carry the D008 no-answer sensitivity",
        "nonoanswersens": "no D008 no-answer sensitivity analysis",
        "noanswersensdiffers": "its no-answer sensitivity analysis says not_observed",
        "pairsemptied": "its pair rows give 0",
        "pairsnone": "its pair rows give 0",
        "countinflated": "states n_supported = 2",
        "countbool": "states n_supported = True",
        "verdictrewritten": "states n_supported = 1; its pair rows give 0",
        "pairdoubled": "D005 has exactly one",
        "otherpair": "D005 has exactly one",
    }
    for name, mutate in mutations.items():
        violations = broken(name, mutate)
        assert violations, f"gate did not catch: {name}"
        if name in expected:
            assert any(expected[name] in v for v in violations), (name, violations)

    (good / COMPLETIONS_FILE).unlink()
    assert any(COMPLETIONS_FILE in v for v in protocol_violations(good, list(ARMS)))
