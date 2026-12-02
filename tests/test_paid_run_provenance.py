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
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.eval.h1_protocol import (  # noqa: E402
    D005_N_TASKS,
    declared_models,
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
        if model == "probe-a" and bucket == 0:
            raise RuntimeError("503 upstream unavailable")
        content: str | None = json.dumps(task.gold, sort_keys=True)
        if model == "probe-a" and bucket == 1:
            content = None  # the provider returned no content
        elif model == "probe-a" and severity == "HIGH" and bucket < 10:
            content = json.dumps({"answer": "wrong"})
        elif model == "probe-b" and severity in ("LOW", "MEDIUM") and bucket < 12:
            content = "I am not sure. " + json.dumps({"answer": "wrong"})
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
            "--temperature", "0", "--max-tokens", "64",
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


def test_a_real_run_with_a_ceiling_refuses_an_unpriced_model():
    refusals = real_run_refusals(
        ["a", "b"], True, {"a": (1.0, 4.0)}, max_cost=10.0, unmetered=False, base_url="http://x/v1"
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
    }
    refusals = real_run_refusals(**{**base, **kwargs})
    assert any(needle in r for r in refusals), refusals


def test_safe_real_run_configurations_are_not_refused():
    priced = {"a": (1.0, 4.0), "b": (1.0, 4.0)}
    assert real_run_refusals(["a", "b"], True, priced, 5.0, False, "http://x/v1") == []
    assert real_run_refusals(["a", "b"], True, {}, 0.0, True, "http://x/v1") == []


def test_the_cli_refuses_before_any_call(patched, tmp_path, capsys):
    _ScriptedClient.calls.clear()
    with pytest.raises(SystemExit) as exc:
        full_run.main(
            [
                "--out", str(tmp_path), "--n-tasks", "30", "--trials", "1",
                "--models", "probe-a,probe-b", "--base-url", "http://127.0.0.1:9/v1",
                "--max-cost", "0.01", "--price", "probe-a=1,4",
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
    expected = sum(per_call[r["arm"]] for r in records if r["error"] is None)
    assert endpoint["spend_usd"] == pytest.approx(expected)
    assert 0.0 < endpoint["spend_usd"] < 1.0  # 600 calls of ~540 tokens are cents, not dollars


def test_the_ceiling_stops_the_run_at_the_priced_spend(patched, tmp_path):
    _index_suite(101, 60)
    _ScriptedClient.calls.clear()
    full_run.main(
        [
            "--out", str(tmp_path), "--seed", "101", "--n-tasks", "60", "--trials", "1",
            "--models", "probe-b", "--base-url", "http://127.0.0.1:9/v1",
            "--max-cost", "0.01", "--price", "probe-b=2,8",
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
    assert {c["params"]["temperature"] for c in calls} == {0.0}
    assert {c["params"]["max_tokens"] for c in calls} == {64}
    assert {c["model"] for c in calls} == set(ARMS)  # the id is sent verbatim


def test_no_credential_is_written_to_the_run_directory(real_run):
    run_dir, _calls = real_run
    for path in run_dir.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".md"):
            assert SECRET not in path.read_text(), path.name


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


# 5. runner errors in the H1 block ------------------------------------------------


def test_h1_block_reports_runner_error_rate_and_parse_rate_per_arm(real_run):
    run_dir, _calls = real_run
    docs = _docs(run_dir)
    h1 = docs["intervals"]["h1"]
    records = [json.loads(x) for x in (run_dir / COMPLETIONS_FILE).read_text().splitlines()]
    n_err = sum(r["error"] is not None for r in records)
    a, b = h1["arms"]["probe-a"], h1["arms"]["probe-b"]
    assert a["runner_errored_trials"] == n_err > 0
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
    assert h1["evidence"] == "model" and h1["n_supported"] + h1["n_not_observed"] > 0
    undeclared = protocol_violations(run_dir, None)
    assert any("n_tasks" in v for v in undeclared)
    assert any("H1-RUN-MODELS" in v for v in undeclared)
    assert any("n_tasks" in v for v in protocol_violations(run_dir, list(ARMS)))


def _conforming_copy(run_dir: Path, dest: Path) -> Path:
    """The scripted run with its recorded size and git state EDITED to D005's.

    Used only to show which single departures the gate catches. The edit is
    what a forged artifact would look like; it is not a run.
    """
    dest.mkdir()
    docs = _docs(run_dir)
    for name in ("leaderboard", "runconfig"):
        docs[name]["n_tasks"] = D005_N_TASKS
    docs["runconfig"]["git_dirty"] = False
    docs["intervals"]["h1"]["n_tasks"] = D005_N_TASKS
    for name, doc in docs.items():
        (dest / f"{name}.json").write_text(json.dumps(doc))
    (dest / COMPLETIONS_FILE).write_bytes((run_dir / COMPLETIONS_FILE).read_bytes())
    return dest


def test_the_gate_passes_only_the_declared_d005_configuration(real_run, tmp_path):
    run_dir, _calls = real_run
    good = _conforming_copy(run_dir, tmp_path / "good")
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
    }
    for name, mutate in mutations.items():
        assert broken(name, mutate), f"gate did not catch: {name}"

    (good / COMPLETIONS_FILE).unlink()
    assert any(COMPLETIONS_FILE in v for v in protocol_violations(good, list(ARMS)))
