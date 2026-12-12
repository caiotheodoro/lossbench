"""The committed local-model smoke is what its completions say, and no more."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # scripts/ is not installed

from lossbench.eval.h1_protocol import (  # noqa: E402
    declared_models,
    declared_models_at_revision,
    protocol_violations,
)
from scripts import check_artifact  # noqa: E402

SMOKE = REPO / "experiments/local_llm/results/smoke-seed101-2026-12-02"
ARMS = ["qwen2.5-1.5b-instruct-q4_k_m", "qwen2.5-3b-instruct-q4_k_m"]


def _runconfig() -> dict:
    return json.loads((SMOKE / "runconfig.json").read_text())


def test_the_smoke_ran_the_declared_arms_from_the_declaring_commit():
    config = _runconfig()
    assert config["model_ids"] == ARMS
    # The arms the smoke ran are the ones declared at the commit it ran from
    # (D009). D011 later replaced one of them, so the working tree's last
    # declaration is no longer this pair.
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:  # the commit is unreadable in a shallow or exported tree
        assert declared == ARMS
    assert config.get("prompt_version", 1) == 1  # recorded before D011
    assert config["git_dirty"] is False
    assert config["seed"] == 101 and config["n_tasks"] == 120 and config["trials"] == 1
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 240
    assert endpoint["spend_usd"] == 0.0


def test_the_stored_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(SMOKE, _runconfig(), tmp_path)


def test_the_first_smoke_is_train_seed_evidence_and_the_gate_outcome_is_as_recorded():
    config = _runconfig()
    assert config["seed"] == config["floor_train_seed"]  # the train seed
    assert json.loads((SMOKE / "contamination_certificate.json").read_text())["valid"] is False
    board = json.loads((SMOKE / "leaderboard.json").read_text())
    rows = {row["model_id"]: row for row in board["models"]}
    floor = {row["model_id"]: row for row in board["floors"]}["modal_constant"]["pass_at_1"]
    small, large = (rows[arm] for arm in ARMS)
    assert small["parse_rate"] >= 0.95 and small["pass_at_1"] > floor
    assert large["parse_rate"] < 0.95  # fails the D005 gate
    claims = (REPO / "docs/CLAIMS.md").read_text()
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "smoke-seed101-2026-12-02" not in h1


# --- the D011 smoke under prompt version 2 (outcome: D012) -------------------

SMOKE_V2 = REPO / "experiments/local_llm/results/smoke-seed101-v2-2026-12-02"
ARMS_V2 = ["qwen2.5-1.5b-instruct-q4_k_m", "llama-3.2-3b-instruct-q4_k_m"]


def _runconfig_v2() -> dict:
    return json.loads((SMOKE_V2 / "runconfig.json").read_text())


def test_the_v2_smoke_ran_the_d011_arms_from_a_clean_declaring_commit():
    config = _runconfig_v2()
    assert config["model_ids"] == ARMS_V2
    # D014 later declared the second attempt's arms, so the working tree's
    # last declaration is no longer this pair; the revision check below holds.
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:
        assert declared == ARMS_V2
    assert config["prompt_version"] == 2 and config["git_dirty"] is False
    assert config["seed"] == 101 and config["n_tasks"] == 120 and config["trials"] == 1
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 240
    assert endpoint["completions"]["n_provider_errors"] == 0
    assert endpoint["spend_usd"] == 0.0


def test_the_v2_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(SMOKE_V2, _runconfig_v2(), tmp_path)


def test_both_v2_arms_fail_the_gate_on_train_seed_evidence():
    config = _runconfig_v2()
    assert config["seed"] == config["floor_train_seed"]
    certificate = json.loads((SMOKE_V2 / "contamination_certificate.json").read_text())
    assert certificate["valid"] is False
    board = json.loads((SMOKE_V2 / "leaderboard.json").read_text())
    rows = {row["model_id"]: row for row in board["models"]}
    floor = {row["model_id"]: row for row in board["floors"]}["modal_constant"]["pass_at_1"]
    small, replacement = (rows[arm] for arm in ARMS_V2)
    assert small["parse_rate"] == 1.0 and small["pass_at_1"] < floor  # 19/120 < 25/120
    assert round(small["pass_at_1"] * 120) == 19
    assert replacement["parse_rate"] < 0.95 and round(replacement["parse_rate"] * 120) == 109
    assert round(replacement["pass_at_1"] * 120) == 38
    claims = (REPO / "docs/CLAIMS.md").read_text()
    c16 = next(line for line in claims.splitlines() if line.startswith("| C16 |"))
    assert "0.158" in c16 and "0.908" in c16 and "0.317" in c16 and "0.625" in c16


def test_the_v2_annex_matches_the_run_and_shows_no_format_confound():
    annex = json.loads((SMOKE_V2 / "h1_validity.json").read_text())
    assert annex["prompt_version"] == 2
    assert annex["format_only_rescued"] == dict.fromkeys(ARMS_V2, 0)
    board = json.loads((SMOKE_V2 / "leaderboard.json").read_text())
    for row in board["models"]:
        strict = annex["strict"]["arms"][row["model_id"]]
        assert abs(strict["pass_rate"] - row["pass_at_1"]) < 1e-12
    assert annex["comparator"]["cheap_lookup"]["pass_rate"] == 75 / 120
    assert annex["strict"]["h1"]["verdict"] == "ineligible"


def test_no_seed_7_call_is_in_the_server_log():
    """Every generated call in the log answers a seed-101 smoke prompt."""
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.serve import cache_key

    digests = {
        ARMS_V2[0]: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        ARMS_V2[1]: "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
    }
    smoke_keys = {
        cache_key(digests[arm], request_body(arm, prompt, 96))
        for arm in ARMS_V2
        for _, prompt in suite_prompts(101, 120, version=2)
    }
    calls = [
        json.loads(line)
        for line in (SMOKE_V2 / "server_calls.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {call["key"] for call in calls} == smoke_keys
    generated = [call for call in calls if call["cache"] == "miss"]
    assert len(generated) == 248  # 8 generated twice across a server restart
    assert sum(call["cache"] == "hit" for call in calls) >= 240


# --- the repeat check against the version 2 smoke (D013, post hoc) ----------

REPEAT_V2 = REPO / "experiments/local_llm/results/repeat-check-smoke-v2-2026-12-03"


def test_the_repeat_check_summary_is_what_the_committed_texts_give():
    from experiments.local_llm.repeat_compare import summarise

    summary = json.loads((REPEAT_V2 / "summary.json").read_text())
    assert summarise(SMOKE_V2, REPEAT_V2) == summary
    assert (summary["compared"], summary["differ"]) == (60, 5)
    assert summary["differ"] > 3  # D011 part 5: past the line it fixed
    assert summary["pass_changed"] == 0 and summary["no_answer_changed"] == 0
    assert [summary["arms"][arm]["differ"] for arm in ARMS_V2] == [2, 3]
    printed = json.loads((REPEAT_V2 / "repeat_check_stdout.json").read_text())
    for row in printed:
        arm = summary["arms"][row["model"]]
        assert row["compared"] == 30 and row["not_in_cache"] == []
        assert row["differ"] == [r["task_id"] for r in arm["rows"] if not r["identical"]]


def test_every_repeat_call_is_a_generated_seed_101_smoke_request():
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.repeat_check import sample_positions
    from experiments.local_llm.serve import cache_key

    prompts = suite_prompts(101, 120, version=2)
    regenerated = [
        json.loads(line) for line in (REPEAT_V2 / "regenerated.jsonl").read_text().splitlines()
    ]
    digests = {row["model"]: row["weights_sha256"] for row in regenerated}
    assert sorted(digests) == sorted(ARMS_V2)
    wanted = {
        cache_key(digests[arm], request_body(arm, prompts[position][1], 96))
        for arm in ARMS_V2
        for position in sample_positions(120)
    }
    calls = [
        json.loads(line) for line in (REPEAT_V2 / "server_calls.jsonl").read_text().splitlines()
    ]
    assert len(calls) == 60 and {call["key"] for call in calls} == wanted
    assert all(call["cache"] == "miss" and call["temperature"] == 0.0 for call in calls)
    assert {row["key"] for row in regenerated} == wanted
    # The weights are the ones the smoke's own log was checked against.
    smoke_calls = (SMOKE_V2 / "server_calls.jsonl").read_text()
    assert all(f'"{call["key"]}"' in smoke_calls for call in calls)


def test_claims_say_the_smoke_figures_are_single_draws():
    claims = (REPO / "docs/CLAIMS.md").read_text()
    for row_id in ("| C15 |", "| C16 |"):
        row = next(line for line in claims.splitlines() if line.startswith(row_id))
        assert "not repeatable from the weights" in row and "D013" in row
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "repeat-check-smoke-v2" not in h1
    decisions = (REPO / "docs/DECISIONS.md").read_text()
    d013 = decisions.split("\n## D013 ")[1].split("\n## D014 ")[0]
    assert "H1-RUN-MODELS" not in d013  # a correction declares no arm


# --- the second attempt (D014) ------------------------------------------------

ARMS_ATTEMPT_2 = ["qwen2.5-7b-instruct-q4_k_m", "phi-4-mini-instruct-q4_k_m"]
DIGESTS_ATTEMPT_2 = {
    "qwen2.5-7b-instruct-q4_k_m": (
        "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"
    ),
    "phi-4-mini-instruct-q4_k_m": (
        "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2"
    ),
}
ALTERNATE_ATTEMPT_2 = (
    "qwen2.5-3b-instruct-q4_k_m",
    "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
)


def _entry(number: str) -> str:
    text = (REPO / "docs/DECISIONS.md").read_text()
    start = text.index(f"\n## {number} ")
    end = text.find("\n## D", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_d014_declares_two_arms_and_one_alternate_with_file_hashes():
    entry = _entry("D014")
    assert declared_models(entry) == ARMS_ATTEMPT_2
    digests = {**DIGESTS_ATTEMPT_2, ALTERNATE_ATTEMPT_2[0]: ALTERNATE_ATTEMPT_2[1]}
    for arm, digest in digests.items():
        row = next(line for line in entry.splitlines() if f"`{arm}`" in line and "|" in line)
        assert f"`{digest}`" in row
    assert "| alternate | `qwen2.5-3b-instruct-q4_k_m`" in entry


# --- the second attempt's smoke (outcome: D015) -------------------------------

SMOKE_ATTEMPT_2 = REPO / "experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03"


def _runconfig_attempt_2() -> dict:
    return json.loads((SMOKE_ATTEMPT_2 / "runconfig.json").read_text())


def test_the_attempt_2_smoke_ran_the_d014_arms_from_a_clean_declaring_commit():
    config = _runconfig_attempt_2()
    assert config["model_ids"] == ARMS_ATTEMPT_2
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:
        assert declared == ARMS_ATTEMPT_2
    assert config["prompt_version"] == 2 and config["git_dirty"] is False
    assert config["seed"] == 101 and config["n_tasks"] == 120 and config["trials"] == 1
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 240
    assert endpoint["completions"]["n_provider_errors"] == 0
    assert endpoint["spend_usd"] == 0.0


def test_the_attempt_2_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(SMOKE_ATTEMPT_2, _runconfig_attempt_2(), tmp_path)


def test_both_attempt_2_arms_pass_the_gate_on_train_seed_evidence():
    config = _runconfig_attempt_2()
    assert config["seed"] == config["floor_train_seed"]  # the train seed: not H1 evidence
    certificate = json.loads((SMOKE_ATTEMPT_2 / "contamination_certificate.json").read_text())
    assert certificate["valid"] is False
    board = json.loads((SMOKE_ATTEMPT_2 / "leaderboard.json").read_text())
    rows = {row["model_id"]: row for row in board["models"]}
    floor = {row["model_id"]: row for row in board["floors"]}["modal_constant"]["pass_at_1"]
    large, small = (rows[arm] for arm in ARMS_ATTEMPT_2)
    assert round(floor * 120) == 25
    for row, passes in ((large, 74), (small, 82)):
        assert row["parse_rate"] == 1.0 and row["error_rate"] == 0.0
        assert round(row["pass_at_1"] * 120) == passes
        # D014: an outcome within 3 tasks of a threshold would have to say so.
        assert passes - 25 > 3
    claims = (REPO / "docs/CLAIMS.md").read_text()
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "smoke-seed101-attempt2" not in h1
    c17 = next(line for line in claims.splitlines() if line.startswith("| C17 |"))
    assert "0.617" in c17 and "0.683" in c17 and "0.625" in c17
    assert "not H1 evidence" in c17 and "single draw" in c17
    d015 = _entry("D015")
    assert "74/120" in d015 and "82/120" in d015 and "75/120" in d015
    assert "H1-RUN-MODELS" not in d015  # the outcome entry replaces no arm


def test_the_attempt_2_annex_matches_the_run_and_the_lookup_sits_between_the_arms():
    annex = json.loads((SMOKE_ATTEMPT_2 / "h1_validity.json").read_text())
    assert annex["prompt_version"] == 2 and annex["seed"] == 101
    assert annex["format_only_rescued"] == dict.fromkeys(ARMS_ATTEMPT_2, 0)
    board = json.loads((SMOKE_ATTEMPT_2 / "leaderboard.json").read_text())
    for row in board["models"]:
        strict = annex["strict"]["arms"][row["model_id"]]
        assert abs(strict["pass_rate"] - row["pass_at_1"]) < 1e-12
        assert strict["no_answer"] == 0 and strict["critical_errors"] == 0
    lookup = annex["comparator"]["cheap_lookup"]["pass_rate"]
    large, small = (annex["strict"]["arms"][arm]["pass_rate"] for arm in ARMS_ATTEMPT_2)
    assert lookup == 75 / 120 and large < lookup < small


def test_every_attempt_2_generated_call_answers_a_seed_101_smoke_prompt():
    """No seed-7 request is in the log, and nothing was generated twice."""
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.serve import cache_key

    smoke_keys = {
        arm: {
            cache_key(DIGESTS_ATTEMPT_2[arm], request_body(arm, prompt, 96))
            for _, prompt in suite_prompts(101, 120, version=2)
        }
        for arm in ARMS_ATTEMPT_2
    }
    calls = [
        json.loads(line)
        for line in (SMOKE_ATTEMPT_2 / "server_calls.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for arm in ARMS_ATTEMPT_2:
        generated = [c for c in calls if c["model"] == arm and c["cache"] == "miss"]
        hits = [c for c in calls if c["model"] == arm and c["cache"] == "hit"]
        assert len(generated) == 120 and {c["key"] for c in generated} == smoke_keys[arm]
        assert len(hits) == 120 and {c["key"] for c in hits} == smoke_keys[arm]
        assert all(c["threads"] == 4 and c["temperature"] == 0.0 for c in generated)
    assert len(calls) == 480
    # The scoring server generated nothing: its session is the last one.
    assert len({c["session"] for c in calls if c["cache"] == "hit"}) == 1


# --- the second attempt's pre-registered seed-7 run (outcome: D016) ----------

H1_RUN = REPO / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
H1_LOCAL = REPO / "experiments/local_llm/results/h1-seed7-attempt2-2026-12-05"
H1_REPEAT = REPO / "experiments/local_llm/results/repeat-check-h1-seed7-2026-12-05"


def _runconfig_h1() -> dict:
    return json.loads((H1_RUN / "runconfig.json").read_text())


def test_the_seed_7_artifact_is_the_preregistered_run_and_reaches_a_verdict():
    config = _runconfig_h1()
    assert config["model_ids"] == ARMS_ATTEMPT_2
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:
        assert declared == ARMS_ATTEMPT_2
    assert config["prompt_version"] == 2 and config["git_dirty"] is False
    assert (config["seed"], config["n_tasks"], config["trials"], config["max_steps"]) == (
        7, 3000, 1, 1,
    )
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 6000
    assert endpoint["completions"]["n_provider_errors"] == 0
    assert endpoint["spend_usd"] == 0.0
    assert json.loads((H1_RUN / "contamination_certificate.json").read_text())["valid"] is True
    assert protocol_violations(H1_RUN, ARMS_ATTEMPT_2, repo=REPO) == []
    h1 = json.loads((H1_RUN / "intervals.json").read_text())["h1"]
    assert h1["evidence"] == "model" and h1["status"] == "tested"
    counts = (
        h1["n_supported"], h1["n_not_observed"], h1["n_no_verdict"], h1["n_ineligible"],
    )
    assert counts == (0, 1, 0, 0)
    assert [pair["verdict"] for pair in h1["pairs"]] == ["not_observed"]


def test_the_seed_7_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(H1_RUN, _runconfig_h1(), tmp_path)


def test_the_local_mirror_and_canonical_artifact_carry_identical_standard_files():
    names = [
        "completions.jsonl", "contamination_certificate.json", "format_audit.json",
        "full_run.log", "h1_validity.json", "intervals.json", "leaderboard.json",
        "report.md", "runconfig.json", "server_calls.jsonl",
    ]
    for name in names:
        assert (H1_RUN / name).read_bytes() == (H1_LOCAL / name).read_bytes(), name
    assert sorted(p.name for p in (H1_RUN / "model_cards").iterdir()) == sorted(
        p.name for p in (H1_LOCAL / "model_cards").iterdir()
    )
    for card in (H1_RUN / "model_cards").iterdir():
        assert card.read_bytes() == (H1_LOCAL / "model_cards" / card.name).read_bytes()


def test_every_seed_7_generated_call_and_scoring_hit_is_the_fixed_request_set():
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.serve import cache_key

    prompts = suite_prompts(7, 3000, version=2)
    expected = {
        arm: {
            cache_key(DIGESTS_ATTEMPT_2[arm], request_body(arm, prompt, 96))
            for _, prompt in prompts
        }
        for arm in ARMS_ATTEMPT_2
    }
    calls = [json.loads(line) for line in (H1_RUN / "server_calls.jsonl").read_text().splitlines()]
    assert len(calls) == 12000
    for arm in ARMS_ATTEMPT_2:
        generated = [c for c in calls if c["model"] == arm and c["cache"] == "miss"]
        hits = [c for c in calls if c["model"] == arm and c["cache"] == "hit"]
        assert len(generated) == 3000 and len({c["key"] for c in generated}) == 3000
        assert len(hits) == 3000
        assert {c["key"] for c in generated} == expected[arm]
        assert {c["key"] for c in hits} == expected[arm]
        assert all(c["threads"] == 4 and c["temperature"] == 0.0 for c in generated + hits)
    assert len({c["session"] for c in calls if c["cache"] == "hit"}) == 1


def test_the_committed_generation_caches_are_the_scored_completion_provenance():
    """Every scored text is the response in the committed generation cache."""
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.serve import cache_key, load_cache

    cache_files = {
        "qwen2.5-7b-instruct-q4_k_m": H1_LOCAL / "q7.cache.jsonl",
        "phi-4-mini-instruct-q4_k_m": H1_LOCAL / "phi.cache.jsonl",
    }
    prompts = suite_prompts(7, 3000, version=2)
    key_for = {}
    caches = {}
    for arm, path in cache_files.items():
        caches[arm] = load_cache(path)
        assert len(caches[arm]) == 3000
        expected = {
            cache_key(DIGESTS_ATTEMPT_2[arm], request_body(arm, prompt, 96)): task_id
            for task_id, prompt in prompts
        }
        assert set(caches[arm]) == set(expected)
        key_for[arm] = {task_id: key for key, task_id in expected.items()}

    rows = [json.loads(line) for line in (H1_RUN / "completions.jsonl").read_text().splitlines()]
    assert len(rows) == 6000
    mismatches = []
    for row in rows:
        arm = row["arm"]
        response = caches[arm][key_for[arm][row["task_id"]]]
        if response["choices"][0]["message"]["content"] != row["text"]:
            mismatches.append((arm, row["task_id"]))
    assert mismatches == []


def test_the_h1_annex_format_audit_and_unflattering_comparator_are_committed():
    annex = json.loads((H1_RUN / "h1_validity.json").read_text())
    assert annex["prompt_version"] == 2 and annex["seed"] == 7
    assert annex["format_only_rescued"] == dict.fromkeys(ARMS_ATTEMPT_2, 0)
    assert annex["strict"]["h1"]["verdict"] == "not_observed"
    assert annex["comparator"]["cheap_lookup"]["pass_rate"] == 0.735
    assert all(
        annex["strict"]["arms"][arm]["critical_errors"] == 0 for arm in ARMS_ATTEMPT_2
    )
    audit = json.loads((H1_RUN / "format_audit.json").read_text())
    assert {arm: row["format_only"] for arm, row in audit["arms"].items()} == dict.fromkeys(
        ARMS_ATTEMPT_2, 0
    )


def test_phi_parse_rate_is_disclosed_as_fenced_json_not_bare_json():
    rows = [json.loads(line) for line in (H1_RUN / "completions.jsonl").read_text().splitlines()]
    phi = [r for r in rows if r["arm"] == "phi-4-mini-instruct-q4_k_m"]
    qwen = [r for r in rows if r["arm"] == "qwen2.5-7b-instruct-q4_k_m"]
    assert len(phi) == len(qwen) == 3000
    assert all((r.get("text") or "").lstrip().startswith("```") for r in phi)
    assert sum(_bare_json(r.get("text")) for r in phi) == 0
    assert sum(_bare_json(r.get("text")) for r in qwen) == 3000
    d016 = _entry("D016")
    assert "Markdown-fenced JSON" in d016 and "bare `json.loads` accepts 0" in d016


def _bare_json(text: str | None) -> bool:
    try:
        json.loads(text or "")
    except ValueError:
        return False
    return True


def test_the_seed_7_repeat_check_is_committed_and_reproduces_from_texts():
    from experiments.local_llm.repeat_compare import summarise

    summary = json.loads((H1_REPEAT / "summary.json").read_text())
    assert summarise(H1_LOCAL, H1_REPEAT) == summary
    assert (summary["compared"], summary["differ"]) == (60, 0)
    assert summary["pass_changed"] == 0 and summary["no_answer_changed"] == 0
    for arm in ARMS_ATTEMPT_2:
        row = summary["arms"][arm]
        assert row["generated_calls"] == 30 and row["cache_hits"] == 0
    printed = json.loads((H1_REPEAT / "repeat_check_stdout.json").read_text())
    assert all(row["compared"] == 30 and row["differ"] == [] for row in printed)


def test_every_seed_7_repeat_call_is_a_fixed_sample_request_and_a_miss():
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.repeat_check import sample_positions
    from experiments.local_llm.serve import cache_key

    prompts = suite_prompts(7, 3000, version=2)
    wanted = {
        cache_key(DIGESTS_ATTEMPT_2[arm], request_body(arm, prompts[position][1], 96))
        for arm in ARMS_ATTEMPT_2
        for position in sample_positions(3000)
    }
    calls = [
        json.loads(line) for line in (H1_REPEAT / "server_calls.jsonl").read_text().splitlines()
    ]
    regenerated = [
        json.loads(line) for line in (H1_REPEAT / "regenerated.jsonl").read_text().splitlines()
    ]
    assert len(calls) == 60 and {c["key"] for c in calls} == wanted
    assert all(c["cache"] == "miss" and c["temperature"] == 0.0 for c in calls)
    assert {row["key"] for row in regenerated} == wanted
    run_calls = (H1_RUN / "server_calls.jsonl").read_text()
    assert all(f'"{key}"' in run_calls for key in wanted)


def test_d016_records_the_outcome_corrections_and_cache_disclosure():
    entry = _entry("D016")
    assert "supported 0, not observed 1, no verdict 0, ineligible 0" in entry
    assert "146.4731" in entry and "256.17" in entry
    assert "134.21525" in entry and "213.275" in entry
    assert "new empty cache file" in entry and "functionally equivalent to no cache" in entry
    assert "`/tmp/lb-r6/seed7/` checkpoint is no longer the evidence reference" in entry
    assert "H1-RUN-MODELS" not in entry  # the outcome entry declares no arm
    claims = (REPO / "docs/CLAIMS.md").read_text()
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "| measured |" in h1 and "not_observed" in h1 and "not mean supported" in h1
