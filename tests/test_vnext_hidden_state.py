"""Hidden-state vNext v0: generation, controls, leakage shape and power.

These tests pin the executable construct-validity extension registered in
D017. They deliberately do not pin wall time, CPU time, git revision or any
model result: no model inference exists for this suite yet.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
from scipy.stats import binomtest

from lossbench.eval import EvalHarness
from lossbench.runners.base import RunnerResult
from lossbench.vnext.controls import (
    CONTROL_NAMES,
    control_by_name,
    input_has_explicit_answer_key,
)
from lossbench.vnext.hidden_state import (
    DOMAIN,
    SCENARIOS,
    answer_from_evidence,
    generate_hidden_suite,
    state_signature,
    verifier_hidden_reconciliation_v0,
)
from lossbench.vnext.power import (
    _mcnemar_rejection_table,
    exact_mcnemar_power_independent,
    upper_binomial_bound,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "experiments" / "vnext_hidden" / "results" / "floor_measurement_v0.json"


class _OracleTextRunner:
    name = "oracle-text"

    def __init__(self, task):
        self.task = task

    def decide(self, prompt: str, **params) -> RunnerResult:
        return RunnerResult(
            text=json.dumps(answer_from_evidence(self.task.initial_state)),
            model_id=self.name,
            latency_ms=0.0,
            token_usage={"prompt_tokens": 0, "completion_tokens": 0},
            cost=0.0,
            raw={},
        )


def test_generation_is_deterministic_and_verifier_validated():
    first = generate_hidden_suite(7001, 30)
    second = generate_hidden_suite(7001, 30)
    assert [task.model_dump_json() for task in first] == [
        task.model_dump_json() for task in second
    ]
    assert all(task.domain == DOMAIN for task in first)
    assert all(verifier_hidden_reconciliation_v0(task, task.gold) for task in first)
    assert len({state_signature(task.initial_state) for task in first}) == len(first)


def test_fixed_scenario_mix_and_noisy_multi_step_evidence():
    tasks = generate_hidden_suite(7001, 200)
    assert len(tasks) == 200
    # Accepted tasks are assigned cyclically, so every v0 scenario is exactly
    # represented before noise is applied. The scenario itself is metadata of
    # the generator, not a field in the visible evidence.
    assert len(SCENARIOS) == 10
    multi_step = [
        task
        for task in tasks
        if any(e["kind"] == "amendment" for e in task.initial_state["evidence"])
    ]
    assert len(multi_step) >= 100
    for task in tasks[:40]:
        sequences = [entry["sequence"] for entry in task.initial_state["evidence"]]
        assert sequences != sorted(sequences) or len(set(sequences)) < len(sequences)
        assert len({entry["source"] for entry in task.initial_state["evidence"]}) >= 2
    corruption_or_dropout = 0
    for task in tasks:
        for kind, sequence in (("initiation", 1), ("settlement", 3)):
            entries = [
                entry
                for entry in task.initial_state["evidence"]
                if entry["kind"] == kind and entry["sequence"] == sequence
            ]
            payloads = {
                json.dumps(entry["payload"], sort_keys=True, separators=(",", ":"))
                for entry in entries
            }
            if len(entries) < 3 or len(payloads) > 1:
                corruption_or_dropout += 1
                break
    assert corruption_or_dropout >= 100


def test_input_states_have_no_explicit_answer_key_and_eval_train_states_do_not_overlap():
    train = generate_hidden_suite(7101, 100)
    eval_tasks = generate_hidden_suite(7001, 100)
    assert not any(input_has_explicit_answer_key(task.initial_state) for task in eval_tasks)
    train_signatures = {state_signature(task.initial_state) for task in train}
    eval_signatures = {state_signature(task.initial_state) for task in eval_tasks}
    assert not train_signatures & eval_signatures


def test_single_source_decoy_is_not_consensus_but_moves_naive_latest():
    tasks = [
        task
        for task in generate_hidden_suite(7001, 200)
        if any(
            entry["kind"] == "amendment"
            and len(
                {
                    e["source"]
                    for e in task.initial_state["evidence"]
                    if e["kind"] == "amendment" and e["sequence"] == entry["sequence"]
                }
            )
            == 1
            for entry in task.initial_state["evidence"]
        )
    ]
    assert tasks, "fixed suite should contain single-source amendment decoys"
    task = tasks[0]
    assert answer_from_evidence(task.initial_state)["applied_amendment"] is False
    oracle = control_by_name("evidence_oracle")
    naive = control_by_name("naive_latest")
    assert verifier_hidden_reconciliation_v0(task, oracle(task.initial_state))
    assert not verifier_hidden_reconciliation_v0(task, naive(task.initial_state))


def test_all_fixed_controls_execute_and_oracle_is_ceiling_on_small_suite():
    train = generate_hidden_suite(7101, 100)
    tasks = generate_hidden_suite(7002, 100)
    rates = {}
    for name in CONTROL_NAMES:
        control = control_by_name(name, train if name == "modal_constant" else None)
        rates[name] = sum(
            verifier_hidden_reconciliation_v0(task, control(task.initial_state)) for task in tasks
        ) / len(tasks)
    assert rates["evidence_oracle"] == 1.0
    assert rates["schema_only"] == 0.0
    assert rates["modal_constant"] < 0.2
    assert rates["explicit_lookup"] < 0.45
    assert rates["naive_latest"] < 0.8
    assert rates["evidence_oracle"] - rates["naive_latest"] >= 0.2


def test_hidden_tasks_run_through_the_standard_harness_verifier():
    task = generate_hidden_suite(7003, 3)[0]
    result = EvalHarness(_OracleTextRunner(task), max_steps=1).run_task(task, seed=0)
    assert result.success
    assert result.parse_ok
    assert result.events[-1].observed_outcome["verdict"] == task.gold["verdict"]


def test_exact_binomial_critical_region_matches_scipy_at_p_half():
    table = _mcnemar_rejection_table(40, 0.05)
    for discordant in (1, 2, 5, 10, 17, 40):
        for k in range(discordant + 1):
            expected = binomtest(k, discordant, 0.5).pvalue <= 0.05
            assert table[discordant][k] == expected


def test_exact_power_properties_and_binomial_upper_bound():
    # Exact discrete size is below nominal alpha because the conditional
    # binomial critical region is discrete; it is not a normal approximation.
    null_power = exact_mcnemar_power_independent(
        600, 0.2866666666666667, 0.2866666666666667
    )
    lifted_power = exact_mcnemar_power_independent(600, 0.4, 0.2866666666666667)
    assert null_power == pytest.approx(0.04308814709715299)
    assert lifted_power == pytest.approx(0.9832739850207207)
    assert upper_binomial_bound(0, 600) == pytest.approx(0.004980443380361347)
    assert upper_binomial_bound(172, 600) == pytest.approx(0.3186065030355659)
    with pytest.raises(ValueError):
        exact_mcnemar_power_independent(0, 0.5, 0.4)


def test_committed_floor_measurement_is_registered_control_evidence_only():
    artifact = json.loads(ARTIFACT.read_text())
    assert "NO MODEL EVIDENCE" in artifact["banner"]
    assert artifact["protocol"]["decision"] == "D017"
    assert artifact["protocol"]["registered_before_model_inference"] is True
    assert artifact["overall_gates_pass"] is True
    assert artifact["cost"]["observed"]["model_inference_calls"] == 0
    assert artifact["cost"]["observed"]["model_prompt_tokens"] == 0
    assert artifact["cost"]["observed"]["model_completion_tokens"] == 0
    assert artifact["cost"]["observed"]["gpu_seconds"] == 0.0
    assert artifact["cost"]["observed"]["paid_api_usd"] == 0.0
    assert artifact["cost"]["observed"]["human_labels"] == 0


def test_committed_floor_measurement_scientific_results_are_pinned():
    artifact = json.loads(ARTIFACT.read_text())
    assert artifact["generator"]["train_seed"] == 7101
    assert artifact["generator"]["eval_seeds"] == [7001, 7002, 7003]
    assert artifact["generator"]["eval_tasks"] == 600
    assert artifact["integrity"]["explicit_answer_key_tasks"] == 0
    assert artifact["integrity"]["train_eval_state_signature_overlap"] == 0
    assert artifact["integrity"]["train_eval_prompt_hash_overlap"] == 0
    assert artifact["integrity"]["unique_eval_state_signatures"] == 600

    expected = {
        "schema_only": (0, 0.0),
        "modal_constant": (60, 0.1),
        "explicit_lookup": (172, 0.2866666666666667),
        "naive_latest": (318, 0.53),
        "evidence_oracle": (600, 1.0),
    }
    for name, (passes, rate) in expected.items():
        assert artifact["controls"][name]["passes"] == passes
        assert artifact["controls"][name]["tasks"] == 600
        assert artifact["controls"][name]["pass_rate"] == pytest.approx(rate)
    assert artifact["strongest_trivial_control"] == "explicit_lookup"
    assert artifact["power"]["control_pass_rate"] == pytest.approx(0.2866666666666667)
    minimum_power = artifact["power"]["minimum_model_pass_for_power"]
    assert minimum_power["0.80"]["model_pass"] == pytest.approx(0.364)
    assert minimum_power["0.90"]["model_pass"] == pytest.approx(0.377)
    example_power = artifact["power"]["examples"]["floor_plus_0.05"]["power"]
    assert example_power == pytest.approx(0.4401670368542058)
    secondary = artifact["power"]["secondary_noise_comparator"]
    assert secondary["control"] == "naive_latest"
    assert "post hoc" in secondary["status"]
    assert secondary["control_pass_rate"] == pytest.approx(0.53)
    assert secondary["minimum_model_pass_for_power"]["0.80"]["model_pass"] == pytest.approx(0.612)
    assert secondary["minimum_model_pass_for_power"]["0.90"]["model_pass"] == pytest.approx(0.625)
    assert secondary["examples"]["comparator_plus_0.10"]["power"] == pytest.approx(
        0.9326366652004708
    )
    assert artifact["gold_distribution"]["aggregate"] == {
        "BOOK_AS_IS": 240,
        "HOLD_REVIEW": 135,
        "REJECT_DUPLICATE": 60,
        "REPAIR_AMOUNT": 60,
        "REPAIR_BENEFICIARY": 45,
        "REPAIR_DATE": 60,
    }
    assert artifact["gold_distribution"]["severity"] == {
        "CRITICAL": 60,
        "HIGH": 105,
        "LOW": 240,
        "MEDIUM": 195,
    }


def test_committed_floor_measurement_provenance_hashes_and_revision_are_real():
    artifact = json.loads(ARTIFACT.read_text())
    provenance = artifact["code_provenance"]
    for key, path in (
        ("hidden_state_sha256", ROOT / "src" / "lossbench" / "vnext" / "hidden_state.py"),
        ("controls_sha256", ROOT / "src" / "lossbench" / "vnext" / "controls.py"),
        ("power_sha256", ROOT / "src" / "lossbench" / "vnext" / "power.py"),
        ("measure_script_sha256", ROOT / "experiments" / "vnext_hidden" / "measure_floors.py"),
    ):
        import hashlib

        assert provenance[key] == hashlib.sha256(path.read_bytes()).hexdigest()
    revision = provenance["git"]["revision"]
    assert len(revision) == 40
    if (ROOT / ".git").exists():
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=ROOT,
            check=True,
        )


def test_power_independence_assumption_is_not_silently_presented_as_data():
    artifact = json.loads(ARTIFACT.read_text())
    assumption = artifact["power"]["assumption"].lower()
    assert "independent bernoulli" in assumption
    assert "planning assumption" in assumption
    estimate = artifact["prompt_cost"]["future_local_model_cost_estimate"]
    assert estimate["status"].startswith("estimate only")
    assert estimate["not_used_in_gates"] is True
    assert math.isfinite(
        next(iter(estimate["estimates_for_one_model_600_calls"].values()))[
            "estimated_cpu_seconds_for_600_calls"
        ]
    )
