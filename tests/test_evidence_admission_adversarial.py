"""Adversarial evidence-admission regressions for D068/issue #17."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from lossbench.eval.h1_protocol import _completion_violations
from lossbench.eval.oracle_free_harness import OracleFreeEvalHarness, parse_exact_contract_object
from lossbench.generate import generate_suite
from lossbench.publish.hf import (
    _read_json_object,
    _require_matching_provenance,
    _validate_results_rows,
)
from lossbench.run.regimes import oracle_free_run_metadata
from lossbench.runners.base import RunnerResult
from lossbench.util.strict_json import strict_json_loads

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_space_leaderboard():
    spec = importlib.util.spec_from_file_location(
        "adversarial_space_leaderboard",
        _REPO_ROOT / "spaces" / "leaderboard" / "leaderboard.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OneShotRunner:
    name = "one-shot"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def decide(self, prompt: str, **params) -> RunnerResult:
        self.calls += 1
        return RunnerResult(
            text=self.text,
            model_id=self.name,
            latency_ms=0.0,
            token_usage={},
            cost=0.0,
        )


def test_strict_json_rejects_duplicate_keys_at_multiple_nesting_levels() -> None:
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        strict_json_loads('{"task_regime":"legacy","task_regime":"single_shot"}')
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        strict_json_loads(
            '{"outer":{"task_regime":"legacy","task_regime":"single_shot"}}'
        )
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        strict_json_loads(
            '{"outer":[{"inner":{"max_steps":1,"max_steps":1.0}}]}'
        )


def _valid_completion_row() -> dict:
    row = {
        "arm": "model-a",
        "task_id": "task-a",
        "seed": 0,
        "step": 0,
        "error": None,
        "text": '{"verdict":"MATCH","exception_type":null}',
        "text_was_string": True,
    }
    row.update(oracle_free_run_metadata(1))
    return row


def _write_completion_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _completion_regime_violations(path: Path, *, documented: bool = True) -> list[str]:
    return _completion_violations(
        path,
        ["model-a"],
        1,
        {
            "model-a": {
                "runner_errored_trials": 0,
                "no_answer_trials": 0,
                "runner_error_rate": 0.0,
                "parse_rate": 1.0,
                "no_answer_rate": 0.0,
            }
        },
        {"n_calls": 1},
        documented,
    )


def test_completion_rows_exact_current_regime_pass_and_blank_legacy_boundary(
    tmp_path: Path,
) -> None:
    path = tmp_path / "completions.jsonl"
    _write_completion_rows(path, [_valid_completion_row()])
    assert _completion_regime_violations(path, documented=True) == []

    legacy_row = {
        key: value
        for key, value in _valid_completion_row().items()
        if key not in oracle_free_run_metadata(1)
    }
    _write_completion_rows(path, [legacy_row])
    assert _completion_regime_violations(path, documented=False) == []
    violations = _completion_regime_violations(path, documented=True)
    assert any("missing, partial, or not exact" in item for item in violations)


@pytest.mark.parametrize(
    "mutation",
    [
        {"task_regime": "legacy_oracle_contaminated_retry"},
        {"oracle_feedback": True},
        {"pass1_eligible": False},
        {"headline_eligible": False},
        {"max_steps": True},
        {"max_steps": 1.0},
        {"feedback_scope": "domain_verifier_verdict"},
        {"harness_id": "lossbench.eval.harness"},
    ],
)
def test_completion_rows_contradictory_or_type_confused_regime_fails_closed(
    tmp_path: Path, mutation: dict
) -> None:
    row = _valid_completion_row()
    row.update(mutation)
    path = tmp_path / "completions.jsonl"
    _write_completion_rows(path, [row])
    violations = _completion_regime_violations(path, documented=True)
    assert any("missing, partial, or not exact" in item for item in violations)


@pytest.mark.parametrize("missing_key", sorted(oracle_free_run_metadata(1)))
def test_completion_rows_partial_provenance_fails_closed(tmp_path: Path, missing_key: str) -> None:
    row = _valid_completion_row()
    row.pop(missing_key)
    path = tmp_path / "completions.jsonl"
    _write_completion_rows(path, [row])
    violations = _completion_regime_violations(path, documented=True)
    assert any("missing, partial, or not exact" in item for item in violations)


def test_completion_row_nested_conflicting_provenance_fails_closed(tmp_path: Path) -> None:
    row = _valid_completion_row()
    row["provenance"] = {
        "task_regime": "legacy_oracle_contaminated_retry",
        "oracle_feedback": True,
    }
    path = tmp_path / "completions.jsonl"
    _write_completion_rows(path, [row])
    violations = _completion_regime_violations(path, documented=True)
    assert any("nested regime provenance" in item for item in violations)


def test_completion_jsonl_duplicate_keys_fail_closed(tmp_path: Path) -> None:
    row = _valid_completion_row()
    raw = json.dumps(row, sort_keys=True)
    # Insert a contradictory duplicate task_regime before the valid encoded key.
    raw = raw.replace(
        '"task_regime": "single_shot"',
        '"task_regime": "legacy_oracle_contaminated_retry", "task_regime": "single_shot"',
    )
    path = tmp_path / "completions.jsonl"
    path.write_text(raw + "\n", encoding="utf-8")
    assert _completion_regime_violations(path, documented=True) == [
        "completions.jsonl is not readable JSON lines"
    ]


def _publication_row(regime: dict) -> dict:
    return {
        "model_id": "model-a",
        "severity_weighted_loss": 0.5,
        "pass_at_1": 0.5,
        "pass_k": 0.5,
        "pass_at_k": 0.5,
        "retry_assisted_pass": None,
        "parse_rate": 0.5,
        "error_rate": 0.0,
        "false_success_rate": None,
        "false_success_applicable": False,
        "ece": None,
        "total_cost": 0.0,
        "mean_duration_ms": 1.0,
        **regime,
    }


def _publication_board(regime: dict) -> dict:
    return {
        "generated_at": "2026-12-11T00:00:00+00:00",
        "suite": "finance-v1",
        "cost_model": "reconciliation",
        "runner": "openai_compat",
        "partial": False,
        "seed": 7,
        "n_tasks": 6,
        "trials": 2,
        "max_steps": 1,
        "metric_mode": "single_shot",
        **regime,
        "models": [_publication_row(regime)],
    }


def test_publication_rejects_duplicate_json_keys_and_nested_provenance(tmp_path: Path) -> None:
    regime = oracle_free_run_metadata(1)
    board = _publication_board(regime)
    _validate_results_rows(board)

    nested = _publication_board(regime)
    nested["models"][0]["provenance"] = {
        "task_regime": "legacy_oracle_contaminated_retry",
        "oracle_feedback": True,
    }
    with pytest.raises(ValueError, match="nested regime provenance"):
        _validate_results_rows(nested)

    raw = json.dumps(board)
    raw = raw.replace(
        '"task_regime": "single_shot"',
        '"task_regime": "legacy_oracle_contaminated_retry", "task_regime": "single_shot"',
        1,
    )
    path = tmp_path / "leaderboard.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        _read_json_object(path)


def test_publication_report_duplicate_contradictory_metadata_fails_closed(tmp_path: Path) -> None:
    regime = oracle_free_run_metadata(1)
    board = _publication_board(regime)
    run = tmp_path / "run-x"
    run.mkdir()
    (run / "leaderboard.json").write_text(json.dumps(board), encoding="utf-8")
    runconfig = {
        "run_id": "run-x",
        "seed": 7,
        "runner": "openai_compat",
        "model_ids": ["model-a"],
        "n_tasks": 6,
        "trials": 2,
        "max_steps": 1,
        "cost_model": "reconciliation",
        **regime,
    }
    (run / "runconfig.json").write_text(json.dumps(runconfig), encoding="utf-8")
    report_lines = [
        "- generated_at: 2026-12-11T00:00:00+00:00",
        "- cost_model: reconciliation",
        *(f"- {key}: {value}" for key, value in regime.items()),
    ]
    (run / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    _require_matching_provenance(run / "leaderboard.json", board)

    with (run / "report.md").open("a", encoding="utf-8") as handle:
        handle.write("- task_regime: legacy_oracle_contaminated_retry\n")
        handle.write("- oracle_feedback: True\n")
    with pytest.raises(ValueError, match="occurs 2 times"):
        _require_matching_provenance(run / "leaderboard.json", board)

    # Nested runconfig provenance is not a side channel either.
    report = (run / "report.md").read_text(encoding="utf-8")
    report = report.replace("- task_regime: legacy_oracle_contaminated_retry\n", "")
    report = report.replace("- oracle_feedback: True\n", "")
    (run / "report.md").write_text(report, encoding="utf-8")
    runconfig["provenance"] = {"task_regime": "legacy_oracle_contaminated_retry"}
    (run / "runconfig.json").write_text(json.dumps(runconfig), encoding="utf-8")
    with pytest.raises(ValueError, match="nested regime provenance"):
        _require_matching_provenance(run / "leaderboard.json", board)


def test_space_loader_rejects_duplicate_and_nested_regime_provenance(tmp_path: Path) -> None:
    leaderboard = _load_space_leaderboard()
    regime = oracle_free_run_metadata(1)
    doc = {"models": [{"model_id": "m", "loss": 0.5, **regime}], **regime}
    path = tmp_path / "board.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert leaderboard.load_leaderboard(path)[0].regime_label == "oracle-free single-shot"

    raw = json.dumps(doc)
    raw = raw.replace(
        '"task_regime": "single_shot"',
        '"task_regime": "legacy_oracle_contaminated_retry", "task_regime": "single_shot"',
        1,
    )
    duplicate_path = tmp_path / "duplicate-board.json"
    duplicate_path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        leaderboard.load_leaderboard(duplicate_path)

    nested = json.loads(json.dumps(doc))
    nested["models"][0]["provenance"] = {"task_regime": "legacy_oracle_contaminated_retry"}
    nested_path = tmp_path / "nested-board.json"
    nested_path.write_text(json.dumps(nested), encoding="utf-8")
    with pytest.raises(ValueError, match="nested regime provenance"):
        leaderboard.load_leaderboard(nested_path)


def test_strict_raw_output_contract_rejects_prose_fencing_and_multiple_objects() -> None:
    valid = '{"verdict":"MATCH","exception_type":null}'
    assert parse_exact_contract_object(valid) == {"verdict": "MATCH", "exception_type": None}
    for malformed in (
        "Here is the answer.\n" + valid,
        valid + "\nThanks.",
        "```json\n" + valid + "\n```",
        valid + "\n" + valid,
        '{"verdict":"MATCH","verdict":"EXCEPTION","exception_type":null}',
    ):
        assert parse_exact_contract_object(malformed) is None


def test_schema_recovery_strict_output_prose_is_contract_failure_not_semantic_score() -> None:
    task = generate_suite("reconciliation", seed=17, n_tasks=1)[0]
    gold = json.dumps({**task.gold, "confidence": 0.7}, sort_keys=True)
    prose = "The answer follows.\n" + gold
    runner = OneShotRunner(prose)
    result = OracleFreeEvalHarness(runner, max_steps=1).run_task(task)
    assert runner.calls == 1
    assert not result.success
    assert not result.parse_ok
    assert result.contract_feedback_codes == ()

    class RecoveryRunner(OneShotRunner):
        def decide(self, prompt: str, **params) -> RunnerResult:
            self.calls += 1
            text = prose if self.calls == 1 else gold
            return RunnerResult(
                text=text,
                model_id=self.name,
                latency_ms=0.0,
                token_usage={},
                cost=0.0,
            )

    recovery = RecoveryRunner(prose)
    result = OracleFreeEvalHarness(recovery, max_steps=2).run_task(task)
    assert recovery.calls == 2
    assert result.success
    assert result.contract_feedback_codes == ("unparseable_json",)


def test_h1_protocol_admission_reads_hash_consistent_completion_regime(tmp_path: Path) -> None:
    """F1 integration: self-consistent contradictory completion evidence fails."""
    import hashlib
    import shutil

    from lossbench.eval.h1_protocol import protocol_violations

    source = _REPO_ROOT / "artifacts" / "2026-12-05T003713-openai_compat-seed7-steps1"
    run = tmp_path / source.name
    run.mkdir()
    for name in ("runconfig.json", "leaderboard.json", "intervals.json", "completions.jsonl"):
        shutil.copyfile(source / name, run / name)

    regime = oracle_free_run_metadata(1)
    for name in ("runconfig.json", "leaderboard.json", "intervals.json"):
        path = run / name
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc.update(regime)
        if name == "leaderboard.json":
            for section in ("models", "floors"):
                for row in doc.get(section, []):
                    row.update(regime)
        path.write_text(json.dumps(doc), encoding="utf-8")

    completion_path = run / "completions.jsonl"
    rows = [
        json.loads(line)
        for line in completion_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Simulate a newly generated strict-contract artifact rather than laundering
    # the historical extraction-lenient bytes: wherever the legacy parser could
    # extract an object, make that exact object the whole raw completion. Rows
    # with no extractable object remain strict-parse failures either way.
    from lossbench.eval.harness import parse_outcome

    for row in rows:
        if isinstance(row.get("text"), str):
            extracted = parse_outcome(row["text"])
            if extracted is not None:
                row["text"] = json.dumps(extracted, sort_keys=True)

    def rewrite_completions(mutate) -> None:
        for row in rows:
            row.update(regime)
            mutate(row)
        completion_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        digest = hashlib.sha256(completion_path.read_bytes()).hexdigest()
        config = json.loads((run / "runconfig.json").read_text(encoding="utf-8"))
        config["endpoint"]["completions"]["sha256"] = digest
        (run / "runconfig.json").write_text(json.dumps(config), encoding="utf-8")

    rewrite_completions(lambda row: None)
    runconfig = json.loads((run / "runconfig.json").read_text(encoding="utf-8"))
    declared = list(runconfig["model_ids"])
    assert protocol_violations(run, declared) == []

    def contradict(row: dict) -> None:
        row.update(
            {
                "task_regime": "legacy_oracle_contaminated_retry",
                "oracle_feedback": True,
                "pass1_eligible": False,
                "headline_eligible": False,
            }
        )

    rewrite_completions(contradict)

    violations = protocol_violations(run, declared)
    assert any(
        "completions.jsonl holds" in item and "regime provenance" in item
        for item in violations
    )


def test_h1_current_completion_parse_rate_uses_strict_raw_contract(tmp_path: Path) -> None:
    row = _valid_completion_row()
    row["text"] = "reasoning first\n" + row["text"]
    path = tmp_path / "completions.jsonl"
    _write_completion_rows(path, [row])
    violations = _completion_violations(
        path,
        ["model-a"],
        1,
        {
            "model-a": {
                "runner_errored_trials": 0,
                "no_answer_trials": 1,
                "runner_error_rate": 0.0,
                "parse_rate": 0.0,
                "no_answer_rate": 1.0,
            }
        },
        {"n_calls": 1},
        True,
    )
    assert violations == []


@pytest.mark.parametrize("filename", ["runconfig.json", "leaderboard.json", "intervals.json"])
def test_h1_measurement_json_duplicate_keys_fail_closed(tmp_path: Path, filename: str) -> None:
    from lossbench.eval.h1_protocol import _load

    path = tmp_path / filename
    path.write_text(
        '{"task_regime":"legacy_oracle_contaminated_retry",'
        '"task_regime":"single_shot","runner":"openai_compat"}',
        encoding="utf-8",
    )
    assert _load(path) is None
