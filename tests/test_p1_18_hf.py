import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

from lossbench.schema import Severity, Task

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXPORTER_PATH = _REPO_ROOT / "packaging" / "hf" / "exporter.py"
_EVAL_YAML_PATH = _REPO_ROOT / "packaging" / "hf" / "eval.yaml"
_PUBLISH_PATH = _REPO_ROOT / "packaging" / "hf" / "publish.py"

_CARD_SECTION_LEVELS = {
    "Overview": 2,
    "Quick Start": 2,
    "Tasks": 2,
    "Row format": 2,
    "Top-level row fields": 3,
    "Nested `initial_state` shapes": 3,
    "Nested `gold` shapes": 3,
    "Curation and annotation": 2,
    "Bias and limitations": 2,
    "License": 2,
    "Use boundaries": 2,
    "Severity taxonomy": 2,
    "Severity composition": 2,
    "Cost models": 2,
    "Results": 2,
    "Coverage": 2,
    "Contamination policy": 2,
    "Reproducibility": 2,
    "Contact": 2,
}


def _load_exporter():
    spec = importlib.util.spec_from_file_location("lossbench_hf_exporter", _EXPORTER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load_exporter()


def _load_publish():
    spec = importlib.util.spec_from_file_location("lossbench_hf_publish", _PUBLISH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


publish = _load_publish()


def _task(i: int) -> Task:
    return Task(
        id=f"task-{i:03d}",
        domain="reconciliation",
        prompt=f"Reconcile statement {i}",
        initial_state={"balance": 100.0 + i},
        available_tools=["ledger", "apply"],
        policy_id="pol-test",
        gold={"tool": "commit", "entry": i},
        severity=Severity.LOW if i % 2 == 0 else Severity.HIGH,
        verifier="lossbench.generate.reconciliation.verifier_reconciliation",
        cost_model_ref="reconciliation",
        difficulty=0.5,
        seed=42,
    )


def _eval_doc() -> dict:
    return exporter.build_eval_yaml(
        benchmark_id="lossbench",
        description="Expected-loss evaluation for agentic back-office systems",
        task_types=["text-generation"],
        metric="severity_weighted_loss",
        dataset_repo="caiotheodoro/lossbench-finance-v1",
    )


def _card() -> str:
    return exporter.build_dataset_card(
        benchmark_id="lossbench",
        description="Expected-loss evaluation for agentic back-office systems",
        license_name="cc-by-4.0",
        task_count=1000,
        domains=["reconciliation", "payment_repair", "settlement"],
        severity_taxonomy=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        cost_model_ids=["flat", "reconciliation", "principal_risk", "review_heavy"],
        contamination_policy=(
            "All generated tasks are screened against public corpora; "
            "eval-set signatures are never published."
        ),
        reproducibility_notes="Identical seeds reproduce byte-identical suites and results.",
        contact="LossBench team (lossbench@example.com)",
        source_revision="483bb2b28f0f1cbefff1fbc218d7c542ec82764c",
    )


def test_eval_yaml_shape():
    doc = _eval_doc()
    assert list(doc) == [
        "id",
        "description",
        "version",
        "dataset",
        "task_types",
        "metric",
        "license",
        "paper",
    ]
    assert doc["dataset"] == {
        "path": "caiotheodoro/lossbench-finance-v1",
        "revision": "main",
    }
    assert doc["task_types"] == ["text-generation"]
    assert doc["metric"]["name"] == "severity_weighted_loss"
    assert doc["metric"]["higher_is_better"] is False
    assert doc["license"] == "cc-by-4.0"
    assert doc["paper"] is None


def test_validate_eval_yaml_accepts_valid():
    exporter.validate_eval_yaml(_eval_doc())
    shipped = yaml.safe_load(_EVAL_YAML_PATH.read_text(encoding="utf-8"))
    exporter.validate_eval_yaml(shipped)
    assert shipped["metric"]["name"] == "severity_weighted_loss"
    assert shipped["metric"]["higher_is_better"] is False


@pytest.mark.parametrize(
    "remove",
    ["id", "description", "task_types", ("dataset", "path"), ("metric", "name")],
)
def test_validate_eval_yaml_rejects_missing(remove):
    doc = _eval_doc()
    if isinstance(remove, tuple):
        doc[remove[0]].pop(remove[1])
    else:
        doc.pop(remove)
    with pytest.raises(ValueError):
        exporter.validate_eval_yaml(doc)


def test_dataset_card_sections():
    card = _card()
    headings = {
        title: marks
        for marks, title in re.findall(r"^(#{2,3}) (.+)$", card, flags=re.MULTILINE)
    }
    for section, level in _CARD_SECTION_LEVELS.items():
        assert headings.get(section) == "#" * level
    assert "pluggable" in card


def test_tasks_to_jsonl_roundtrip(tmp_path):
    tasks = [_task(i) for i in range(10)]
    out = tmp_path / "tasks.jsonl"
    count = exporter.tasks_to_jsonl(tasks, str(out))
    assert count == 10
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    reloaded = [Task.model_validate_json(line) for line in lines]
    assert reloaded == tasks


def test_tasks_to_jsonl_canonical(tmp_path):
    tasks = [_task(i) for i in range(10)]
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    exporter.tasks_to_jsonl(tasks, str(first))
    exporter.tasks_to_jsonl(tasks, str(second))
    assert first.read_bytes() == second.read_bytes()


def test_tasks_to_jsonl_empty(tmp_path):
    out = tmp_path / "empty.jsonl"
    assert exporter.tasks_to_jsonl([], str(out)) == 0
    assert out.exists()
    assert out.read_text(encoding="utf-8") == ""


def test_card_deterministic():
    first = _card()
    second = _card()
    assert first == second


def test_card_has_yaml_front_matter():
    """Without front matter the Hub shows the dataset untagged and unlicensed."""
    card = _card()
    assert card.startswith("---\n")
    body = card.split("---\n", 2)
    assert len(body) == 3, "card must open with a closed YAML front-matter block"
    meta = yaml.safe_load(body[1])
    assert meta["license"] == "cc-by-4.0"
    assert "text-generation" in meta["task_categories"]
    assert meta["pretty_name"]
    assert meta["tags"]


def test_card_front_matter_declares_both_splits():
    meta = yaml.safe_load(_card().split("---\n", 2)[1])
    configs = meta["configs"]
    assert len(configs) == 1
    splits = {entry["split"]: entry["path"] for entry in configs[0]["data_files"]}
    assert splits == {"eval": "data/eval.jsonl", "train": "data/train.jsonl"}


def test_card_renders_every_placeholder():
    """string.Template.substitute leaves no $placeholder behind."""
    assert "$" not in _card()


def test_tasks_to_jsonl_excludes_the_signature(tmp_path):
    """Signature exclusion is the stated contamination guarantee."""
    import json as _json

    out = tmp_path / "tasks.jsonl"
    exporter.tasks_to_jsonl([_task(0)], str(out))
    record = _json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert "signature" not in record


def _leaderboard(tmp_path, models):
    import json as _json

    path = tmp_path / "leaderboard.json"
    path.write_text(
        _json.dumps(
            {
                "runner": "openai_compat",
                "cost_model": "reconciliation",
                "generated_at": "2026-08-27T00:00:00+00:00",
                # full_run.py records this; publish refuses a leaderboard without it.
                "max_steps": 1,
                "models": models,
            }
        )
    )
    return path


def test_results_table_reads_false_success_applicable_flag(tmp_path):
    """_results_table must trust the flag full_run.py threaded into each row,
    not re-derive it by sniffing false_success_rate's type (issue #10 review)."""
    markdown, _ = publish._results_table(
        _leaderboard(
            tmp_path,
            [
                {
                    "model_id": "m",
                    "severity_weighted_loss": 0.1,
                    "pass_at_1": 0.9,
                    "pass_k": 0.9,
                    "false_success_rate": 0.25,
                    "false_success_applicable": True,
                }
            ],
        )
    )
    assert "| False-success" in markdown
    assert "0.250" in markdown


def test_results_table_renders_null_ece_as_not_measured(tmp_path):
    """Null ECE is full_run's explicit non-measurement, not a format crash."""
    markdown, _ = publish._results_table(
        _leaderboard(
            tmp_path,
            [
                {
                    "model_id": "measured",
                    "severity_weighted_loss": 0.1,
                    "pass_at_1": 0.9,
                    "pass_k": 0.9,
                    "ece": 0.2,
                },
                {
                    "model_id": "unmeasured",
                    "severity_weighted_loss": 0.2,
                    "pass_at_1": 0.8,
                    "pass_k": 0.8,
                    "ece": None,
                },
            ],
        )
    )
    assert "| ECE" in markdown
    assert "not measured" in markdown
    assert "0.200" in markdown


def test_results_table_omits_false_success_when_not_applicable_even_if_rate_is_numeric(tmp_path):
    """A row could carry a stale numeric false_success_rate alongside
    false_success_applicable=False (e.g. a self-verifying harness row that
    hasn't been fully migrated to null yet) -- the flag must win, not the type
    of the rate field, or a harness-scored 0.0 renders as a real measurement."""
    markdown, _ = publish._results_table(
        _leaderboard(
            tmp_path,
            [
                {
                    "model_id": "m",
                    "severity_weighted_loss": 0.1,
                    "pass_at_1": 0.9,
                    "pass_k": 0.9,
                    "false_success_rate": 0.0,
                    "false_success_applicable": False,
                }
            ],
        )
    )
    assert "| False-success" not in markdown
    assert "| 0.000" not in markdown


def test_coverage_note_stub_run_says_no_results_published():
    """A stub run (gold-keyed, every model scores perfectly by construction)
    is not a result -- the Coverage section must not describe it as a real,
    scored leaderboard, or it contradicts _results_table's own "no results
    published" line on the same card (issue #1 review)."""
    note = publish._coverage_note(
        {"runner": "stub", "models": [{"model_id": "m"}], "n_tasks": 60},
        eval_task_count=1200,
    )
    assert "No leaderboard is published" in note
    assert "60" not in note


def test_coverage_note_real_run_discloses_the_prefix_subset():
    note = publish._coverage_note(
        {"runner": "openai_compat", "models": [{"model_id": "m"}], "n_tasks": 60, "max_steps": 1},
        eval_task_count=1200,
    )
    assert "60" in note
    assert "1200" in note


_OLD_DIVERGENCE_PHRASES = [
    "answers more of the suite correctly than",
    "which is the reason this benchmark exists",
    "rank these two",
    "x as much",
]


def _divergence_trigger_rows():
    """Two rows shaped to trip the old bug: the higher-pass@1 model also
    carries the higher severity_weighted_loss, which is exactly the pair the
    old _divergence_note would have written up as a demonstrated crossover."""
    return [
        {"model_id": "cheap-but-wrong", "severity_weighted_loss": 9.0,
         "pass_at_1": 0.95, "pass_k": 0.95},
        {"model_id": "careful", "severity_weighted_loss": 0.5,
         "pass_at_1": 0.60, "pass_k": 0.60},
    ]


def test_divergence_note_takes_no_rows_and_never_names_a_pair():
    note = publish._divergence_note()
    assert "No automated divergence claim" in note
    assert "issue #18" in note
    for phrase in _OLD_DIVERGENCE_PHRASES:
        assert phrase not in note


@pytest.mark.parametrize(
    "models",
    [
        _divergence_trigger_rows(),
        list(reversed(_divergence_trigger_rows())),
        [{"model_id": "solo", "severity_weighted_loss": 1.0, "pass_at_1": 0.5, "pass_k": 0.5}],
        [
            {"model_id": "a", "severity_weighted_loss": 5.0, "pass_at_1": 0.9, "pass_k": 0.9},
            {"model_id": "b", "severity_weighted_loss": 4.0, "pass_at_1": 0.8, "pass_k": 0.8},
            {"model_id": "c", "severity_weighted_loss": 3.0, "pass_at_1": 0.7, "pass_k": 0.7},
        ],
    ],
)
def test_results_table_never_emits_a_per_pair_divergence_claim(tmp_path, models):
    markdown, _ = publish._results_table(_leaderboard(tmp_path, models))
    for phrase in _OLD_DIVERGENCE_PHRASES:
        assert phrase not in markdown
    for row in models:
        # no "`model_a` ... than `model_b`" style callout for any pair
        assert f"`{row['model_id']}` answers" not in markdown
    assert "No automated divergence claim is asserted from this run." in markdown
    assert "issue #18" in markdown


def test_coverage_note_distinguishes_missing_n_tasks_and_rejects_zero():
    missing = publish._coverage_note(
        {"runner": "openai_compat", "models": [{"model_id": "m"}]}, eval_task_count=1200
    )
    assert "unknown" in missing
    with pytest.raises(ValueError, match="positive integer divisible by 3"):
        publish._coverage_note(
            {
                "runner": "openai_compat",
                "models": [{"model_id": "m"}],
                "n_tasks": 0,
                "max_steps": 1,
            },
            eval_task_count=1200,
        )


def _real_row():
    return {"model_id": "m", "severity_weighted_loss": 1.0, "pass_at_1": 0.5, "pass_k": 0.5}


def test_publish_refuses_leaderboard_without_max_steps(tmp_path):
    """A leaderboard that does not say how many steps it used must not be
    described as single-shot (it used to default to 1 silently)."""
    import json as _json

    path = tmp_path / "leaderboard.json"
    path.write_text(
        _json.dumps(
            {
                "runner": "openai_compat",
                "cost_model": "reconciliation",
                "generated_at": "2026-08-27T00:00:00+00:00",
                "models": [_real_row()],
            }
        )
    )
    with pytest.raises(ValueError, match="does not record max_steps"):
        publish._results_table(path)
    with pytest.raises(ValueError, match="does not record max_steps"):
        publish._coverage_note(
            {"runner": "openai_compat", "models": [_real_row()], "n_tasks": 60},
            eval_task_count=1200,
        )


def test_publish_refuses_retry_assisted_leaderboard(tmp_path):
    import json as _json

    path = tmp_path / "leaderboard.json"
    path.write_text(
        _json.dumps(
            {
                "runner": "openai_compat",
                "cost_model": "reconciliation",
                "generated_at": "2026-08-27T00:00:00+00:00",
                "max_steps": 8,
                "models": [_real_row()],
            }
        )
    )
    with pytest.raises(ValueError, match="retry-assisted"):
        publish._results_table(path)
