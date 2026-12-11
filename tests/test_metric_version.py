"""Metric-version compatibility tests (issues #13/#14/#19)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.generate import generate_suite  # noqa: E402


def test_per_task_loss_is_total_at_v1_and_mean_per_trial_at_v2():
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    results = [
        SimpleNamespace(success=False),
        SimpleNamespace(success=True),
        SimpleNamespace(success=False),
    ]
    v1, _ = full_run._per_task([task], results, 3, "reconciliation", metric_version=1)
    v2, _ = full_run._per_task([task], results, 3, "reconciliation", metric_version=2)
    assert v2[0] == pytest.approx(v1[0] / 3)
    assert v1[0] != pytest.approx(v2[0])


def test_same_sample_v2_rejects_incomplete_result_coverage():
    tasks = generate_suite("reconciliation", seed=7, n_tasks=1)
    result = SimpleNamespace(success=False, errored=False, answered=True, parse_ok=True)
    arms = {
        "a": (tasks, [result]),
        "b": (tasks, [result]),
    }
    with pytest.raises(ValueError, match="complete same-sample trials"):
        full_run._paired_intervals(arms, trials=3, metric_version=2)


def _ordered_result(task_id: str):
    return SimpleNamespace(
        task_id=task_id,
        success=False,
        errored=False,
        answered=True,
        parse_ok=True,
    )


@pytest.mark.parametrize(
    "ordered_ids",
    (
        pytest.param(
            lambda ids: [ids[0], ids[0], ids[0], ids[0]],
            id="duplicated-first-missing-second",
        ),
        pytest.param(lambda ids: [ids[0], ids[1], ids[1], ids[1]], id="count-preserving-skew"),
        pytest.param(
            lambda ids: [ids[1], ids[1], ids[1], ids[1]],
            id="duplicated-second-missing-first",
        ),
        pytest.param(lambda ids: [ids[0], ids[1], ids[0], ids[1]], id="permuted-result-order"),
    ),
)
def test_same_sample_v2_rejects_count_complete_matrix_order_defects(ordered_ids):
    tasks = generate_suite("reconciliation", seed=7, n_tasks=2)
    ids = [task.id for task in tasks]
    malformed = [_ordered_result(task_id) for task_id in ordered_ids(ids)]
    arms = {
        "a": (tasks, malformed),
        "b": (tasks, malformed),
    }
    assert len(malformed) == len(tasks) * 2
    with pytest.raises(ValueError, match="task-major trial order"):
        full_run._paired_intervals(arms, trials=2, metric_version=2)


def test_same_sample_v2_rejects_results_without_task_id_before_pairing():
    tasks = generate_suite("reconciliation", seed=7, n_tasks=1)
    anonymous = [
        SimpleNamespace(success=False, errored=False, answered=True, parse_ok=True)
        for _ in range(2)
    ]
    arms = {"a": (tasks, anonymous), "b": (tasks, anonymous)}
    with pytest.raises(ValueError, match="must carry task_id"):
        full_run._paired_intervals(arms, trials=2, metric_version=2)


def test_same_sample_v2_rejects_cross_arm_task_order_mismatch():
    tasks_a = generate_suite("reconciliation", seed=7, n_tasks=2)
    tasks_b = list(reversed(tasks_a))

    def exact_results(tasks):
        return [
            _ordered_result(task.id)
            for task in tasks
            for _ in range(2)
        ]

    arms = {
        "a": (tasks_a, exact_results(tasks_a)),
        "b": (tasks_b, exact_results(tasks_b)),
    }
    with pytest.raises(ValueError, match="identical same-sample task order"):
        full_run._paired_intervals(arms, trials=2, metric_version=2)


def test_v1_keeps_legacy_no_same_sample_length_gate():
    tasks = generate_suite("reconciliation", seed=7, n_tasks=1)
    result = SimpleNamespace(success=False, errored=False, answered=True, parse_ok=True)
    arms = {
        "a": (tasks, [result]),
        "b": (tasks, [result]),
    }
    # v1 replay compatibility: the historical scorer did not add the v2 gate.
    out = full_run._paired_intervals(arms, trials=3, metric_version=1)
    assert "metric_version" not in out
    assert out["statistic"].startswith("arm_a minus arm_b; total")
