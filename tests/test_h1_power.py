"""The power simulation is labelled, reproducible in miniature, and committed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # experiments/ is not installed

from experiments.h1_control import power  # noqa: E402
from lossbench.costs.registry import load_cost_profile  # noqa: E402
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402
from lossbench.metrics.bootstrap import resample_indices  # noqa: E402
from lossbench.metrics.h1 import H1_PROFILES  # noqa: E402

RESULT = REPO / "experiments/h1_control/results/power_n3000_draws100.json"


def _layout(per_domain: int, resamples: int) -> dict:
    tasks = [t for d in DOMAINS for t in generate_suite(d, seed=7, n_tasks=per_domain)]
    sev = np.asarray([t.severity.value for t in tasks])
    profiles = {p: load_cost_profile(p) for p in H1_PROFILES}
    strata = [t.domain for t in tasks]
    return {
        "sev": sev,
        "strata": strata,
        "profiles": profiles,
        "indices": resample_indices(strata, resamples, 1),
        "k": {
            p: np.asarray([profiles[p].severity_costs[s] for s in sev.tolist()])
            for p in H1_PROFILES
        },
    }


def test_a_cell_is_deterministic_and_marks_whether_the_flip_is_true():
    layout = _layout(200, 400)
    a = power.cell(0.9, 0.04, 2, layout, 0)
    b = power.cell(0.9, 0.04, 2, layout, 0)
    assert a == b
    assert a["is_true_flip"] and set(a["true_flip_profiles"]) <= set(H1_PROFILES)
    errors = a["expected_errors_per_arm"]
    assert errors[0] < errors[1]
    for pid in a["true_flip_profiles"]:
        loss = a["expected_loss_per_arm"][pid]
        assert loss[0] > loss[1]


def test_no_skew_is_not_called_a_true_flip():
    row = power.cell(0.5, 0.04, 1, _layout(200, 400), 0)
    assert row["is_true_flip"] is False


def test_the_committed_power_file_is_labelled_and_complete():
    doc = json.loads(RESULT.read_text())
    assert "POST HOC" in doc["banner"] and "NOT MODEL EVIDENCE" in doc["banner"]
    assert doc["suite_layout"] == {
        "seed": 7,
        "tasks": 3000,
        "by_severity": doc["suite_layout"]["by_severity"],
    }
    assert len(doc["cells"]) == len(power.SKEWS) * len(power.GAPS)
    for row in doc["cells"]:
        assert row["draws"] == 100
        assert 0 <= row["supported"] <= 100
        lo, hi = row["supported_wilson95"]
        assert lo - 1e-9 <= row["supported_rate"] <= hi + 1e-9
