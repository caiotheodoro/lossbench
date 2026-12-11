"""The "separated" flag must be able to fire at any roster size, and a stub
run must not present gold-keyed model rows as separations.

Background. The smoothed bootstrap p-value cannot go below 2/(n+1). With a
fixed 10,000 resamples and one Holm family over every arm pair x cost
profile, 12 arms (9 models + 3 reference arms) gave 264 comparisons and a
best attainable adjusted p of 0.0528: nothing could be flagged, including
the chance floor against the rule oracle. These tests pin the repair at 12
arms with non-stub arms, which the default 7-arm stub run never exercised.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # scripts/ is not an installed package

from lossbench.costs.registry import list_cost_profiles  # noqa: E402
from lossbench.generate import DOMAINS, generate_suite  # noqa: E402
from lossbench.metrics.bootstrap import (  # noqa: E402
    DEFAULT_RESAMPLES,
    MAX_RESAMPLES,
    flag_can_fire,
    min_attainable_holm_p,
    required_resamples,
)
from lossbench.runners.floors import FLOOR_ARMS  # noqa: E402
from scripts.full_run import STUB_BANNER, _paired_intervals  # noqa: E402

N_PROFILES = len(list_cost_profiles())
N_MODELS = 9


def _tasks(per_domain: int = 20):
    tasks = []
    for domain in DOMAINS:
        tasks += generate_suite(domain, seed=7, n_tasks=per_domain)
    return tasks


def _arm(tasks, wrong: set[int]):
    return tasks, [
        SimpleNamespace(
            task_id=task.id,
            success=i not in wrong,
            errored=False,
            parse_ok=True,
            answered=True,
        )
        for i, task in enumerate(tasks)
    ]


def _twelve_arms():
    """3 reference arms + 9 scripted (non-stub) model arms on 60 tasks.

    m0 and m1 are identical and nearly perfect; m8 is wrong on three tasks
    in four. The patterns are constructed: they exercise the instrument and
    say nothing about any real model.
    """
    tasks = _tasks()
    n = len(tasks)
    floor_wrong = {i for i in range(n) if i % 4 != 0}  # ~0.25 pass, like the modal floor
    arms = {
        "modal_constant": _arm(tasks, floor_wrong),
        "blind_enumerator": _arm(tasks, floor_wrong),
        "rule_oracle": _arm(tasks, set()),
    }
    assert tuple(arms) == tuple(FLOOR_ARMS)
    for k in range(N_MODELS):
        wrong = {i for i in range(n) if k >= 2 and i % 12 < k + 1} if k < 8 else floor_wrong
        arms[f"m{k}"] = _arm(tasks, wrong)
    return arms


@pytest.fixture(scope="module")
def twelve():
    return _paired_intervals(_twelve_arms(), trials=1, use_stub=False)


def test_old_configuration_could_not_fire_at_twelve_arms():
    """The defect, as arithmetic: one family of 264 at 10,000 resamples."""
    assert 66 * N_PROFILES == 264
    assert min_attainable_holm_p(264, DEFAULT_RESAMPLES) == pytest.approx(0.0528, abs=1e-4)
    assert flag_can_fire(264, DEFAULT_RESAMPLES) is False
    assert flag_can_fire(84, DEFAULT_RESAMPLES) is True  # the 7-arm default hid it


def test_twelve_arms_families_and_resolution(twelve):
    assert twelve["n_comparisons"] == 264 == len(twelve["comparisons"])
    models = twelve["families"]["models"]
    controls = twelve["families"]["reference_controls"]
    # 36 model pairs + 27 model-reference pairs, and 3 reference pairs.
    assert models["n_comparisons"] == (36 + 27) * N_PROFILES == 252
    assert controls["n_comparisons"] == 3 * N_PROFILES == 12
    # Resamples scale with the family, so the flag is reachable with margin.
    assert twelve["n_resamples"] == required_resamples(252) > DEFAULT_RESAMPLES
    for family in (models, controls):
        assert family["flag_can_fire"] is True
        assert family["min_attainable_p_holm"] <= 0.05 / 5 + 1e-12
    assert all(c["n_resamples"] == twelve["n_resamples"] for c in twelve["comparisons"])


def test_twelve_arms_flag_fires_on_real_differences_and_not_on_nulls(twelve):
    by_pair = {(c["cost_model"], c["arm_a"], c["arm_b"]): c for c in twelve["comparisons"]}
    for profile in list_cost_profiles():
        # A model wrong on 3 tasks in 4 against a near-perfect one.
        strong = by_pair[(profile, "m0", "m8")]
        assert strong["family"] == "models" and strong["measurement"] is True
        assert strong["loss_ci_excludes_zero"] is True
        assert strong["loss_diff_p_holm"] < 0.05
        assert strong["separated"] is True
        # The chance floor against the ceiling: the comparison the verifier
        # found flagged "no" at 12 arms.
        control = by_pair[(profile, "modal_constant", "rule_oracle")]
        assert control["family"] == "reference_controls"
        assert control["separated"] is True
        # Identical arms are never separated.
        null = by_pair[(profile, "m0", "m1")]
        assert null["loss_diff"] == 0.0 and null["loss_diff_p"] == 1.0
        assert null["separated"] is False
    assert twelve["families"]["models"]["n_separated"] > 0
    # No comparison in a non-stub run is withheld or unmarked.
    assert all(c["separated"] in (True, False) for c in twelve["comparisons"])
    assert "banner" not in twelve and twelve["runner"] == "openai_compat"


def test_family_membership_is_by_arm_role_not_by_outcome(twelve):
    """Identical model arms stay in the family (dropping them because their
    observed difference is zero would select hypotheses on the data)."""
    for c in twelve["comparisons"]:
        n_ref = (c["arm_a"] in FLOOR_ARMS) + (c["arm_b"] in FLOOR_ARMS)
        assert c["family"] == ("reference_controls" if n_ref == 2 else "models")
        assert c["kind"] == (
            "model_vs_model", "model_vs_reference", "reference_vs_reference"
        )[n_ref]


def test_holm_is_applied_within_each_family(twelve):
    from lossbench.metrics.bootstrap import holm_adjust

    for family in ("models", "reference_controls"):
        members = [c for c in twelve["comparisons"] if c["family"] == family]
        expected = holm_adjust([c["loss_diff_p"] for c in members])
        assert [c["loss_diff_p_holm"] for c in members] == pytest.approx(expected)
        # The correction is real: adjusted p is never below the raw p.
        assert all(c["loss_diff_p_holm"] >= c["loss_diff_p"] for c in members)


@pytest.mark.parametrize("n_models", [1, 4, 9, 12, 20, 40])
def test_flag_is_reachable_or_withheld_for_any_roster(n_models):
    """For any roster the flag either can fire or is withheld; it is never
    reported from a configuration in which it could not have fired."""
    pairs = n_models * (n_models - 1) // 2 + n_models * len(FLOOR_ARMS)
    family = pairs * N_PROFILES
    n = required_resamples(family)
    assert DEFAULT_RESAMPLES <= n <= MAX_RESAMPLES
    if n < MAX_RESAMPLES:
        assert min_attainable_holm_p(family, n) <= 0.05 / 5 + 1e-12
    assert flag_can_fire(family, n) == (min_attainable_holm_p(family, n) < 0.05)


def test_flag_is_withheld_when_it_cannot_fire(monkeypatch):
    """Cap the resamples so the model family is out of reach: the flag must
    read None with a reason, not False."""
    import scripts.full_run as full_run

    monkeypatch.setattr(
        "lossbench.run.inference.required_resamples", lambda family, alpha=0.05: 2000
    )
    doc = full_run._paired_intervals(_twelve_arms(), trials=1, use_stub=False)
    models = doc["families"]["models"]
    assert models["flag_can_fire"] is False and models["n_separated"] == 0
    assert models["min_attainable_p_holm"] > 0.05
    withheld = [c for c in doc["comparisons"] if c["family"] == "models"]
    assert all(c["separated"] is None for c in withheld)
    assert all("withheld" in c["separated_note"] for c in withheld)
    # The small control family is still within reach and still reports.
    assert doc["families"]["reference_controls"]["flag_can_fire"] is True


def test_stub_models_are_marked_and_never_flagged():
    doc = _paired_intervals(_twelve_arms(), trials=1, use_stub=True)
    assert doc["banner"] == STUB_BANNER
    assert doc["runner"] == "stub"
    assert doc["stub_model_arms"] == [f"m{k}" for k in range(N_MODELS)]
    assert "models" not in doc["families"]
    assert doc["n_measurements"] == 3 * N_PROFILES
    for c in doc["comparisons"]:
        if c["arm_a"] not in FLOOR_ARMS or c["arm_b"] not in FLOOR_ARMS:
            assert c["measurement"] is False and c["family"] is None
            assert c["separated"] is None and c["loss_diff_p_holm"] is None
            assert "stub" in c["separated_note"]
        else:
            assert c["measurement"] is True and c["family"] == "reference_controls"
            assert c["separated"] in (True, False)


def test_full_run_at_twelve_arms_writes_a_marked_stub_intervals_file(tmp_path):
    """End to end through the CLI with 9 model ids (stub: no key in CI)."""
    env = {k: v for k, v in __import__("os").environ.items() if k != "LOSSBENCH_API_KEY"}
    result = subprocess.run(
        [
            sys.executable, "-m", "scripts.full_run",
            "--out", str(tmp_path / "artifacts"),
            "--seed", "7", "--n-tasks", "90",
            "--models", ",".join(f"model-{k}" for k in range(N_MODELS)),
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=600, env=env,
    )
    assert result.returncode == 0, result.stderr
    (run_dir,) = [p for p in (tmp_path / "artifacts").iterdir() if p.is_dir()]
    text = (run_dir / "intervals.json").read_text()
    assert "STUB" in text
    doc = json.loads(text)
    assert doc["banner"] == STUB_BANNER and doc["runner"] == "stub"
    assert doc["n_comparisons"] == 264
    separated = [c for c in doc["comparisons"] if c["separated"] is True]
    # Every flagged row is a reference arm against a reference arm.
    assert separated and all(c["kind"] == "reference_vs_reference" for c in separated)
    assert all(
        c["arm_a"] in FLOOR_ARMS and c["arm_b"] in FLOOR_ARMS for c in separated
    )
    floor_vs_ceiling = next(
        c for c in doc["comparisons"]
        if (c["cost_model"], c["arm_a"], c["arm_b"])
        == ("reconciliation", "modal_constant", "rule_oracle")
    )
    assert floor_vs_ceiling["separated"] is True  # was "no" at 12 arms
    report = (run_dir / "report.md").read_text()
    assert "n/a (stub arm, not a measurement)" in report
    assert "paired intervals, STUB PIPELINE SMOKE OUTPUT" in report
