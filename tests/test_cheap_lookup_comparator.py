"""A no-judgement lookup arm is shipped and its score is pinned.

Round-0 audit: such an arm scores about 0.73 with no CRITICAL error and
nothing in the repository reported it.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.baselines.cheap_lookup import SEEDS, score  # noqa: E402
from lossbench.runners import comparators  # noqa: E402
from lossbench.runners.floors import FLOOR_ARMS  # noqa: E402

RESULT = Path(__file__).resolve().parent.parent / (
    "experiments/baselines/results/cheap_lookup_n3000.json"
)


def test_it_is_not_a_reference_arm_of_the_registered_run():
    assert not set(comparators.COMPARATOR_ARMS) & set(FLOOR_ARMS)


def test_seed7_small_suite_matches_the_audit_figure():
    row = score("cheap_lookup", seed=7, per_domain=100)
    assert round(row["pass_rate"], 4) == 0.7333  # the round-0 audit's number
    assert row["errors_by_severity"]["CRITICAL"] == 0
    modal = score("modal_constant", seed=7, per_domain=100)
    assert modal["pass_rate"] < row["pass_rate"] < 1.0


def test_committed_result_is_what_the_code_produces_on_one_seed():
    committed = json.loads(RESULT.read_text())
    assert committed["tasks_per_domain"] == 1000
    assert sorted(committed["seeds"]) == sorted(str(s) for s in SEEDS)
    assert committed["seeds"]["101"]["cheap_lookup"] == score("cheap_lookup", 101, 1000)
    for seed in committed["seeds"].values():
        assert 0.70 < seed["cheap_lookup"]["pass_rate"] < 0.75
        assert seed["cheap_lookup"]["errors_by_severity"]["CRITICAL"] == 0
        assert seed["rule_oracle"]["pass_rate"] == 1.0


def test_the_table_reads_the_input_and_uses_no_gold():
    import inspect

    source = inspect.getsource(comparators)
    assert ".gold" not in source and "compute_verdict_from_state" not in source
