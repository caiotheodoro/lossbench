"""Execute the committed minimal third-party domain/model example hermetically."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from lossbench.costs.registry import load_cost_profile_file
from lossbench.eval import EvalHarness
from lossbench.generate import generate_suite, validate_domain
from lossbench.runners import make_runner

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "minimal-third-party"


def _load_example():
    module_path = EXAMPLE_DIR / "toy_domain.py"
    spec = importlib.util.spec_from_file_location("lossbench_toy_domain_example", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_minimal_third_party_domain_model_and_cost_file_execute_without_network():
    example = _load_example()
    example.register_example(replace=True)

    validation = validate_domain(example.DOMAIN, seed=17, n_tasks=5)
    assert validation == {
        "deterministic": True,
        "domain": example.DOMAIN,
        "gold_verified": True,
        "n_tasks": 5,
        "seed": 17,
        "verifier": example.VERIFIER_NAME,
    }

    tasks = generate_suite(example.DOMAIN, seed=17, n_tasks=5)
    runner = make_runner(example.RUNNER_KIND)
    results = EvalHarness(runner=runner, max_steps=1).run_suite(tasks, trials=1, seed=0)
    assert len(results) == 5
    assert all(result.success for result in results)
    assert all(result.parse_ok for result in results)
    assert sum(result.cost for result in results) == 0.0

    profile = load_cost_profile_file(EXAMPLE_DIR / "toy_costs.yaml")
    assert profile.id == "toy_payment_costs"
    assert set(profile.severity_costs) == {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
