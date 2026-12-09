# Red-team checks

Date: 2026-12-09. Every row names a check actually run in this branch or its
stacked reproduction-gate base. A missing row is not a claim of absence. These
checks are complements to the full suite, not replacements for it.

| Attack | Why it matters | Exact check run | Result |
|---|---|---|---|
| Edit a byte-frozen HSR harness file and see whether review notices | Frozen evidence is useless if drift is silent | `uv run pytest -q tests/test_frozen_harness_bytes.py` | passed, 1 test, exit 0 |
| Hand-edit the README result table away from the validity annex | Public numbers can diverge from artifacts | `uv run pytest -q tests/test_readme_numbers.py` | passed, 1 test, exit 0 |
| Treat a flat cost profile as if it could rank differently from accuracy | The H0 theorem would be vacuous if untested | `uv run pytest -q tests/test_flat_cost_theorem.py` | passed, 30 tests, exit 0 |
| Let the decisions index drift after appending a decision | Readers would navigate stale governance | `uv run python scripts/decisions_index.py --check` | reproduced, exit 0 |
| Re-read USD stakes prose as confirmatory H1 evidence | Post hoc stakes can be overclaimed | `uv run pytest -q tests/test_stakes_usd.py` | passed, 3 tests, exit 0 |

The combined documentation/evidence gate also ran as `uv run pytest -q
tests/test_frozen_harness_bytes.py tests/test_readme_numbers.py
tests/test_flat_cost_theorem.py tests/test_stakes_usd.py
tests/test_decisions_index.py tests/test_plan_status.py tests/test_red_team.py`
and passed 42 tests with exit 0. A future failure requires narrowing the
corresponding claim or fixing the defect before the branch is presented as
validated.
