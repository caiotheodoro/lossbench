"""Shared collection-time platform gates."""

from __future__ import annotations

#: Exact pytest nodeid -> Linux-only module the test exercises.
LINUX_PROCFS_TESTS = {
    "tests/test_vnext_hidden_hsr_micro.py::test_server_final_cpu_is_captured_before_reap": (
        "experiments/hsr_micro_v1/generate_hsr.py"
    ),
    "tests/test_vnext_hidden_pilot_v1.py::test_server_final_cpu_is_captured_before_reap": (
        "experiments/vnext_hidden_v1/generate_v1.py"
    ),
}
