"""Collection-time platform gates.

Two tests measure live process CPU through Linux procfs. The code they test
is frozen measurement code (protocol_freeze.json harness_files; D038), so it
is not edited, and neither is the HSR test file, which is itself byte-frozen.
The tests are skipped, with a reason, on hosts without procfs. They run on Linux.
"""

from __future__ import annotations

import sys

import pytest
from _platform import LINUX_PROCFS_TESTS

FROZEN_EXPERIMENT_MODULES = {
    "tests/test_vnext_hidden_hsr_micro.py",
    "tests/test_vnext_hidden_pilot_v1.py",
    "tests/test_hsr_v13_terminal_power.py",
}


def pytest_collection_modifyitems(config, items):
    linux = sys.platform.startswith("linux")
    for item in items:
        if item.nodeid.split("::", 1)[0] in FROZEN_EXPERIMENT_MODULES:
            item.add_marker(pytest.mark.frozen_experiment)
        module = LINUX_PROCFS_TESTS.get(item.nodeid)
        if module is not None and not linux:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"reads Linux /proc via {module}; Linux-only measurement driver"
                )
            )
