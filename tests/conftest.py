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


def pytest_collection_modifyitems(config, items):
    if sys.platform.startswith("linux"):
        return
    for item in items:
        module = LINUX_PROCFS_TESTS.get(item.nodeid)
        if module is not None:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"reads Linux /proc via {module}; Linux-only measurement driver"
                )
            )
