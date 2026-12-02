"""Effort instrumentation: what a stage cost, as observed on this machine.

Every figure is read from the operating system for THIS process (and its
finished children), not estimated. Wall-clock on a shared machine is
inflated by other tenants; CPU-seconds are the comparable unit, and the
load average at stage start is recorded so a reader can tell the two apart.
"""

from __future__ import annotations

import os
import platform
import resource
import shutil
import sys
import time
from contextlib import contextmanager


def _cpu_seconds() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + kids.ru_utime + kids.ru_stime


def peak_rss_mb() -> float:
    """Peak resident set size of this process so far, in MiB (Linux: KiB units)."""
    scale = 1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)


class EffortLog:
    """Collects one row per stage: wall seconds, CPU seconds, peak RSS."""

    def __init__(self) -> None:
        self.stages: list[dict] = []
        self._t0 = time.perf_counter()
        self._cpu0 = _cpu_seconds()

    @contextmanager
    def stage(self, name: str, **extra):
        wall0, cpu0 = time.perf_counter(), _cpu_seconds()
        load = os.getloadavg()[0]
        try:
            yield
        finally:
            self.stages.append(
                {
                    "stage": name,
                    "wall_s": round(time.perf_counter() - wall0, 3),
                    "cpu_s": round(_cpu_seconds() - cpu0, 3),
                    "peak_rss_mb_so_far": peak_rss_mb(),
                    "loadavg_1m_at_start": round(load, 2),
                    **extra,
                }
            )

    def summary(self) -> dict:
        return {
            "provenance": "observed (OS counters for this process); nothing here is estimated",
            "total_wall_s": round(time.perf_counter() - self._t0, 3),
            "total_cpu_s": round(_cpu_seconds() - self._cpu0, 3),
            "peak_rss_mb": peak_rss_mb(),
            "cpu_count": os.cpu_count(),
            "gpu": (
                "nvidia-smi found on PATH (not used: scikit-learn is CPU-only)"
                if shutil.which("nvidia-smi")
                else "none (nvidia-smi not on PATH); not used"
            ),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "model_calls": 0,
            "network_calls": 0,
            "external_cost_usd": 0.0,
            "labels_purchased": 0,
            "command": " ".join(sys.argv),
            "stages": self.stages,
        }
