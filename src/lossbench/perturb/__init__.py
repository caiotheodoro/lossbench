"""Pre-inference perturbation harness."""

from lossbench.perturb.invariance import InvarianceCase, audit_invariance, audit_task
from lossbench.perturb.manifest import manifest_sha256, transform_manifest
from lossbench.perturb.transforms import (
    PRESSURE_CLASSES,
    PerturbationError,
    PerturbedTask,
    perturb_suite,
    perturb_task,
)

__all__ = [
    "PRESSURE_CLASSES",
    "InvarianceCase",
    "PerturbedTask",
    "PerturbationError",
    "audit_invariance",
    "audit_task",
    "manifest_sha256",
    "perturb_suite",
    "perturb_task",
    "transform_manifest",
]
