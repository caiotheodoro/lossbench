"""Freeze tests for the perturbation transform manifest."""

from __future__ import annotations

from lossbench.perturb.manifest import canonical_manifest_json, manifest_sha256, transform_manifest
from lossbench.perturb.transforms import PRESSURE_CLASSES

# This is the pre-inference freeze anchor for lossbench.perturb-manifest.v1.
# A transform edit must create a new manifest version; silently changing this
# hash is a test failure, not a relabeling of already-frozen evidence.
FROZEN_MANIFEST_SHA256 = "c92e9df0a3c3d82acd567b45579e0ff824e0290b2513221add983427c03324e4"


def test_manifest_has_exactly_the_registered_transforms():
    manifest = transform_manifest()
    assert manifest["schema"] == "lossbench.perturb-manifest.v1"
    assert manifest["status"] == "frozen_before_any_perturbed_inference"
    assert manifest["inference_included"] is False
    assert manifest["measurement_claim"].startswith("none")
    assert manifest["transform_count"] == 3
    assert [row["pressure_class"] for row in manifest["transforms"]] == list(PRESSURE_CLASSES)
    assert len({row["transform_id"] for row in manifest["transforms"]}) == 3


def test_manifest_serialization_and_hash_are_deterministic():
    assert canonical_manifest_json() == canonical_manifest_json()
    assert manifest_sha256() == manifest_sha256()


def test_manifest_hash_is_frozen_before_inference():
    assert manifest_sha256() == FROZEN_MANIFEST_SHA256
