"""Hash/file manifest for frozen real-inference artifact directories.

The manifest covers every regular file in a run directory except the manifest
itself and the binary runtime ledger files that ``.gitignore`` deliberately
keeps out of the committed evidence set. The self-exclusion is explicit: a
file cannot contain its own hash. In a git checkout the artifact gate uses the
``HEAD`` blob of the manifest as the external anchor for that fixed point;
outside git only internal consistency can be checked.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath

from lossbench.util.strict_json import strict_json_loads

MANIFEST_FILE = "artifact_manifest.json"
MANIFEST_SCHEMA = "lossbench.artifact-manifest.v1"
RUNTIME_LEDGER_FILES = frozenset({"workload.duckdb", "workload.duckdb.wal"})

COVERAGE_CONTRACT = {
    "covered": (
        "every regular file under the run directory except artifact_manifest.json, "
        "workload.duckdb and workload.duckdb.wal"
    ),
    "not_covered": [
        {
            "path": "artifact_manifest.json",
            "reason": (
                "a file cannot contain its own hash; in a git checkout the artifact "
                "gate compares this file byte-for-byte with HEAD, so the git tree is "
                "the trust anchor; outside a git checkout only internal consistency "
                "is checked"
            ),
        },
        {
            "path": "workload.duckdb",
            "reason": (
                "binary audit ledger is a runtime artifact excluded by .gitignore; "
                "its bytes are outside the committed manifest"
            ),
        },
        {
            "path": "workload.duckdb.wal",
            "reason": (
                "binary audit-ledger write-ahead log is a runtime artifact excluded "
                "by .gitignore; its bytes are outside the committed manifest"
            ),
        },
    ],
}

_TOP_LEVEL_KEYS = {"schema", "hash_algorithm", "coverage", "files"}
_ENTRY_KEYS = {"path", "sha256", "bytes"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _covered_files(run_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    """Return (covered regular files, excluded ledger paths, invalid paths)."""
    covered: list[Path] = []
    excluded: list[str] = []
    invalid: list[str] = []
    for path in sorted(run_dir.rglob("*")):
        rel = _relative(path, run_dir)
        if path.is_symlink() or (path.exists() and not (path.is_file() or path.is_dir())):
            invalid.append(rel)
            continue
        if not path.is_file():
            continue
        if rel == MANIFEST_FILE:
            continue
        if rel in RUNTIME_LEDGER_FILES:
            excluded.append(rel)
            continue
        covered.append(path)
    return covered, excluded, invalid


def build_manifest(run_dir: Path) -> dict:
    """Build the deterministic manifest for every covered file in ``run_dir``."""
    covered, _excluded, invalid = _covered_files(run_dir)
    if invalid:
        raise ValueError(f"run directory contains non-regular or symlink paths: {invalid}")
    return {
        "schema": MANIFEST_SCHEMA,
        "hash_algorithm": "sha256",
        "coverage": COVERAGE_CONTRACT,
        "files": [
            {
                "path": _relative(path, run_dir),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in covered
        ],
    }


def manifest_text(run_dir: Path) -> str:
    """Canonical serialization written for an artifact manifest."""
    return json.dumps(build_manifest(run_dir), indent=2) + "\n"


def write_manifest(run_dir: Path) -> Path:
    """Write ``artifact_manifest.json`` in ``run_dir`` and return its path."""
    path = run_dir / MANIFEST_FILE
    path.write_text(manifest_text(run_dir), encoding="utf-8")
    return path


def _safe_relative_path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts and value != "."


def _validate_document(doc: object, errors: list[str]) -> list[dict]:
    if not isinstance(doc, dict):
        errors.append("artifact manifest is not a JSON object")
        return []
    if set(doc) != _TOP_LEVEL_KEYS:
        errors.append(
            "artifact manifest top-level keys differ from schema/hash_algorithm/coverage/files"
        )
    if doc.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"artifact manifest schema is not {MANIFEST_SCHEMA}")
    if doc.get("hash_algorithm") != "sha256":
        errors.append("artifact manifest hash_algorithm is not sha256")
    if doc.get("coverage") != COVERAGE_CONTRACT:
        errors.append("artifact manifest coverage contract differs from the v1 contract")
    entries = doc.get("files")
    if not isinstance(entries, list):
        errors.append("artifact manifest files is not a list")
        return []
    valid_entries: list[dict] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            errors.append(f"artifact manifest entry {index} is not exactly path/sha256/bytes")
            continue
        rel = entry["path"]
        if not _safe_relative_path(rel):
            errors.append(f"artifact manifest entry {index} has an unsafe path: {rel!r}")
            continue
        if rel == MANIFEST_FILE or rel in RUNTIME_LEDGER_FILES:
            errors.append(f"artifact manifest entry {rel} names an excluded file")
            continue
        if rel in seen:
            errors.append(f"artifact manifest entry {rel} is duplicated")
            continue
        seen.add(rel)
        digest = entry["sha256"]
        size = entry["bytes"]
        if not isinstance(digest, str) or len(digest) != 64 or digest.lower() != digest or any(
            c not in "0123456789abcdef" for c in digest
        ):
            errors.append(f"artifact manifest entry {rel} has a malformed sha256")
            continue
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            errors.append(f"artifact manifest entry {rel} has a malformed byte count")
            continue
        valid_entries.append(entry)
    paths = [entry["path"] for entry in valid_entries]
    if paths != sorted(paths):
        errors.append("artifact manifest entries are not sorted by path")
    return valid_entries


def _head_manifest_error(
    run_dir: Path, git_repo: Path, errors: list[str], warnings: list[str]
) -> None:
    manifest_path = run_dir / MANIFEST_FILE
    try:
        rel = manifest_path.resolve().relative_to(git_repo.resolve()).as_posix()
    except ValueError:
        warnings.append("artifact is outside the repository; manifest HEAD anchor not checked")
        return
    inside = subprocess.run(
        ["git", "-C", str(git_repo), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
    )
    if inside.returncode != 0 or inside.stdout.strip() != b"true":
        warnings.append(
            "not a git worktree; manifest HEAD anchor not checked, internal consistency only"
        )
        return
    anchored = subprocess.run(
        ["git", "-C", str(git_repo), "cat-file", "blob", f"HEAD:{rel}"],
        capture_output=True,
    )
    if anchored.returncode != 0:
        errors.append(f"{MANIFEST_FILE} is not present at HEAD as {rel}")
        return
    if anchored.stdout != manifest_path.read_bytes():
        errors.append(f"{MANIFEST_FILE} differs from its HEAD bytes")


def verify_manifest(run_dir: Path, git_repo: Path | None = None) -> tuple[list[str], list[str]]:
    """Verify a run directory against its manifest.

    Returns ``(errors, warnings)``. Any error is a fail-closed verdict. Warnings
    make the two unavoidable coverage boundaries visible: excluded runtime
    ledger files, and the lack of a git HEAD anchor outside a checkout.
    """
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = run_dir / MANIFEST_FILE
    if not run_dir.is_dir():
        return [f"run directory {run_dir} does not exist"], warnings
    if not manifest_path.exists():
        return [f"real-inference artifact has no {MANIFEST_FILE}"], warnings
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return [f"{MANIFEST_FILE} is not a regular file"], warnings
    try:
        doc = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return [f"{MANIFEST_FILE} is not parseable UTF-8 JSON: {exc}"], warnings

    entries = _validate_document(doc, errors)
    expected = {entry["path"]: entry for entry in entries}
    covered, excluded, invalid = _covered_files(run_dir)
    actual = {_relative(path, run_dir): path for path in covered}
    for rel in invalid:
        errors.append(f"run directory contains a non-regular or symlink path: {rel}")
    for rel in excluded:
        warnings.append(f"{rel} is present but outside the committed manifest coverage")

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        errors.append(f"manifested files are missing: {missing}")
    if extra:
        errors.append(f"unmanifested files are present: {extra}")
    for rel in sorted(set(expected) & set(actual)):
        path = actual[rel]
        entry = expected[rel]
        size = path.stat().st_size
        if size != entry["bytes"]:
            errors.append(f"{rel} byte count differs: manifest {entry['bytes']}, actual {size}")
            continue
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            errors.append(f"{rel} sha256 differs from the manifest")

    if git_repo is not None and not errors:
        _head_manifest_error(run_dir, git_repo, errors, warnings)
    elif git_repo is None:
        warnings.append("no repository supplied; manifest HEAD anchor not checked")
    return errors, warnings


def verify_or_raise(run_dir: Path, git_repo: Path | None = None) -> None:
    """Raise ``ValueError`` when ``verify_manifest`` has any error."""
    errors, _warnings = verify_manifest(run_dir, git_repo=git_repo)
    if errors:
        raise ValueError("; ".join(errors))
