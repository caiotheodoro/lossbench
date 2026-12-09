import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
FREEZE = (
    REPO
    / "experiments/hsr_micro_v1/results"
    / "model_hsr_micro_v1_qwen15_r45_corrective/protocol_freeze.json"
)
REGISTRY = REPO / "docs/post-freeze-divergences.json"
DECISIONS = REPO / "docs/DECISIONS.md"

REGISTRY_SCHEMA = "lossbench.post-freeze-divergence-registry.v1"
REGISTRY_TOP_KEYS = frozenset({"schema_version", "divergences"})
ENTRY_KEYS = frozenset(
    {
        "path",
        "frozen_sha256",
        "current_sha256",
        "decision",
        "decision_date",
        "merged_pr",
        "rationale",
        "affected_measurement_status",
    }
)
MEASUREMENT_STATUSES = frozenset(
    {
        "no_measurement_executed_under_divergence",
        "post_hoc_deviation",
        "invalidates_affected_measurement",
    }
)
SHA256_RE = re.compile(r"[0-9a-f]{64}")
DECISION_RE = re.compile(r"D[0-9]+")
DECISION_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _load_json_without_duplicate_keys(path: Path) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates
    )


def validate_frozen_closure(
    repo: Path,
    freeze_path: Path,
    registry_path: Path,
    decisions_text: str,
) -> list[str]:
    """Return every frozen-closure governance failure; an empty list passes.

    Exact frozen bytes need no declaration. A byte drift is acceptable only as
    an active entry in the decision-bound registry, with the exact frozen and
    current hashes bound to an existing dated decision. Missing files are never
    declarable divergences: deletion of a frozen closure file always fails.
    """
    problems: list[str] = []
    try:
        freeze_doc = _load_json_without_duplicate_keys(freeze_path)
    except (OSError, ValueError) as exc:
        return [f"cannot read frozen protocol closure: {exc}"]
    if not isinstance(freeze_doc, dict) or not isinstance(
        freeze_doc.get("harness_files"), dict
    ):
        return ["frozen protocol closure has no object-valued harness_files"]
    harness_files = freeze_doc["harness_files"]

    expected_hashes: dict[str, str] = {}
    actual_hashes: dict[str, str] = {}
    missing_files: set[str] = set()
    for relative, record in harness_files.items():
        if not isinstance(relative, str) or not isinstance(record, dict):
            problems.append("frozen closure contains a malformed path or record")
            continue
        expected = record.get("sha256")
        if not _valid_sha256(expected):
            problems.append(f"{relative}: frozen closure record has a malformed sha256")
            continue
        expected_hashes[relative] = expected
        target = repo / relative
        if not target.is_file():
            missing_files.add(relative)
        else:
            actual_hashes[relative] = _sha256(target.read_bytes())

    entries: list[Any] = []
    if not registry_path.is_file():
        problems.append(f"missing post-freeze divergence registry: {registry_path}")
    else:
        try:
            registry_doc = _load_json_without_duplicate_keys(registry_path)
        except (OSError, ValueError) as exc:
            problems.append(f"cannot parse post-freeze divergence registry: {exc}")
        else:
            if not isinstance(registry_doc, dict):
                problems.append("post-freeze divergence registry is not an object")
            else:
                if set(registry_doc) != REGISTRY_TOP_KEYS:
                    problems.append(
                        "post-freeze divergence registry must contain exactly "
                        "schema_version and divergences"
                    )
                if registry_doc.get("schema_version") != REGISTRY_SCHEMA:
                    problems.append("post-freeze divergence registry schema_version is wrong")
                raw_entries = registry_doc.get("divergences")
                if not isinstance(raw_entries, list):
                    problems.append("post-freeze divergence registry divergences is not a list")
                else:
                    entries = raw_entries

    declarations: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        label = f"divergence[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{label}: entry is not an object")
            continue
        keys = set(entry)
        if keys != ENTRY_KEYS:
            missing = sorted(ENTRY_KEYS - keys)
            extra = sorted(keys - ENTRY_KEYS)
            problems.append(f"{label}: wrong keys; missing={missing} extra={extra}")
        relative = entry.get("path")
        if not isinstance(relative, str) or relative not in expected_hashes:
            problems.append(f"{label}: path is absent from the frozen closure")
        elif relative in declarations:
            problems.append(f"{label}: duplicate declaration for {relative}")
        else:
            declarations[relative] = entry

        for hash_key in ("frozen_sha256", "current_sha256"):
            if not _valid_sha256(entry.get(hash_key)):
                problems.append(f"{label}: {hash_key} is not a lowercase sha256 hex digest")
        if (
            isinstance(relative, str)
            and relative in expected_hashes
            and _valid_sha256(entry.get("frozen_sha256"))
            and entry["frozen_sha256"] != expected_hashes[relative]
        ):
            problems.append(f"{label}: frozen_sha256 does not match the freeze record")
        if (
            isinstance(relative, str)
            and relative in actual_hashes
            and _valid_sha256(entry.get("current_sha256"))
            and entry["current_sha256"] != actual_hashes[relative]
        ):
            problems.append(f"{label}: current_sha256 does not match the working tree bytes")

        decision = entry.get("decision")
        decision_date = entry.get("decision_date")
        decision_ok = isinstance(decision, str) and DECISION_RE.fullmatch(decision)
        if not decision_ok:
            problems.append(f"{label}: decision is not a decision id like D043")
        date_ok = isinstance(decision_date, str) and DECISION_DATE_RE.fullmatch(decision_date)
        if date_ok:
            try:
                date.fromisoformat(decision_date)
            except ValueError:
                date_ok = False
        if not date_ok:
            problems.append(f"{label}: decision_date is not an ISO calendar date")
        if decision_ok and date_ok:
            heading = rf"^## {re.escape(str(decision))} \({decision_date}\):"
            if re.search(heading, decisions_text, flags=re.MULTILINE) is None:
                problems.append(f"{label}: decision heading is absent from docs/DECISIONS.md")
        if type(entry.get("merged_pr")) is not int or entry.get("merged_pr", 0) <= 0:
            problems.append(f"{label}: merged_pr is not a positive integer")
        if not isinstance(entry.get("rationale"), str) or len(entry["rationale"].strip()) < 20:
            problems.append(f"{label}: rationale is absent or too short to audit")
        if entry.get("affected_measurement_status") not in MEASUREMENT_STATUSES:
            problems.append(f"{label}: unknown affected_measurement_status")

    for relative, expected in sorted(expected_hashes.items()):
        actual = actual_hashes.get(relative)
        if relative in missing_files or actual is None:
            problems.append(f"missing frozen closure file: {relative}")
            continue
        declared = declarations.get(relative)
        if actual == expected:
            if declared is not None:
                problems.append(
                    f"stale active divergence declaration for exact frozen bytes: {relative}"
                )
        elif declared is None:
            problems.append(f"undeclared frozen-closure drift: {relative}")
    return problems


def test_hsr_r45_frozen_closure_matches_or_is_explicitly_decision_bound():
    problems = validate_frozen_closure(
        REPO,
        FREEZE,
        REGISTRY,
        DECISIONS.read_text(encoding="utf-8"),
    )
    assert problems == [], "frozen harness governance failed: " + "; ".join(problems)


def _write_fixture(
    tmp_path: Path,
    *,
    frozen: bytes,
    current: bytes | None,
) -> tuple[Path, Path, Path, str]:
    repo = tmp_path / "repo"
    relative = "src/lossbench/eval/harness.py"
    target = repo / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(frozen if current is None else current)
    freeze_path = repo / "freeze.json"
    freeze_path.write_text(
        json.dumps({"harness_files": {relative: {"sha256": _sha256(frozen)}}}),
        encoding="utf-8",
    )
    registry_path = repo / "registry.json"
    return repo, freeze_path, registry_path, relative


def _write_registry(registry_path: Path, entries: list[dict[str, Any]]) -> None:
    registry_path.write_text(
        json.dumps({"schema_version": REGISTRY_SCHEMA, "divergences": entries}),
        encoding="utf-8",
    )


def _valid_entry(frozen: bytes, current: bytes, relative: str) -> dict[str, Any]:
    return {
        "path": relative,
        "frozen_sha256": _sha256(frozen),
        "current_sha256": _sha256(current),
        "decision": "D999",
        "decision_date": "2026-12-09",
        "merged_pr": 54,
        "rationale": "A dated decision records exactly why this divergence exists.",
        "affected_measurement_status": "post_hoc_deviation",
    }


def test_undeclared_drift_fails_closed(tmp_path: Path):
    frozen = b"frozen bytes"
    current = b"drifted bytes"
    repo, freeze, registry, _relative = _write_fixture(
        tmp_path, frozen=frozen, current=current
    )
    _write_registry(registry, [])

    problems = validate_frozen_closure(repo, freeze, registry, "")

    assert any("undeclared frozen-closure drift" in problem for problem in problems)


def test_exact_decision_bound_declaration_is_the_only_accepted_drift(tmp_path: Path):
    frozen = b"frozen bytes"
    current = b"declared drifted bytes"
    repo, freeze, registry, relative = _write_fixture(
        tmp_path, frozen=frozen, current=current
    )
    _write_registry(registry, [_valid_entry(frozen, current, relative)])
    decisions = "## D999 (2026-12-09): declared test divergence\n"

    assert validate_frozen_closure(repo, freeze, registry, decisions) == []


def test_wrong_current_hash_in_declaration_fails(tmp_path: Path):
    frozen = b"frozen bytes"
    current = b"declared drifted bytes"
    repo, freeze, registry, relative = _write_fixture(
        tmp_path, frozen=frozen, current=current
    )
    entry = _valid_entry(frozen, current, relative)
    entry["current_sha256"] = "0" * 64
    _write_registry(registry, [entry])
    decisions = "## D999 (2026-12-09): declared test divergence\n"

    problems = validate_frozen_closure(repo, freeze, registry, decisions)

    assert any("current_sha256 does not match" in problem for problem in problems)


def test_wrong_frozen_hash_in_declaration_fails(tmp_path: Path):
    frozen = b"frozen bytes"
    current = b"declared drifted bytes"
    repo, freeze, registry, relative = _write_fixture(
        tmp_path, frozen=frozen, current=current
    )
    entry = _valid_entry(frozen, current, relative)
    entry["frozen_sha256"] = "0" * 64
    _write_registry(registry, [entry])
    decisions = "## D999 (2026-12-09): declared test divergence\n"

    problems = validate_frozen_closure(repo, freeze, registry, decisions)

    assert any("frozen_sha256 does not match" in problem for problem in problems)


def test_wrong_decision_metadata_fails(tmp_path: Path):
    frozen = b"frozen bytes"
    current = b"declared drifted bytes"
    repo, freeze, registry, relative = _write_fixture(
        tmp_path, frozen=frozen, current=current
    )
    entry = _valid_entry(frozen, current, relative)
    entry["decision"] = "D998"
    entry["merged_pr"] = 0
    entry["affected_measurement_status"] = "probably_fine"
    _write_registry(registry, [entry])
    decisions = "## D999 (2026-12-09): declared test divergence\n"

    problems = validate_frozen_closure(repo, freeze, registry, decisions)

    assert any("decision heading is absent" in problem for problem in problems)
    assert any("merged_pr is not a positive integer" in problem for problem in problems)
    assert any("unknown affected_measurement_status" in problem for problem in problems)


def test_duplicate_registry_keys_are_malformed_metadata(tmp_path: Path):
    frozen = b"frozen bytes"
    repo, freeze, registry, _relative = _write_fixture(tmp_path, frozen=frozen, current=None)
    registry.write_text(
        '{"schema_version":"lossbench.post-freeze-divergence-registry.v1",'
        '"divergences":[],"divergences":[]}',
        encoding="utf-8",
    )

    problems = validate_frozen_closure(repo, freeze, registry, "")

    assert any("duplicate JSON key" in problem for problem in problems)


def test_exact_frozen_bytes_cannot_carry_a_stale_declaration(tmp_path: Path):
    frozen = b"frozen bytes"
    repo, freeze, registry, relative = _write_fixture(tmp_path, frozen=frozen, current=None)
    _write_registry(registry, [_valid_entry(frozen, frozen, relative)])
    decisions = "## D999 (2026-12-09): declared test divergence\n"

    problems = validate_frozen_closure(repo, freeze, registry, decisions)

    assert any("stale active divergence declaration" in problem for problem in problems)
