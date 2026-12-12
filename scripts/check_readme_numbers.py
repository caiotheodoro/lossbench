"""Check that quantitative README literals are artifact-bound or explicitly declared.

The scanner is deliberately limited to quantitative prose. It excludes fenced
code, HTML presentation/badge lines, inline code identifiers, ordered-list
enumeration markers, and the generated results table (which has a separate
byte-exact generation test). Numeric prose outside those regions must be
covered by docs/readme-number-bindings.json.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

from lossbench.util.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
BINDINGS = ROOT / "docs" / "readme-number-bindings.json"
NUMBER_RE = re.compile(
    r"(?<![\w])(?:\d{4}-\d{2}-\d{2}|\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+(?:\.\d+)?%?|[A-Za-z][\w.-]*\d[\w.-]*|\d[\w.-]*)"
)


def numeric_value(text: str) -> float:
    return float(text.rstrip("%").replace(",", ""))


def pointer_get(doc: Any, pointer: str) -> Any:
    cur = doc
    if pointer == "":
        return cur
    for raw in pointer.lstrip("/").split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def prose_occurrences(readme: Path = README) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    in_fence = False
    in_generated_table = False
    for line_number, raw in enumerate(readme.read_text(encoding="utf-8").splitlines(), 1):
        if raw.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if raw.startswith("| Arm | Calls a model |"):
            in_generated_table = True
            continue
        if in_generated_table:
            if raw.startswith("|"):
                continue
            in_generated_table = False
        # HTML markup and attributes are presentation; visible text inside a
        # simple HTML paragraph/heading is still prose and remains scannable.
        scan_source = re.sub(r"<[^>]+>", " ", raw) if raw.lstrip().startswith("<") else raw
        without_inline_code = re.sub(r"`[^`]*`", "", scan_source)
        # Remove only the ordered-list marker. The rest of the line is prose:
        # a measurement must not become invisible merely because it is itemized.
        without_list_marker = re.sub(r"^\s*\d+\.\s+", " ", without_inline_code)
        for match in NUMBER_RE.finditer(without_list_marker):
            token = match.group(0).rstrip(".-")
            occurrences.append(
                {
                    "line": line_number,
                    "number": token,
                    "raw_line": raw,
                    "text_line": without_list_marker,
                }
            )
    return occurrences


def load_bindings(path: Path = BINDINGS) -> dict[str, Any]:
    doc = strict_json_loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != "readme-number-bindings-v1":
        raise AssertionError("readme-number bindings schema must be readme-number-bindings-v1")
    required_exclusions = {
        "generated_results_table",
        "fenced_code",
        "inline_code_identifiers",
        "html_presentation",
        "ordered_list_markers",
    }
    exclusions = {
        item.get("class"): item.get("declaration", "") for item in doc.get("excluded_classes", [])
    }
    missing = required_exclusions - set(exclusions)
    if missing or any(len(text) < 30 for text in exclusions.values()):
        raise AssertionError(f"readme-number exclusions missing or undeclared: {sorted(missing)}")
    return doc


def _matches(entry: dict[str, Any], occurrence: dict[str, Any]) -> bool:
    return entry["number"] == occurrence["number"] and entry["context"] in occurrence["raw_line"]


def check() -> list[str]:
    errors: list[str] = []
    occurrences = prose_occurrences()
    bindings = load_bindings()
    entries = list(bindings.get("artifact_bindings", [])) + list(
        bindings.get("declared_numbers", [])
    )
    if not entries:
        errors.append("readme-number bindings are empty")
        return errors

    declared_patterns = bindings.get("declared_identifier_patterns", [])
    compiled_patterns = [(re.compile(item["pattern"]), item) for item in declared_patterns]
    covered: set[int] = set()
    pattern_used: set[int] = set()
    for occurrence in occurrences:
        matching = [i for i, entry in enumerate(entries) if _matches(entry, occurrence)]
        pattern_matching = [
            i
            for i, (pattern, item) in enumerate(compiled_patterns)
            if pattern.fullmatch(occurrence["number"])
        ]
        if not matching and not pattern_matching:
            errors.append(
                f"README.md:{occurrence['line']}: unbound numeric literal or undeclared identifier "
                f"{occurrence['number']!r}: {occurrence['raw_line'].strip()}"
            )
        covered.update(matching)
        pattern_used.update(pattern_matching)

    for index, item in enumerate(declared_patterns):
        if index not in pattern_used:
            errors.append(f"stale declared identifier pattern {index}: {item.get('pattern')}")
        if len(item.get("declaration", "")) < 20:
            errors.append(f"declared identifier pattern {index} lacks a substantive declaration")

    for index, entry in enumerate(entries):
        for key in ("number", "context", "path"):
            if key not in entry:
                errors.append(f"binding {index} missing {key}")
        if index not in covered:
            errors.append(f"stale binding {index}: {entry.get('number')} / {entry.get('context')}")
            continue
        path = ROOT / entry["path"]
        if not path.exists():
            errors.append(f"binding {index} names missing path {entry['path']}")

    for index, entry in enumerate(bindings.get("artifact_bindings", [])):
        path = ROOT / entry["path"]
        if not path.exists():
            continue
        try:
            artifact = strict_json_loads(path.read_text(encoding="utf-8"))
            if "json_key_count_pointer" in entry:
                observed = len(pointer_get(artifact, entry["json_key_count_pointer"]))
            else:
                observed = pointer_get(artifact, entry["json_pointer"])
        except Exception as exc:  # noqa: BLE001 - report every binding failure uniformly
            errors.append(
                f"binding {index} cannot read {entry['path']}:"
                f"{entry.get('json_pointer')}: {exc}"
            )
            continue
        if not isinstance(observed, (int, float)) or isinstance(observed, bool):
            errors.append(f"binding {index} pointer is not numeric: {observed!r}")
            continue
        expected = numeric_value(entry["number"])
        places = entry.get("rounded_decimals")
        if places is None:
            ok = math.isclose(float(observed), expected, rel_tol=1e-12, abs_tol=1e-12)
        else:
            ok = math.isclose(
                round(float(observed), int(places)), expected, rel_tol=1e-12, abs_tol=1e-12
            )
        if not ok:
            errors.append(
                f"binding {index} mismatch: README {entry['number']} vs "
                f"{entry['path']}:{entry['json_pointer']}={observed!r}"
            )

    declared_start = len(bindings.get("artifact_bindings", []))
    for index, entry in enumerate(bindings.get("declared_numbers", []), start=declared_start):
        declaration = entry.get("declaration", "")
        declaration_kind = any(
            word in declaration for word in ("not a measured result", "unit", "label", "metadata")
        )
        if len(declaration) < 20 or not declaration_kind:
            errors.append(f"declared binding {index} lacks a substantive declaration")
    return errors


def main() -> int:
    errors = check()
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("README numeric literals are artifact-bound or explicitly declared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
