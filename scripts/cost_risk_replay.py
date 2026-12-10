"""Generate deterministic cost/risk replay evidence from stored completions.

No model inference, network access, paid API, label creation, or secret is
involved. The input is the committed H1 completions file; the output is a
post hoc sensitivity artifact and never edits the source run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lossbench.metrics.cost_risk_replay import build_cost_risk_replay
from lossbench.metrics.severity_construct import (
    CANONICAL_COMPLETIONS_SHA256,
    CANONICAL_SOURCE_ARTIFACT,
    canonical_tasks,
    file_sha256,
    read_completion_rows,
)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_cost_risk_markdown(document: dict) -> str:
    semantics = document["review_cost_semantics"]
    lines = [
        "# Cost/risk replay: finance-v1 seed 7",
        "",
        (
            "**Status: post hoc stored-completion sensitivity, zero inference. This is not "
            "a new measurement outcome and does not rewrite frozen finance-v1 losses.**"
        ),
        "",
        "## Review-cost semantics",
        "",
        f"- semantics id: `{semantics['id']}`",
        f"- serialized c_human YAML field: `{semantics['c_human_yaml_field']}`",
        f"- c_human meaning: {semantics['c_human_meaning']}",
        f"- false-positive rule: {semantics['false_positive_rule']}",
        f"- other-error rule: {semantics['other_errors_rule']}",
        f"- coverage rule: {semantics['coverage_rule']}",
        "",
        "## Stored-outcome replay",
        "",
        (
            "| arm | correct | false-positive reviews | other errors | CRITICAL errors | "
            "missing stated P(error) |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, row in document["models"].items():
        classes = row["outcome_classes"]
        lines.append(
            f"| `{arm}` | {classes['correct']} | {classes['false_positive_review']} | "
            f"{classes['other_error']} | {row['error_counts_by_severity']['CRITICAL']} | "
            f"{row['missing_stated_p_error_count']} |"
        )
    lines.extend(
        [
            "",
            "## False-positive review-cost sensitivity",
            "",
            (
                "Frozen finance-v1 loss is printed beside the sensitivity loss. The delta is "
                "sensitivity minus frozen; it is a cost-semantics comparison over identical "
                "stored outcomes, not a regrade."
            ),
            "",
            (
                "| arm | profile | c_human | frozen v1 loss | review-semantics loss | delta | "
                "FP review cost | other-error cost |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, row in document["models"].items():
        for profile, cell in row["profiles"].items():
            lines.append(
                f"| `{arm}` | `{profile}` | {_fmt(cell['c_human'])} | "
                f"{_fmt(cell['frozen_v1_loss'])} | {_fmt(cell['review_semantics_loss'])} | "
                f"{_fmt(cell['loss_delta_review_minus_frozen'])} | "
                f"{_fmt(cell['false_positive_review_cost'])} | {_fmt(cell['other_error_cost'])} |"
            )
    lines.extend(
        [
            "",
            "## Cost-included coverage curves",
            "",
            (
                "| arm | profile | minimum loss | review load at minimum | "
                "escalate-everything loss | interior-optimum control |"
            ),
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for arm, row in document["models"].items():
        for profile, cell in row["profiles"].items():
            curve = cell["coverage_curve"]
            if curve is None:
                lines.append(
                    f"| `{arm}` | `{profile}` | N/A | N/A | N/A | {cell['coverage_note']} |"
                )
                continue
            best = min(curve, key=lambda point: (point["loss"], point["review_load"]))
            everything = curve[0]
            interior = "yes" if 0.0 < best["review_load"] < 1.0 else "no"
            lines.append(
                f"| `{arm}` | `{profile}` | {_fmt(best['loss'])} | "
                f"{_fmt(best['review_load'])} | {_fmt(everything['loss'])} | {interior} |"
            )
    prov = document["provenance"]
    suite = document["suite"]
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- source artifact: `{document['source_artifact']}`",
            f"- completion rows: {prov['completion_rows']}",
            f"- completions SHA256: `{prov['completion_rows_sha256']}`",
            f"- regenerated task manifest SHA256: `{suite['task_manifest_sha256']}`",
            f"- task order SHA256: `{suite['task_order_sha256']}`",
            f"- source runconfig SHA256: `{prov['source_runconfig_sha256']}`",
            f"- module SHA256: `{prov['module_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def build_document(repo_root: Path) -> dict:
    source = repo_root / CANONICAL_SOURCE_ARTIFACT
    completions_path = source / "completions.jsonl"
    runconfig_path = source / "runconfig.json"
    completions_hash = file_sha256(completions_path)
    if completions_hash != CANONICAL_COMPLETIONS_SHA256:
        raise SystemExit(
            "canonical completions hash changed; refusing to build cost/risk evidence "
            f"from substituted rows ({completions_hash})"
        )
    module_path = repo_root / "src/lossbench/metrics/cost_risk_replay.py"
    return build_cost_risk_replay(
        canonical_tasks(),
        read_completion_rows(completions_path),
        completions_sha256=completions_hash,
        source_runconfig_sha256=file_sha256(runconfig_path),
        module_sha256=file_sha256(module_path),
    )


def write_outputs(document: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost_risk_replay.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "cost_risk_replay.md").write_text(render_cost_risk_markdown(document), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--out", type=Path, default=Path("derived-artifacts/cost-risk-replay-seed7")
    )
    parser.add_argument(
        "--check", action="store_true", help="verify committed outputs rebuild byte-exactly"
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    out = args.out if args.out.is_absolute() else repo_root / args.out
    document = build_document(repo_root)
    if args.check:
        expected_json = json.dumps(document, indent=2, sort_keys=True) + "\n"
        expected_md = render_cost_risk_markdown(document)
        ok = (
            (out / "cost_risk_replay.json").read_text(encoding="utf-8") == expected_json
            and (out / "cost_risk_replay.md").read_text(encoding="utf-8") == expected_md
        )
        print(f"{out}: {'reproduced' if ok else 'DIFFER'}")
        raise SystemExit(0 if ok else 1)
    write_outputs(document, out)
    print(f"cost/risk replay evidence written to {out}")


if __name__ == "__main__":
    main()
