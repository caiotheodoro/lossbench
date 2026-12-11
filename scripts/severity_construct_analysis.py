"""Generate the deterministic severity-construct sensitivity artifact.

No model inference, network access, paid API or secret is involved. The input
is the committed H1 completions file; outcomes are parsed and verified again
from those stored rows. The output is stable byte-for-byte for stable inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lossbench.metrics.severity_construct import (
    CANONICAL_ARM_A,
    CANONICAL_ARM_B,
    CANONICAL_COMPLETIONS_SHA256,
    CANONICAL_SOURCE_ARTIFACT,
    EXPOSURE_ALIGNED_SENSITIVITY,
    FROZEN_V1_SEVERITY,
    analyze_stored_completions,
    canonical_tasks,
    file_sha256,
    read_completion_rows,
)
from lossbench.util.strict_json import strict_json_loads


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _ci(values: list[float]) -> str:
    return f"[{_fmt(values[0])}, {_fmt(values[1])}]"


def render_construct_markdown(document: dict) -> str:
    """Render the evidence document without hand-entered measurements."""
    mismatch = document["settlement_mismatch"]
    pair = document["pair_sensitivity"]
    arm_a = pair["arm_a"]
    arm_b = pair["arm_b"]
    frozen_h1 = document["frozen_h1"]
    lines = [
        "# Severity-construct sensitivity: finance-v1 seed 7",
        "",
        "**Status: post hoc construct fragility evidence, not confirmatory H1 evidence.**",
        "",
        "The frozen H1 verdict is "
        f"`{frozen_h1['verdict']}` ({frozen_h1['verdict_reason']}). It remains conditional on "
        "finance-v1 loss using the stored `task.severity` labels. The exposure-aligned cells "
        "below are a sensitivity analysis over the same stored completions; they are not new "
        "generations, not a new H1 verdict, and not evidence that H1 is true.",
        "",
        "## Exact severity semantics",
        "",
        f"- `task.severity`: {document['severity_semantics']['task.severity']}",
        f"- computed `exposure_class`: {document['severity_semantics']['computed_exposure_class']}",
        f"- cost multipliers: {document['severity_semantics']['cost_multipliers']}",
        f"- frozen cell: {document['severity_semantics'][FROZEN_V1_SEVERITY]}",
        f"- sensitivity cell: {document['severity_semantics'][EXPOSURE_ALIGNED_SENSITIVITY]}",
        f"- retroactive uniqueness: {document['severity_semantics']['retroactive_uniqueness']}",
        "",
        "## Settlement label/exposure mismatch",
        "",
        f"Settlement tasks: {mismatch['n_tasks']}. Strict scalar mismatches: "
        f"{mismatch['strict_scalar_mismatch_count']} "
        f"({_fmt(mismatch['strict_scalar_mismatch_share'])}). Review-threshold-crossing "
        f"mismatches: {mismatch['review_threshold_crossing_mismatch_count']} "
        f"({_fmt(mismatch['review_threshold_crossing_mismatch_share'])}).",
        "",
        mismatch["review_threshold_definition"],
        "",
        (
            "| signal | task.severity | computed exposure | count | strict mismatch | "
            "crosses HIGH-review threshold |"
        ),
        "|---|---|---|---:|---|---|",
    ]
    for row in mismatch["rows"]:
        lines.append(
            "| {signal} | {sev} | {exp} | {count} | {strict} | {cross} |".format(
                signal=row["signal"],
                sev=row["task_severity"],
                exp=row["computed_exposure_class"],
                count=row["count"],
                strict="yes" if row["strict_scalar_mismatch"] else "no",
                cross="yes" if row["crosses_high_review_threshold"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "## Stored-completion pair sensitivity beside frozen H1",
            "",
            "Difference columns are "
            f"`{arm_a}` minus `{arm_b}`. Positive error-rate difference means the "
            "first arm errs more often. Positive loss difference means the first arm is "
            "higher-loss. The same resample index matrix is reused in every cell.",
            "",
            (
                "| severity semantics | cost profile | first-arm loss | second-arm loss | "
                "loss difference | loss 95% CI | error-rate difference | error-rate 95% CI | "
                "rank-disagreement share |"
            ),
            "|---|---|---:|---:|---:|---|---:|---|---:|",
        ]
    )
    labels = {
        FROZEN_V1_SEVERITY: "frozen `task.severity`",
        EXPOSURE_ALIGNED_SENSITIVITY: "post hoc exposure-aligned",
    }
    for semantics in (FROZEN_V1_SEVERITY, EXPOSURE_ALIGNED_SENSITIVITY):
        for profile, cell in pair["semantics"][semantics].items():
            lines.append(
                (
                    "| {label} | {profile} | {la} | {lb} | {diff} | {lci} | "
                    "{ediff} | {eci} | {rank} |"
                ).format(
                    label=labels[semantics],
                    profile=profile,
                    la=_fmt(cell["arm_a_loss"]),
                    lb=_fmt(cell["arm_b_loss"]),
                    diff=_fmt(cell["loss_diff"]),
                    lci=_ci(cell["loss_diff_ci"]),
                    ediff=_fmt(cell["error_rate_diff"]),
                    eci=_ci(cell["error_rate_diff_ci"]),
                    rank=_fmt(cell["rank_disagreement_share"]),
                )
            )
    prov = document["provenance"]
    lines.extend(
        [
            "",
            "## Provenance and interpretation",
            "",
            f"- source artifact: `{document['source_artifact']}`",
            (
                f"- suite seed: {prov['suite_seed']}; tasks: {prov['n_tasks']}; "
                f"completion rows: {prov['completion_rows']}"
            ),
            f"- completions SHA256: `{prov['completion_rows_sha256']}`",
            f"- regenerated task manifest SHA256: `{prov['task_manifest_sha256']}`",
            f"- task order SHA256: `{prov['task_order_sha256']}`",
            (
                f"- bootstrap: {prov['n_resamples']} resamples, seed "
                f"{prov['bootstrap_seed']}, domain-stratified paired tasks"
            ),
            f"- source runconfig SHA256: `{prov['source_runconfig_sha256']}`",
            f"- source intervals SHA256: `{prov['source_intervals_sha256']}`",
            "",
            document["interpretation"]["construct_fragility"] + ".",
            "",
            document["interpretation"]["not_h1_support"] + ".",
            "",
        ]
    )
    return "\n".join(lines)


def build_document(repo_root: Path) -> dict:
    source = repo_root / CANONICAL_SOURCE_ARTIFACT
    completions_path = source / "completions.jsonl"
    runconfig_path = source / "runconfig.json"
    intervals_path = source / "intervals.json"
    completions_hash = file_sha256(completions_path)
    if completions_hash != CANONICAL_COMPLETIONS_SHA256:
        raise SystemExit(
            "canonical completions hash changed; refusing to build severity evidence "
            f"from substituted rows ({completions_hash})"
        )
    intervals = strict_json_loads(intervals_path.read_text())
    h1_pairs = intervals["h1"]["pairs"]
    pair = next(
        (
            row
            for row in h1_pairs
            if row["arm_a"] == CANONICAL_ARM_A and row["arm_b"] == CANONICAL_ARM_B
        ),
        None,
    )
    if pair is None:
        raise SystemExit("canonical H1 pair is absent from intervals.json")
    module_path = repo_root / "src/lossbench/metrics/severity_construct.py"
    rows = read_completion_rows(completions_path)
    return analyze_stored_completions(
        canonical_tasks(),
        rows,
        completions_sha256=completions_hash,
        source_runconfig_sha256=file_sha256(runconfig_path),
        source_intervals_sha256=file_sha256(intervals_path),
        frozen_h1_verdict=pair["verdict"],
        frozen_h1_verdict_reason=pair["verdict_reason"],
        module_sha256=file_sha256(module_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--out", type=Path, default=Path("derived-artifacts/severity-construct-seed7")
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    out = args.out if args.out.is_absolute() else repo_root / args.out
    document = build_document(repo_root)
    out.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    markdown = render_construct_markdown(document)
    (out / "severity_construct.json").write_text(json_text)
    (out / "severity_construct.md").write_text(markdown)
    print(f"severity construct evidence written to {out}")
    print(
        "review-threshold mismatches "
        f"{document['settlement_mismatch']['review_threshold_crossing_mismatch_count']}/"
        f"{document['settlement_mismatch']['n_tasks']}; strict scalar mismatches "
        f"{document['settlement_mismatch']['strict_scalar_mismatch_count']}/"
        f"{document['settlement_mismatch']['n_tasks']}"
    )
    aligned = document["pair_sensitivity"]["semantics"][EXPOSURE_ALIGNED_SENSITIVITY]
    print(
        "exposure-aligned loss differences "
        + ", ".join(f"{profile}: {cell['loss_diff']:.4f}" for profile, cell in aligned.items())
        + " (post hoc sensitivity, not H1 support)"
    )


if __name__ == "__main__":
    main()
