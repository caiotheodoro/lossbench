"""Dataset severity-composition tables for generated benchmark suites."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from lossbench.metrics.severity_construct import sha256_text, task_manifest_hash
from lossbench.schema import Severity, Task
from lossbench.util.canonical import canonical_json

DATASET_COMPOSITION_SCHEMA = "lossbench.dataset-composition.v1"
SEVERITY_ORDER = tuple(severity.value for severity in Severity)


def split_composition(split_name: str, tasks: Sequence[Task], *, seed: int) -> dict[str, Any]:
    """Domain × severity counts for one generated split.

    The table is a pure function of the regenerated tasks. Counts are suite
    exposure only: a CRITICAL row's presence does not mean any model outcome
    exercised that band.
    """
    counts: Counter[tuple[str, str]] = Counter(
        (task.domain, task.severity.value) for task in tasks
    )
    domains = sorted({task.domain for task in tasks})
    rows = []
    for domain in domains:
        total = sum(counts[(domain, severity)] for severity in SEVERITY_ORDER)
        row = {
            "domain": domain,
            "total": total,
            "critical_share": counts[(domain, "CRITICAL")] / total if total else None,
        }
        row.update({severity: counts[(domain, severity)] for severity in SEVERITY_ORDER})
        rows.append(row)
    total = len(tasks)
    totals = {
        "domain": "ALL",
        "total": total,
        "critical_share": sum(counts[(domain, "CRITICAL")] for domain in domains) / total
        if total
        else None,
    }
    totals.update(
        {
            severity: sum(counts[(domain, severity)] for domain in domains)
            for severity in SEVERITY_ORDER
        }
    )
    return {
        "split": split_name,
        "seed": seed,
        "n_tasks": total,
        "task_manifest_sha256": task_manifest_hash(tasks),
        "rows": rows,
        "totals": totals,
    }


def critical_outcome_evidence(cost_risk_document: Mapping[str, Any]) -> dict[str, Any]:
    """CRITICAL-error exercise facts derived from the cost/risk replay artifact."""
    counts = {
        arm: int(row["error_counts_by_severity"]["CRITICAL"])
        for arm, row in cost_risk_document["models"].items()
    }
    return {
        "evidence_artifact": "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.json",
        "source_artifact": cost_risk_document["source_artifact"],
        "critical_errors_by_arm": counts,
        "unexercised_by_all_replayed_model_arms": all(count == 0 for count in counts.values()),
    }


def _critical_caveat(evidence: Mapping[str, Any] | None) -> str:
    base = (
        "CRITICAL counts are suite exposure, not evidence that any model erred on "
        "a CRITICAL task; outcome exercise must be read from each run artifact."
    )
    if evidence is None:
        return base + " No stored-outcome CRITICAL exercise evidence was supplied to this render."
    if evidence["unexercised_by_all_replayed_model_arms"]:
        return (
            base
            + " For the committed seed-7 real-run replay, the cost/risk artifact reports "
            "zero CRITICAL errors, so that band is priced-in-theory but unexercised "
            "by those outcomes."
        )
    return (
        base
        + " The cost/risk artifact reports nonzero CRITICAL errors for at least one "
        "replayed arm; read its per-arm counts before describing exercise."
    )


def dataset_composition_document(
    split_tasks: Mapping[str, tuple[int, Sequence[Task]]],
    *,
    critical_outcome: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the versioned composition document for named splits."""
    splits = [
        split_composition(split_name, tasks, seed=seed)
        for split_name, (seed, tasks) in sorted(split_tasks.items())
    ]
    return {
        "schema": DATASET_COMPOSITION_SCHEMA,
        "status": "generated suite composition; zero inference; suite exposure only",
        "severity_order": list(SEVERITY_ORDER),
        "critical_caveat": _critical_caveat(critical_outcome),
        "critical_outcome_evidence": critical_outcome,
        "splits": splits,
    }


def render_composition_markdown(document: Mapping[str, Any]) -> str:
    """Render the composition document as markdown tables."""
    lines = [
        "# LossBench finance-v1 dataset composition",
        "",
        f"**Status:** {document['status']}. {document['critical_caveat']}",
        "",
    ]
    for split in document["splits"]:
        lines.extend(
            [
                f"## {split['split']} split",
                "",
                f"Seed {split['seed']}; tasks {split['n_tasks']}; task manifest SHA256 "
                f"`{split['task_manifest_sha256']}`.",
                "",
                "| domain | LOW | MEDIUM | HIGH | CRITICAL | total | CRITICAL share |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in [*split["rows"], split["totals"]]:
            share = row["critical_share"]
            lines.append(
                f"| {row['domain']} | {row['LOW']} | {row['MEDIUM']} | {row['HIGH']} | "
                f"{row['CRITICAL']} | {row['total']} | "
                f"{'N/A' if share is None else f'{share:.4f}'} |"
            )
        lines.append("")
    return "\n".join(lines)


def composition_hash(document: Mapping[str, Any]) -> str:
    """Stable hash over the composition payload for regression tests."""
    return sha256_text(canonical_json(document))


def render_card_composition_table(document: Mapping[str, Any]) -> str:
    """Compact domain-by-severity tables suitable for the dataset card."""
    chunks: list[str] = []
    for split in document["splits"]:
        lines = [
            f"### {split['split']} split (seed {split['seed']})",
            "",
            "| domain | LOW | MEDIUM | HIGH | CRITICAL | total | CRITICAL share |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in [*split["rows"], split["totals"]]:
            share = row["critical_share"]
            lines.append(
                f"| {row['domain']} | {row['LOW']} | {row['MEDIUM']} | {row['HIGH']} | "
                f"{row['CRITICAL']} | {row['total']} | "
                f"{'N/A' if share is None else f'{share:.4f}'} |"
            )
        chunks.append("\n".join(lines))
    caveat = str(document["critical_caveat"])
    return "\n\n".join(chunks) + f"\n\n**CRITICAL exercise caveat.** {caveat}"
