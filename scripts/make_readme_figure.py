#!/usr/bin/env python3
"""Draw the README figure from the committed seed-7 validity annex. Standard library only.

    python3 scripts/make_readme_figure.py           write both SVGs
    python3 scripts/make_readme_figure.py --check   exit 1 if the committed SVGs are stale
    python3 scripts/make_readme_figure.py --table   print the README table

The figure is the pass rate of the two measured models beside three arms that
call no model: the rule oracle, the modal constant and the annex's lookup
table. Each row is a bar on a track that runs from 0 to 1. Every number is
read from h1_validity.json in the committed real-inference run and printed to
four decimals, the way docs/DECISIONS.md D016 prints it. Nothing is typed by
hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

from lossbench.util.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "2026-12-05T003713-openai_compat-seed7-steps1"
SOURCE = RUN / "h1_validity.json"
OUT = ROOT / "docs" / "assets"
#: Model-free arms from the annex's comparator block.
REFERENCES = ("rule_oracle", "cheap_lookup", "modal_constant")
PROFILES = ("reconciliation", "principal_risk")
THEMES = {
    "light": {"ink": "#111111", "muted": "#666660", "mid": "#b9b8ab", "track": "#ecebe0"},
    "dark": {"ink": "#fffff5", "muted": "#9a9a90", "mid": "#4d5662", "track": "#212830"},
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
W = 880
SIZE = 23  # 10 px when the README shows the figure 390 px wide
PAD = 8
BAR_L, BAR_R = 196, 776  # pass rate 0 to 1
ROW_TOP, ROW_STEP, BAR_H = 6, 44, 12


def load() -> tuple[dict, list[dict]]:
    doc = strict_json_loads(SOURCE.read_text(encoding="utf-8"))
    rows = []
    for key in REFERENCES:
        arm = doc["comparator"][key]
        rows.append({"label": key.replace("_", " "), "model": False, **arm})
    for key, arm in doc["strict"]["arms"].items():
        rows.append({"label": key.split("-instruct")[0], "model": True, **arm})
    rows.sort(key=lambda r: r["pass_rate"], reverse=True)
    return doc, rows


def render(doc: dict, rows: list[dict], theme: str) -> str:
    c = THEMES[theme]
    note_y = ROW_TOP + ROW_STEP * len(rows) + 30
    height = note_y + 12

    def text(px: float, py: float, s: str, fill: str, end: bool = False) -> str:
        at = f'x="{px:.0f}" y="{py:.0f}" fill="{fill}" font-size="{SIZE}"'
        if end:
            at += ' text-anchor="end" style="font-variant-numeric:tabular-nums"'
        return f"<text {at}>{s}</text>"

    title = f"Pass rate on the seed-{doc['seed']} suite, {doc['n_tasks']:,} tasks"
    note = f"Pass rate, seed-{doc['seed']} suite, {doc['n_tasks']:,} tasks."
    note += " Grey rows call no model."
    summary = "; ".join(f"{r['label']} {r['pass_rate']:.4f}" for r in rows)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" role="img" '
        f'font-family="{FONT}">',
        f"<title>{title}: {summary}</title>",
    ]
    for i, r in enumerate(rows):
        mid = ROW_TOP + ROW_STEP * i + ROW_STEP // 2
        y = mid - BAR_H // 2
        loud = c["ink"] if r["model"] else c["muted"]
        fill = c["ink"] if r["model"] else c["mid"]
        full = BAR_R - BAR_L
        width = r["pass_rate"] * full
        out += [
            text(PAD, mid + 8, r["label"], loud),
            f'<path fill="{c["track"]}" d="M{BAR_L} {y}h{full}v{BAR_H}h-{full}z"/>',
            f'<path fill="{fill}" d="M{BAR_L} {y}h{width:.0f}v{BAR_H}h-{width:.0f}z"/>',
            text(W - PAD, mid + 8, f"{r['pass_rate']:.4f}", loud, end=True),
        ]
    out.append(text(PAD, note_y, note, c["muted"]))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def table(rows: list[dict]) -> str:
    lines = [
        "| Arm | Calls a model | Pass | Reconciliation loss | Principal-risk loss |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        losses = " | ".join(f"{r['loss'][p]:,.1f}" for p in PROFILES)
        calls = "yes" if r["model"] else "no"
        lines.append(f"| {r['label']} | {calls} | {r['pass_rate']:.4f} | {losses} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    doc, rows = load()
    if "--table" in sys.argv:
        sys.stdout.write(table(rows))
        return 0
    stale = []
    for theme in THEMES:
        path = OUT / f"fig-pass-rate-{theme}.svg"
        svg = render(doc, rows, theme)
        if "--check" in sys.argv:
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                stale.append(path.name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
    if stale:
        print("stale: " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
