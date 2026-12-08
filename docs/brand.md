# Brand

Expected loss is probability times severity, so it is an area. The art is rectangles of equal area and different shape.

## Palette

| Role | On light `#ffffff` | On dark `#0d1117` |
|---|---|---|
| Ink | `#111111` | `#fffff5` |
| Muted: hero labels, model-free bars | `#666660` | `#9a9a90` |
| Green: the rare, severe rectangle | `#12903f` (4.13:1) | `#2eb85c` (7.32:1) |

Flat fills only. Green appears on the mark and the hero and nowhere else. The figure is ink and muted.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Two rectangles of area 960 on a `0 0 40 60` canvas:

- tall and narrow, 16 by 60, at the left edge, green: rare and severe;
- short and wide, 40 by 24, from y 28 to y 52, ink: frequent and mild.

The wide one lies in front and shares the left edge, so the tall one shows above it and for 8 units below it. Width is probability, height is severity. It carries no letters. In one colour, fill both with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. A 1200 by 400 box with six rectangles on one baseline at y 356, 40 apart. Each is 12 units of 26: 1 by 12, 2 by 6, 3 by 4, 4 by 3, 6 by 2 and 12 by 1. The first is green, the rest are ink.

It is an illustration of the definition, not a plot of a result. The three labels are lowercase Satoshi Medium outlined to paths; the font file is not in this repository. Mark and hero have no build step. They are static files; edit the paths to change them.

## Figure

`docs/assets/fig-pass-rate-*.svg` is drawn from `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/h1_validity.json`:

    python3 scripts/make_readme_figure.py            # write both themes
    python3 scripts/make_readme_figure.py --check    # fail if they are stale
    python3 scripts/make_readme_figure.py --table    # print the README table

The script types no number. Pass rates are printed to four decimals and losses to one, as `docs/DECISIONS.md` D016 prints them. Ink bars are the two measured models; muted bars call no model.
