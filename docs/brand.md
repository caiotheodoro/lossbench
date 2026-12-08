# Brand

Expected loss is probability times severity, so it is an area. The art is rectangles of equal area and different shape.

## Palette

| Role | On light `#ffffff` | On dark `#0d1117` |
|---|---|---|
| Loud: labels, equals signs, model bars | `#111111` | `#fffff5` |
| Muted: secondary labels, figure note | `#666660` | `#9a9a90` |
| Mid: hero squares, model-free bars | `#b9b8ab` | `#4d5662` |
| Mass: figure tracks | `#ecebe0` | `#212830` |
| Green: the rare, severe one | `#12903f` (4.13:1) | `#2eb85c` (7.32:1) |

Flat fills only, no background. Green appears on the mark and the hero and nowhere else. A large area is never loud: the dark files are tuned for the dark page and are not the light files inverted.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Two rectangles of area 960 on a `0 0 40 60` canvas:

- tall and narrow, 16 by 60, at the left edge, green: rare and severe;
- short and wide, 40 by 24, from y 28 to y 52, ink: frequent and mild.

The wide one lies in front and shares the left edge, so the tall one shows above it and for 8 units below it. Width is probability, height is severity. It carries no letters. In one colour, fill both with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. An 880 by 320 box. Four blocks of 27-unit squares on a 30-unit grid share one baseline at y 259: a column of eight, two by four, four by two and a row of eight. The column is green, the rest are mid. An equals sign sits between each pair, level with the bottom row, in the loud tone: 6 units thick on light, 5.5 on dark.

Each block is eight squares, so the area that stands for expected loss can be counted. Two labels share a baseline under the row: "rare, severe" in loud under the column, "frequent, mild" in muted under the flat row. They are lowercase Satoshi Medium outlined to paths; the font file is not in this repository. It illustrates the definition and plots no result. Mark and hero have no build step. They are static files; edit the paths to change them.

## Figure

`docs/assets/fig-pass-rate-*.svg` is drawn from `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/h1_validity.json`:

    python3 scripts/make_readme_figure.py            # write both themes
    python3 scripts/make_readme_figure.py --check    # fail if they are stale
    python3 scripts/make_readme_figure.py --table    # print the README table

The script types no number. Pass rates are printed to four decimals and losses to one, as `docs/DECISIONS.md` D016 prints them. Each row is a bar on a mass track from 0 to 1. Loud rows are the two measured models; grey rows call no model. Numbers sit right-aligned in one column.
