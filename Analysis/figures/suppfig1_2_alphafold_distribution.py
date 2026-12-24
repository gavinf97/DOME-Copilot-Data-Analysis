#!/usr/bin/env python3
"""
Supplementary Figure 1.2: distribution of the manual review ratings for the AlphaFold 2 paper.

Reads AlphaFold2_Copilot_v2_vs_Human_Evaluation/evaluation_results.tsv (columns PMCID, Field, Rank, ...), the same
file as Supplementary Figure 1.1. It counts the ratings of the 21 DOME fields of the paper PMC8371605 (the six
publication/* fields are not rated in the figure). Rank codes: A_Better = human better, B_Better = DOME Copilot
better, Tie_High and Tie_Low = ties.

The four bars follow the stacking order used in every figure of the paper: the two sufficient ratings first (two
shades of one hue), then human better, then the low-quality tie in grey. A class with no field keeps its place and
shows 0.

Writes SuppFig1_2.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()

TSV = S.DATA_ROOT / "AlphaFold2_Copilot_v2_vs_Human_Evaluation" / "evaluation_results.tsv"

df = pd.read_csv(TSV, sep="\t")
df = df[~df["Field"].str.startswith("publication/")].dropna(subset=["Rank"])
assert df["PMCID"].nunique() == 1 and len(df) == 21, "expected 21 DOME fields of one paper"
counts = df["Rank"].map(S.RANK_TO_RATING).value_counts().reindex(S.RATING_ORDER, fill_value=0)
assert counts.sum() == 21

# ------------------------------------------------------------------------------------------------------------
# Geometry in inches
# ------------------------------------------------------------------------------------------------------------
W = S.FIG_W_IN
H = 3.10
LEFT, RIGHT, TOP, BOTTOM = 0.55, 0.10, 0.14, 0.55
PLOT_W, PLOT_H = W - LEFT - RIGHT, H - TOP - BOTTOM
YMAX = 13
SLOT = PLOT_W / len(S.RATING_ORDER)
BAR_W = 0.62
UNIT = PLOT_H / YMAX

fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def ypos(v):
    return BOTTOM + v * UNIT


# hairline grid and y ticks
for v in range(0, 13, 2):
    if v > 0:
        ax.plot([LEFT, W - RIGHT], [ypos(v)] * 2, color=S.GRID, lw=0.6, zorder=1, solid_capstyle="butt")
    ax.plot([LEFT - 0.04, LEFT], [ypos(v)] * 2, color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")
    ax.text(LEFT - 0.07, ypos(v), str(v), fontsize=S.MIN_PT, color=S.INK2, ha="right", va="center")
ax.plot([LEFT, LEFT], [ypos(0), ypos(12)], color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")
ax.plot([LEFT, W - RIGHT], [ypos(0)] * 2, color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")

# bars, one per rating, with the count at the tip and the rating name under the axis
for i, key in enumerate(S.RATING_ORDER):
    r = S.RATING[key]
    n = int(counts[key])
    xc = LEFT + SLOT * (i + 0.5)
    if n > 0:
        S.rounded_bar(ax, xc - BAR_W / 2, ypos(0), xc + BAR_W / 2, ypos(n), r["color"], end="top", radius=0.045)
    ax.text(xc, ypos(n) + 0.06, str(n), fontsize=S.MIN_PT, color=S.INK, ha="center", va="bottom", fontweight="bold")
    ax.text(xc, ypos(0) - 0.09, r["label"], fontsize=S.MIN_PT, color=S.INK2, ha="center", va="top")

# axis titles
ax.text(LEFT + PLOT_W / 2, 0.04, "Manual review result", fontsize=7.5, color=S.INK2, ha="center", va="bottom")
ax.text(0.09, BOTTOM + PLOT_H / 2, "Number of DOME fields", fontsize=7.5, color=S.INK2, ha="center", va="center",
        rotation=90)

for p in S.save(fig, "SuppFig1_2"):
    print("saved", p)
print(counts.to_dict())
