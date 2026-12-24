#!/usr/bin/env python3
"""
Supplementary Figure 1.1: manual review of the AlphaFold 2 paper, field by field.

Reads AlphaFold2_Copilot_v2_vs_Human_Evaluation/evaluation_results.tsv (columns PMCID, Field, Rank, ...). One row per
DOME field of the paper PMC8371605 with the rating the curator gave when comparing the Registry entry (A, human) with
the DOME Copilot draft (B). The six publication/* fields are not rated in the figure, as in the 30-paper review.
Rank codes: A_Better = human better, B_Better = DOME Copilot better, Tie_High and Tie_Low = ties.

Each bar is one field and has the length of one publication. The rating is written inside the bar, so the colour is
never the only carrier of the rating.

Writes SuppFig1_1.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()

TSV = S.DATA_ROOT / "AlphaFold2_Copilot_v2_vs_Human_Evaluation" / "evaluation_results.tsv"

df = pd.read_csv(TSV, sep="\t")
df = df[~df["Field"].str.startswith("publication/")].dropna(subset=["Rank"])
assert df["PMCID"].nunique() == 1 and len(df) == 21, "expected 21 DOME fields of one paper"
rating_of = dict(zip(df["Field"], df["Rank"].map(S.RANK_TO_RATING)))
assert set(rating_of) == set(S.FIELD_ORDER) and None not in rating_of.values()

# ------------------------------------------------------------------------------------------------------------
# Geometry in inches, measured from the top
# ------------------------------------------------------------------------------------------------------------
W = S.FIG_W_IN
TOP = 0.08
LEG_H = 0.20
ROW = 0.205  # pitch of the field rows
BAR_H = 0.15
HEAD_H = 0.22  # row of a section name
GROUP_GAP = 0.07
X_NAME = 1.16  # right edge of the field names
X0 = 1.26  # baseline of the bars (zero publications)
X1 = W - 0.08  # end of a bar (one publication)
RADIUS = 0.04

n_rows = len(S.FIELD_ORDER)
H = (TOP + LEG_H + 0.14 + len(S.SECTIONS) * HEAD_H + n_rows * ROW + (len(S.SECTIONS) - 1) * GROUP_GAP
     + 0.50)

fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def Y(t):
    return H - t


def bar(x0, ytop, x1, h, color):
    S.rounded_bar(ax, x0, Y(ytop) - h, x1, Y(ytop), color, end="right", radius=RADIUS)


# ------------------------------------------------------------------------------------------------------------
# Legend: the four ratings in stacking order
# ------------------------------------------------------------------------------------------------------------
x = X0
ly = TOP + LEG_H / 2
for key in S.RATING_ORDER:
    r = S.RATING[key]
    ax.add_patch(FancyBboxPatch((x, Y(ly) - 0.065), 0.13, 0.13, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=r["color"], ec="none", zorder=3))
    ax.text(x + 0.18, Y(ly), r["label"], fontsize=S.MIN_PT, color=S.INK2, va="center", ha="left")
    x += 0.18 + S.text_width_pt(r["label"], S.MIN_PT) / 72 + 0.20

# ------------------------------------------------------------------------------------------------------------
# Rows
# ------------------------------------------------------------------------------------------------------------
y = TOP + LEG_H + 0.14
y_first = y
for gi, (section, key, fields) in enumerate(S.SECTIONS):
    ax.text(0.05, Y(y + HEAD_H / 2), section, fontsize=S.MIN_PT, fontweight="bold", color=S.INK, va="center", ha="left")
    y += HEAD_H
    for f in fields:
        fid = f"{key}/{f}"
        rt = S.RATING[rating_of[fid]]
        ymid = y + ROW / 2
        ax.text(X_NAME, Y(ymid), f, fontsize=S.MIN_PT, color=S.INK2, va="center", ha="right")
        bar(X0, y + (ROW - BAR_H) / 2, X1, BAR_H, rt["color"])
        ax.text(X0 + 0.07, Y(ymid), rt["label"], fontsize=S.MIN_PT, color=rt["text"], va="center", ha="left", zorder=4)
        y += ROW
    y += GROUP_GAP if gi < len(S.SECTIONS) - 1 else 0
y_last = y

# ------------------------------------------------------------------------------------------------------------
# Axis: the baseline, and a count axis from 0 to 1 publication
# ------------------------------------------------------------------------------------------------------------
ax.plot([X0, X0], [Y(y_first), Y(y_last + 0.04)], color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")
ax.plot([X0, X1], [Y(y_last + 0.04)] * 2, color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")
for xv, lab in ((X0, "0"), (X1, "1")):
    ax.plot([xv, xv], [Y(y_last + 0.04), Y(y_last + 0.09)], color=S.AXIS, lw=0.8, zorder=2, solid_capstyle="butt")
    ax.text(xv, Y(y_last + 0.12), lab, fontsize=S.MIN_PT, color=S.INK2, va="top", ha="center")
ax.text((X0 + X1) / 2, Y(y_last + 0.30), "Number of publications", fontsize=7.5, color=S.INK2, va="top", ha="center")

bottom = y_last + 0.46
fig.set_size_inches(W, bottom)
ax.set_ylim(H - bottom, H)
for p in S.save(fig, "SuppFig1_1"):
    print("saved", p)
print(f"size {W:.3f} x {bottom:.3f} in")
