#!/usr/bin/env python3
"""
Supplementary Figure 4.2: BLEU, METEOR and ROUGE-L between the final system and the human DOME entries, by DOME field, for
the 192 held-out papers.

Reads
  results/similarity/lexical.csv (stats/similarity.py): one row per paper and field, each draft against the human entry
      of the same paper;
  Human_30_Copilot_vs_Human_Evaluations_Interface/30_papers_metadata.tsv
      the 30 development papers, which are left out.

Marks. Three boxes per field: the median and the interquartile range, whiskers at the most extreme score within 1.5 times
that range, and a dot for every score beyond them. Fields in alphabetical order in their DOME section.

Writes SuppFig4_2.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()
d = pd.read_csv(S.DATA_ROOT / "Revision_2026" / "results" / "similarity" / "lexical.csv")
dev = set(pd.read_csv(S.DATA_ROOT / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "30_papers_metadata.tsv", sep="\t")["PMCID"])
d = d[~d["pmcid"].isin(dev)]
assert len(dev) == 30 and d["pmcid"].nunique() == 192

METRICS = [("bleu", "BLEU", "#4E79A7"), ("meteor", "METEOR", "#F28E2B"), ("rougeL", "ROUGE-L", "#E15759")]
FACETS = [(title, key, sorted(fields)) for title, key, fields in S.SECTIONS]
W, H = S.FIG_W_IN, 3.75
LEFT, RIGHT, GAP, BOTTOM, PLOT_H = 0.62, 0.06, 0.14, 0.98, 2.45
SLOT = (W - LEFT - RIGHT - GAP * (len(FACETS) - 1)) / sum(len(f) for _t, _k, f in FACETS)
fig = plt.figure(figsize=(W, H), dpi=300)
x = LEFT
for fi, (title, key, fields) in enumerate(FACETS):
    n = len(fields)
    ax = fig.add_axes([x / W, BOTTOM / H, n * SLOT / W, PLOT_H / H])
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.03, 1.03)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(S.AXIS)
        ax.spines[sp].set_linewidth(0.8)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        ax.axhline(g, color=S.GRID, lw=0.6, zorder=0)
    if fi == 0:
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=S.MIN_PT, color=S.INK2)
        ax.tick_params(axis="y", length=3, width=0.8, color=S.AXIS, pad=2)
    else:
        ax.tick_params(axis="y", length=0, labelleft=False)
    for mi, (m, _name, colour) in enumerate(METRICS):
        ax.boxplot([d.loc[d["field"] == f"{key}/{f}", m].to_numpy() for f in fields],
                   positions=[i + (mi - 1) * 0.27 for i in range(1, n + 1)], widths=0.22, patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=S.wash(colour, 0.55), edgecolor=colour, linewidth=0.6),
                   medianprops=dict(color=S.INK, linewidth=0.9), whiskerprops=dict(color=colour, linewidth=0.6),
                   capprops=dict(color=colour, linewidth=0.6),
                   flierprops=dict(marker="o", markersize=1.3, markerfacecolor=colour, markeredgecolor="none", alpha=0.6), zorder=3)
    ax.set_xticks(range(1, n + 1))
    ax.set_xticklabels(fields, rotation=45, ha="right", rotation_mode="anchor", fontsize=S.MIN_PT, color=S.INK2)
    ax.tick_params(axis="x", length=3, width=0.8, color=S.AXIS, pad=2)
    w_b, w_r = S.text_width_pt(title[0], 8, "bold"), S.text_width_pt(title[1:], 8)
    x0, y_t = x + n * SLOT / 2 - (w_b + w_r) / 144, (BOTTOM + PLOT_H + 0.07) / H
    fig.text(x0 / W, y_t, title[0], fontsize=8, fontweight="bold", color=S.INK, ha="left", va="bottom")
    fig.text((x0 + w_b / 72) / W, y_t, title[1:], fontsize=8, color=S.INK, ha="left", va="bottom")
    x += n * SLOT + GAP
fig.text(0.10 / W, (BOTTOM + PLOT_H / 2) / H, "Score", fontsize=7.5, color=S.INK2, ha="center", va="center", rotation=90)
fig.legend(handles=[Patch(facecolor=S.wash(c, 0.55), edgecolor=c, linewidth=0.8, label=n) for _m, n, c in METRICS], loc="lower center",
           ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), handlelength=1.4)
for p in S.save(fig, "SuppFig4_2"):
    print("saved", p)
