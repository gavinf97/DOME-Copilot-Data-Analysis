#!/usr/bin/env python3
"""
Supplementary Figure 4.1: BERTScore between the final system and the human DOME entries, by DOME field, for the
192 held-out papers.

Reads
  Benchmarking_V2/Benchmarking_V0_Deprecated/v2/copilot_vs_registry_text_metrics2_new.csv
      one row per paper (222), one column <section>/<field>__bertscore per DOME field (empty where the human entry or
      the DOME Copilot entry has no text for the field);
  Human_30_Copilot_vs_Human_Evaluations_Interface/30_papers_metadata.tsv
      the 30 development papers, which are left out. 222 - 30 = 192 held-out papers.

What differs from the figure of the first draft. That figure was drawn by Benchmarking_V2/benchmarking_panel_2.R,
which silently dropped every paper without a PubMed identifier (na.omit) and one more paper (PMC5550971), so it showed
179 papers (2,664 scores) and not the 192 of the text. This script keeps every held-out paper that has a score for the
field (2,890 scores). The fields stay in the same order as in the figure of the other text metrics (SuppFig4_2): the
four DOME sections left to right, the fields of a section in alphabetical order.

Marks. One violin per field (Gaussian density, bandwidth by Silverman's rule of thumb as in R's bw.nrd0, cut at the
range of the data, the same area for every violin), one dot per paper (normal jitter, fixed seed), and a box with the
median and the interquartile range (whiskers at 1.5 times the interquartile range, which here reach the extremes of
the data in most fields; every paper is drawn as a dot, so there are no separate outlier marks). One colour (green
from the documented palette), because BERTScore is the only series and is not a rating.

Writes SuppFig4_1.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()

CSV = S.DATA_ROOT / "Benchmarking_V2" / "Benchmarking_V0_Deprecated" / "v2" / "copilot_vs_registry_text_metrics2_new.csv"
DEV_TSV = S.DATA_ROOT / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "30_papers_metadata.tsv"
EVAL_TSV = S.DATA_ROOT / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv"
SEED = 20261221

# ------------------------------------------------------------------------------------------------------------
# Data: the 192 held-out papers
# ------------------------------------------------------------------------------------------------------------
df = pd.read_csv(CSV)
dev = set(pd.read_csv(DEV_TSV, sep="\t")["PMCID"])
assert len(dev) == 30
assert dev == set(pd.read_csv(EVAL_TSV, sep="\t")["PMCID"]), "the two lists of development papers differ"
assert dev <= set(df["pmcid"]) and df["pmcid"].nunique() == 222
held = df[~df["pmcid"].isin(dev)]
assert len(held) == 192, len(held)

# facets: section, fields in alphabetical order (the order of SuppFig4_2)
FACETS = [(title, key, sorted(fields)) for title, key, fields in S.SECTIONS]
values = {}  # (key, field) -> array of scores in 0..1
for _title, key, fields in FACETS:
    for f in fields:
        col = f"{key}/{f}__bertscore"
        values[(key, f)] = held[col].dropna().to_numpy(dtype=float)
n_scores = sum(len(v) for v in values.values())
assert all(0 <= v.min() and v.max() <= 1 for v in values.values())


def bw_nrd0(x):
    """Bandwidth of R's density() default (Silverman's rule of thumb)."""
    hi = np.std(x, ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    lo = min(hi, iqr / 1.34) or hi or abs(x[0]) or 1.0
    return 0.9 * lo * len(x) ** (-0.2)


def kde(x, grid):
    bw = bw_nrd0(x)
    z = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(x) * bw * np.sqrt(2 * np.pi))


grids, dens = {}, {}
for k, x in values.items():
    grids[k] = np.linspace(x.min(), x.max(), 200)  # cut at the range of the data
    dens[k] = kde(x, grids[k])
DMAX = max(d.max() for d in dens.values())  # one scale for all violins (same area)

# ------------------------------------------------------------------------------------------------------------
# Geometry in inches
# ------------------------------------------------------------------------------------------------------------
W = S.FIG_W_IN
LEFT, RIGHT, GAP = 0.62, 0.06, 0.14
N_SLOTS = sum(len(f) for _t, _k, f in FACETS)
SLOT = (W - LEFT - RIGHT - GAP * (len(FACETS) - 1)) / N_SLOTS
NOTE = ("Each dot is one held-out paper, and the number at the top of a violin is the number of papers with a score "
        "for that field. Boxes show the median and the interquartile range, whiskers end at the most extreme score "
        "within 1.5 times that range, and the violins show the density of the scores.")
NOTE_LINES = S.wrap(NOTE, (W - LEFT - RIGHT) * 72, S.MIN_PT)
LINE_SPACING = 1.25
TITLE_H, PLOT_H, LABEL_H = 0.28, 2.45, 0.60
NOTE_H = 0.05 + len(NOTE_LINES) * S.MIN_PT * LINE_SPACING / 72 + 0.06
H = TITLE_H + PLOT_H + LABEL_H + NOTE_H
Y_BOTTOM = NOTE_H + LABEL_H  # bottom of the plot area, from the bottom of the figure
YLIM = (-0.05, 1.05)

DARK = "#" + "".join(f"{round((0.5 * a + 0.5 * b) * 255):02x}" for a, b in zip(S.hex_to_rgb(S.GREEN), S.hex_to_rgb(S.INK)))
VIOLIN_FILL = S.wash(S.GREEN, 0.20)
VIOLIN_EDGE = S.wash(S.GREEN, 0.45)
HALF = 0.44  # largest half width of a violin, in slots
JITTER_SD, JITTER_MAX = 0.085, 0.30
BOX_HALF = 0.15

fig = plt.figure(figsize=(W, H), dpi=300)
rng = np.random.default_rng(SEED)

x_cursor = LEFT
facet_axes = []
for fi, (title, key, fields) in enumerate(FACETS):
    n = len(fields)
    ax = fig.add_axes([x_cursor / W, Y_BOTTOM / H, n * SLOT / W, PLOT_H / H])
    facet_axes.append((ax, x_cursor, n * SLOT))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(S.AXIS)
        ax.spines[sp].set_linewidth(0.8)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        ax.axhline(g, color=S.GRID, lw=0.6, zorder=0, solid_capstyle="butt")
    if fi == 0:
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=S.MIN_PT, color=S.INK2)
        ax.tick_params(axis="y", length=3, width=0.8, color=S.AXIS, pad=2)
    else:
        ax.tick_params(axis="y", length=0, labelleft=False)
    ax.set_xticks(range(1, n + 1))
    ax.set_xticklabels(fields, rotation=45, ha="right", rotation_mode="anchor", fontsize=S.MIN_PT, color=S.INK2)
    ax.tick_params(axis="x", length=3, width=0.8, color=S.AXIS, pad=2)

    for i, f in enumerate(fields, start=1):
        x = values[(key, f)]
        # violin
        half = HALF * dens[(key, f)] / DMAX
        g = grids[(key, f)]
        ax.fill_betweenx(g, i - half, i + half, facecolor=VIOLIN_FILL, edgecolor=VIOLIN_EDGE, linewidth=0.4, zorder=2)
        # one dot per paper
        jit = np.clip(rng.normal(0, JITTER_SD, len(x)), -JITTER_MAX, JITTER_MAX)
        ax.scatter(i + jit, x, s=2.2, color=S.GREEN, alpha=0.50, linewidths=0, zorder=3)
        # box: interquartile range, median, whiskers at 1.5 times the interquartile range
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        iqr = q3 - q1
        lo = x[x >= q1 - 1.5 * iqr].min()
        hi = x[x <= q3 + 1.5 * iqr].max()
        ax.plot([i, i], [lo, q1], color=DARK, lw=0.7, zorder=4, solid_capstyle="butt")
        ax.plot([i, i], [q3, hi], color=DARK, lw=0.7, zorder=4, solid_capstyle="butt")
        ax.add_patch(Rectangle((i - BOX_HALF, q1), 2 * BOX_HALF, iqr, facecolor="#ffffff", alpha=0.80, edgecolor="none",
                               zorder=4))
        ax.add_patch(Rectangle((i - BOX_HALF, q1), 2 * BOX_HALF, iqr, facecolor="none", edgecolor=DARK, linewidth=0.7,
                               zorder=5))
        ax.plot([i - BOX_HALF, i + BOX_HALF], [med, med], color=DARK, lw=1.5, zorder=6, solid_capstyle="butt")
        # number of papers with a score for this field
        ax.text(i, 0.94, str(len(x)), fontsize=S.MIN_PT, color=S.INK2, ha="center", va="center", zorder=6)

    # facet title with a bold initial letter, centred over the facet
    w_b = S.text_width_pt(title[0], 8, "bold")
    w_r = S.text_width_pt(title[1:], 8)
    x0 = x_cursor + (n * SLOT) / 2 - (w_b + w_r) / 72 / 2
    y_t = Y_BOTTOM + PLOT_H + 0.07
    fig.text(x0 / W, y_t / H, title[0], fontsize=8, fontweight="bold", color=S.INK, ha="left", va="bottom")
    fig.text((x0 + w_b / 72) / W, y_t / H, title[1:], fontsize=8, color=S.INK, ha="left", va="bottom")
    x_cursor += n * SLOT + GAP

# y axis title
fig.text(0.10 / W, (Y_BOTTOM + PLOT_H / 2) / H, "BERTScore", fontsize=7.5, color=S.INK2, ha="center", va="center",
         rotation=90)

# key, written under the plot
fig.text(LEFT / W, 0.05 / H, "\n".join(NOTE_LINES), fontsize=S.MIN_PT, color=S.INK2, ha="left", va="bottom",
         linespacing=LINE_SPACING)

for p in S.save(fig, "SuppFig4_1"):
    print("saved", p)
print("held-out papers:", len(held), "scores:", n_scores)
print({f"{k[0]}/{k[1]}": len(v) for k, v in values.items()})
