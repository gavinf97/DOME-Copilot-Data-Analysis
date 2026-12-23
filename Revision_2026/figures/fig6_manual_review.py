#!/usr/bin/env python3
"""
Figure 6: manual review of the first development prototype against the human entries.

(a) For each of the 21 DOME fields, the number of the 30 papers in each rating of the rubric (results/human30_corrected.json,
    written by stats/human30.py). Fields are grouped by DOME section in schema order, as in Figure 7, so the two
    figures can be read side by side.
(b) Mean preference score (+1 DOME Copilot better, -1 human better, 0 tie) with 95% cluster bootstrap intervals, for
    the curator, each LLM judge and the judge majority, on the same 30 papers (results/judges/rates.tsv, comparison
    v0_vs_human_p30). The two papers whose first human text was about other papers were re-rated against their own
    Registry entries (Revision_2026/rerate).

Replaces Figure 5 of the preprint, which showed the same 21 bars for 30 papers in other colours.
Writes Fig6.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import ast
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()
RES = S.HERE.parent / "results"

h = json.loads((RES / "human30_corrected.json").read_text())
fields = {f["field"]: f for f in h["fields"]}
assert set(fields) == set(S.FIELD_ORDER)
n_papers = h["paper_level"]["n_papers"]
KEYS = {"copilot_better": "copilot_wins", "tie_high": "tie_high", "human_better": "human_wins", "tie_low": "tie_low"}

rates = {}
for r in csv.DictReader((RES / "judges/rates.tsv").open(), delimiter="\t"):
    if r["comparison"] == "v0_vs_human_p30":
        rates[r["rater"]] = ast.literal_eval(r["mean_preference"])
RATERS = [("gavin", "Curator"), ("ds41low", "DeepSeek V4.1 Flash"), ("luna", "GPT-5.6 Luna"),
          ("glmflash", "GLM 5.3 Flash"), ("majority", "Judge majority")]
assert all(k in rates for k, _ in RATERS)

# ------------------------------------------------------------------------------------------------------------
rows = []  # (label, field id or None for a section heading)
for section, key, fs in S.SECTIONS:
    rows.append((section, None))
    rows += [(f, f"{key}/{f}") for f in fs]
n_rows = len(rows)

fig = plt.figure(figsize=(S.FIG_W_IN, 6.2))
ax = fig.add_axes([0.19, 0.30, 0.78, 0.62])
axb = fig.add_axes([0.19, 0.06, 0.78, 0.15])

for i, (label, fid) in enumerate(rows):
    y = n_rows - 1 - i
    if fid is None:
        ax.text(-0.012 * n_papers, y, label, ha="right", va="center", fontsize=S.MIN_PT, fontweight="bold",
                color=S.INK, transform=ax.transData)
        continue
    ax.text(-0.012 * n_papers, y, label, ha="right", va="center", fontsize=S.MIN_PT, color=S.INK2)
    left = 0
    for rk in S.RATING_ORDER:
        v = fields[fid][KEYS[rk]]
        if v:
            ax.barh(y, v, left=left, height=0.72, color=S.RATING[rk]["color"], edgecolor=S.SURFACE, linewidth=0.6)
            if v >= 2:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=S.MIN_PT,
                        color=S.RATING[rk]["text"])
        left += v

ax.set_xlim(0, n_papers)
ax.set_ylim(-0.6, n_rows - 0.4)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks(range(0, n_papers + 1, 5))
ax.set_xlabel("Number of papers")
ax.xaxis.grid(True, zorder=0)
ax.set_axisbelow(True)
fig.text(0.012, 0.965, "a", fontsize=9, fontweight="bold", color=S.INK, va="top")

handles = [plt.Rectangle((0, 0), 1, 1, color=S.RATING[k]["color"]) for k in S.RATING_ORDER]
ax.legend(handles, [S.RATING[k]["label"] for k in S.RATING_ORDER], ncol=4, loc="lower left",
          bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1.0, columnspacing=1.4)

# ------------------------------------------------------------------------------------------------------------
for i, (k, label) in enumerate(RATERS):
    y = len(RATERS) - 1 - i
    pt, lo, hi = rates[k]
    curator = k == "gavin"
    color = S.BLUE[600] if curator else (S.INK if k == "majority" else S.INK2)
    axb.plot([lo, hi], [y, y], color=color, lw=1.4, solid_capstyle="butt")
    axb.plot([pt], [y], marker="o" if curator else ("D" if k == "majority" else "s"), ms=4.5, color=color,
             mec=color, zorder=3)
    axb.text(-0.36, y, label, ha="right", va="center", fontsize=S.MIN_PT,
             color=S.INK if k in ("gavin", "majority") else S.INK2,
             fontweight="bold" if curator else "normal", transform=axb.transData)
    axb.text(hi + 0.02, y, f"{pt:.2f}", ha="left", va="center", fontsize=S.MIN_PT, color=S.INK2)
axb.axvline(0, color=S.AXIS, lw=0.8)
axb.set_xlim(-0.3, 1.0)
axb.set_ylim(-0.6, len(RATERS) - 0.4)
axb.set_yticks([])
axb.spines["left"].set_visible(False)
axb.set_xlabel("Mean preference score (95% cluster bootstrap interval); above 0 favours DOME Copilot")
axb.xaxis.grid(True, zorder=0)
axb.set_axisbelow(True)
fig.text(0.012, 0.235, "b", fontsize=9, fontweight="bold", color=S.INK, va="top")

for p in S.save(fig, "Fig6"):
    print("saved", p)
