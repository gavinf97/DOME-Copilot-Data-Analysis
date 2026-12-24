#!/usr/bin/env python3
"""
Figure 7: the three LLM judges on the final system against the human entries, 192 held-out papers.

(a) For each of the 21 DOME fields, the number of papers in each rating by the majority of the three judges (at least
    two of three agree), and the papers without a majority (results/judges/per_field_heldout.tsv, written by
    judges/analyse.py). Fields in schema order, grouped by DOME section, as in Figure 6a.
(b) Sufficiency per field for each judge: the share of the 192 papers where the judge rated DOME Copilot better or the
    two answers tied at high quality (same file).

Writes Fig7.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()
RES = S.HERE.parent / "results"

pf = {r["field"]: r for r in csv.DictReader((RES / "judges/per_field_heldout.tsv").open(), delimiter="\t")}
assert set(pf) == set(S.FIELD_ORDER)
COL = {"copilot_better": "COPILOT_BETTER", "tie_high": "TIE_HIGH", "human_better": "HUMAN_BETTER", "tie_low": "TIE_LOW"}
n_papers = {sum(int(r[f"majority_{c}"]) for c in list(COL.values()) + ["NO_MAJORITY"]) for r in pf.values()}
assert len(n_papers) == 1
N = n_papers.pop()

JUDGES = [("ds41low", "DeepSeek V4.1 Flash", "o", S.BLUE[700], "none"),
          ("luna", "GPT-5.6 Luna", "s", S.INK, S.INK),
          ("glmflash", "GLM 5.3 Flash", "^", S.GREEN, S.GREEN)]

# small vertical offset per judge, so that equal values do not hide each other
DODGE = {"o": 0.24, "s": 0.0, "^": -0.24}


def suff(r, j):
    tot = sum(int(r[f"{j}_{c}"]) for c in COL.values())
    return (int(r[f"{j}_COPILOT_BETTER"]) + int(r[f"{j}_TIE_HIGH"])) / tot


rows = []
for section, key, fs in S.SECTIONS:
    rows.append((section, None))
    rows += [(f, f"{key}/{f}") for f in fs]
n_rows = len(rows)

fig = plt.figure(figsize=(S.FIG_W_IN, 5.6))
ax = fig.add_axes([0.17, 0.10, 0.52, 0.80])
axb = fig.add_axes([0.73, 0.10, 0.25, 0.80], sharey=ax)

NOMAJ = {"label": "No majority", "color": S.SURFACE}
for i, (label, fid) in enumerate(rows):
    y = n_rows - 1 - i
    bold = fid is None
    ax.text(-0.015 * N, y, label, ha="right", va="center", fontsize=S.MIN_PT,
            fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2)
    if bold:
        continue
    r = pf[fid]
    left = 0
    for rk in S.RATING_ORDER:
        v = int(r[f"majority_{COL[rk]}"])
        if v:
            ax.barh(y, v, left=left, height=0.72, color=S.RATING[rk]["color"], edgecolor=S.SURFACE, linewidth=0.6)
            if v >= 12:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=S.MIN_PT, color=S.RATING[rk]["text"])
        left += v
    v = int(r["majority_NO_MAJORITY"])
    ax.barh(y, v, left=left, height=0.72, color=S.SURFACE, edgecolor=S.AXIS, linewidth=0.6)
    for j, _, m, c, fc in JUDGES:
        axb.plot([suff(r, j)], [y + DODGE[m]], marker=m, ms=3.6, mec=c, mfc=fc, mew=0.9, ls="none", zorder=3)

ax.set_xlim(0, N)
ax.set_ylim(-0.6, n_rows - 0.4)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 48, 96, 144, 192])
ax.set_xlabel(f"Number of held-out papers (of {N})")
ax.xaxis.grid(True, zorder=0)
ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=S.RATING[k]["color"]) for k in S.RATING_ORDER]
handles.append(plt.Rectangle((0, 0), 1, 1, fc=S.SURFACE, ec=S.AXIS, lw=0.6))
labels = [S.RATING[k]["label"] for k in S.RATING_ORDER] + [NOMAJ["label"]]
ax.legend(handles, labels, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), frameon=False,
          handlelength=1.0, columnspacing=1.0)

axb.set_xlim(0.2, 1.0)
axb.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
axb.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
axb.set_xlabel("Sufficiency per judge")
axb.xaxis.grid(True, zorder=0)
axb.set_axisbelow(True)
axb.spines["left"].set_visible(False)
axb.tick_params(axis="y", left=False, labelleft=False)
for i, (_, fid) in enumerate(rows):
    if fid is not None:
        axb.axhline(n_rows - 1 - i, color=S.GRID, lw=0.5, zorder=0)
jh = [Line2D([], [], marker=m, ms=3.6, mec=c, mfc=fc, mew=0.9, ls="none") for _, _, m, c, fc in JUDGES]
axb.legend(jh, [lab for _, lab, *_ in JUDGES], loc="lower left", bbox_to_anchor=(-0.05, 1.0), frameon=False,
           ncol=1, handletextpad=0.3, borderaxespad=0.2)

fig.text(0.012, 0.985, "a", fontsize=9, fontweight="bold", color=S.INK, va="top")
fig.text(0.70, 0.985, "b", fontsize=9, fontweight="bold", color=S.INK, va="top")

for p in S.save(fig, "Fig7"):
    print("saved", p)
