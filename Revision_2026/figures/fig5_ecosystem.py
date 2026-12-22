#!/usr/bin/env python3
"""
Figure 5: the DOME Copilot ecosystem (schematic), in the box style of Figure 3.

Reads no data. Every statement in the boxes is one of the checked facts in results/ecosystem_facts.md: ORCID sign-in
to the official DOME Registry, upload of the manuscript PDF, up to ten supplementary PDFs and the DOI, the Copilot
service with Mistral Small 3.1 24B and Qwen3-Embedding-4B on AI4EOSC at IFCA-CSIC, review and edit in the Registry
editor, the AI disclosure, indexing by EBI Search, Europe PMC links being added, and the open code and Docker image.

Writes Fig5.svg, .pdf and .png (16 cm wide) with dome_style.save.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()

W = S.FIG_W_IN
BODY, TITLE, HEAD = 7.0, 7.0, 8.0
LS = 1.18
PANEL_FILL, PANEL_EDGE = S.wash(S.BLUE[100], 0.55), S.BLUE[200]
DEV_FILL, DEV_EDGE = S.BLUE[600], S.BLUE[700]
ARROW, RULE = "#404040", S.BLUE[600]
PAD, RAD = 0.06, 0.035
DASH = (0, (3.2, 2.0))

H = 3.2
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
renderer = fig.canvas.get_renderer()


def Y(t):
    return H - t


def height(lines, size, weight="normal"):
    if not lines:
        return 0.0
    t = ax.text(0, 0, "\n".join(lines), fontsize=size, fontweight=weight, linespacing=LS, va="top")
    h = t.get_window_extent(renderer).height / fig.dpi
    t.remove()
    return h


def box(x, ytop, w, title, body, kind="panel", h=None):
    fc, ec, tc, ls = {"panel": (PANEL_FILL, PANEL_EDGE, S.INK, "-"), "dev": (DEV_FILL, DEV_EDGE, "#ffffff", "-"),
                      "open": ("#ffffff", DEV_FILL, S.INK, DASH)}[kind]
    iw = (w - 2 * PAD) * 72
    tl = S.wrap(title, iw, TITLE, "bold") if title else []
    bl = S.wrap(body, iw, BODY) if body else []
    th, bh = height(tl, TITLE, "bold"), height(bl, BODY)
    need = PAD + th + (0.035 if tl and bl else 0) + bh + PAD
    hh = need if h is None else h
    assert hh >= need - 1e-6, (title, need, hh)
    ax.add_patch(FancyBboxPatch((x, Y(ytop) - hh), w, hh, boxstyle=f"round,pad=0,rounding_size={RAD}", fc=fc, ec=ec,
                                lw=1.0 if kind == "open" else 0.7, ls=ls, zorder=2))
    y = ytop + PAD
    if tl:
        ax.text(x + PAD, Y(y), "\n".join(tl), fontsize=TITLE, fontweight="bold", color=tc, va="top", linespacing=LS, zorder=5)
        y += th + 0.035
    if bl:
        ax.text(x + PAD, Y(y), "\n".join(bl), fontsize=BODY, color=tc, va="top", linespacing=LS, zorder=5)
    return hh


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, Y(y0)), (x1, Y(y1)), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=ARROW,
                                 shrinkA=0, shrinkB=0, zorder=4))


# ------------------------------------------------------------------------------------------------------------
MX = 0.05
GAP = 0.22
NC = 4
CW = (W - 2 * MX - (NC - 1) * GAP) / NC
CX = [MX + i * (CW + GAP) for i in range(NC)]
HEADS = ["Author", "DOME Copilot service", "Official DOME Registry", "Where people read"]
HEAD_TOP, HEAD_H = 0.06, 0.34
for x, head in zip(CX, HEADS):
    lines = S.wrap(head, CW * 72, HEAD, "bold")
    ax.text(x, Y(HEAD_TOP + HEAD_H - 0.06), "\n".join(lines), fontsize=HEAD, fontweight="bold", color=S.INK, va="bottom",
            linespacing=LS)
    ax.plot([x, x + CW], [Y(HEAD_TOP + HEAD_H)] * 2, color=RULE, lw=2.0, solid_capstyle="butt")

T0 = HEAD_TOP + HEAD_H + 0.14
V = 0.10  # vertical gap between boxes in a column

cols = [
    [("Signs in with ORCID", None, "panel"),
     ("Uploads", "The manuscript PDF, up to ten supplementary PDFs and the DOI", "panel")],
    [("Drafts the 21 DOME fields", "Mistral Small 3.1 24B and Qwen3-Embedding-4B on the AI4EOSC platform at IFCA-CSIC, "
      "Spain. Currently five free runs a day per ORCID account", "dev")],
    [("Author reviews and edits", "Every field is checked in the entry editor, after a page that discloses the use of AI",
      "panel"),
     ("Entry saved", "Under the author's ORCID account, as a DOME report with a persistent entry", "panel")],
    [("EBI Search", "Indexes the published Registry entries now", "panel"),
     ("Europe PMC", "Links from articles to their DOME Registry entries, planned for 2027", "panel")],
]
mids = []
bottom = T0
for x, col in zip(CX, cols):
    y = T0
    m = []
    for title, body, kind in col:
        hh = box(x, y, CW, title, body, kind)
        m.append((y, y + hh))
        y += hh + V
    mids.append(m)
    bottom = max(bottom, y - V)

# arrows between columns, at the middle of the content band
ymid = (T0 + bottom) / 2
for i in range(NC - 1):
    arrow(CX[i] + CW + 0.02, ymid, CX[i + 1] - 0.02, ymid)
for m, x in zip(mids, CX):
    for (a0, a1), (b0, b1) in zip(m[:-1], m[1:]):
        arrow(x + CW / 2, a1 + 0.01, x + CW / 2, b0 - 0.01)

# the open-code band under the service column, pointing up to it
yb = bottom + 0.24
hb = box(CX[1], yb, CW * 2 + GAP, "Open code and Docker image",
         "Institutions, publishers and national nodes can run their own copy of the service", "open")
arrow(CX[1] + CW / 2, yb - 0.01, CX[1] + CW / 2, mids[1][-1][1] + 0.01)

end = yb + hb + 0.06
fig.set_size_inches(W, end)
ax.set_ylim(H - end, H)
for p in S.save(fig, "Fig5"):
    print("saved", p)
