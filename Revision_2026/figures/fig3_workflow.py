#!/usr/bin/env python3
"""
Figure 3: development and evaluation workflow of DOME Copilot (schematic).

Reads no data. The numbers in the boxes are fixed by the study design: 222 publications in the benchmark dataset,
of which 30 are development papers and 192 are held-out papers. The 30 development papers guided the refinement, so the
curator and the 3 blind LLM judges rate only the prototype on them; the final system is rated on the 192 held-out papers
only. The 10 repeated runs measure how much the text changes, and the pipeline checks do not rate quality.

Writes Fig3.svg, Fig3.pdf and Fig3.png (300 dpi, 16 cm wide) to the paper figures folder, with a copy next to
this script (see dome_style.save).

Two box styles mark the two groups of papers: development papers are a solid dark blue box, held-out papers a white
box with a dashed outline, with a small legend. Every other box is a light blue panel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import dome_style as S  # noqa: E402

S.setup()

W = S.FIG_W_IN
BODY = 7.0
TITLE = 7.0  # bold
HEAD = 8.0  # bold column headers
LS = 1.18  # line spacing

PANEL_FILL = S.wash(S.BLUE[100], 0.55)
PANEL_EDGE = S.BLUE[200]
DEV_FILL, DEV_EDGE = S.BLUE[600], S.BLUE[700]
HELD_FILL, HELD_EDGE = "#ffffff", S.BLUE[600]
ARROW = "#404040"
RULE = S.BLUE[600]

# --------------------------------------------------------------------------------------------------------------
# Layout (inches, measured from the top of the figure)
# --------------------------------------------------------------------------------------------------------------
MX = 0.05
GAPS = [0.19, 0.19, 0.19, 0.25]
COLW = [1.12, 0.94, 1.10, 0.94]
COLW.append(W - 2 * MX - sum(COLW) - sum(GAPS))
COLX = [MX]
for w_, g_ in zip(COLW[:-1], GAPS):
    COLX.append(COLX[-1] + w_ + g_)

HEAD_TOP = 0.06
HEAD_H = 0.60
RULE_Y = HEAD_TOP + HEAD_H
T0 = RULE_Y + 0.14  # top of the content

PAD = 0.06  # padding inside boxes
RAD = 0.035  # corner radius

H = 4.0  # provisional, trimmed after the layout is known
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
renderer = fig.canvas.get_renderer()


def Y(t):
    """Distance from the top to an axes y value."""
    return H - t


def lines_for(text, width_in, size, weight="normal", style="normal"):
    return S.wrap(text, width_in * 72, size, weight, style)


def text_height_in(lines, size, weight="normal"):
    t = ax.text(0, 0, "\n".join(lines), fontsize=size, fontweight=weight, linespacing=LS, va="top")
    bb = t.get_window_extent(renderer)
    t.remove()
    return bb.height / fig.dpi


def put(lines, x, ytop, size, weight="normal", color=S.INK, ha="left", style="normal", z=5):
    ax.text(x, Y(ytop), "\n".join(lines), fontsize=size, fontweight=weight, fontstyle=style, color=color, ha=ha,
            va="top", linespacing=LS, zorder=z)
    return text_height_in(lines, size, weight)


def rbox(x, ytop, w, h, fc, ec, lw=0.7, ls="-", z=2):
    p = FancyBboxPatch((x, Y(ytop) - h), w, h, boxstyle=f"round,pad=0,rounding_size={RAD}", fc=fc, ec=ec, lw=lw,
                       ls=ls, zorder=z, joinstyle="round")
    ax.add_patch(p)
    return p


DASH = (0, (3.2, 2.0))


def style_of(kind):
    return {
        "panel": dict(fc=PANEL_FILL, ec=PANEL_EDGE, ls="-", tc=S.INK),
        "dev": dict(fc=DEV_FILL, ec=DEV_EDGE, ls="-", tc="#ffffff"),
        "held": dict(fc=HELD_FILL, ec=HELD_EDGE, ls=DASH, tc=S.INK),
    }[kind]


def text_box(x, ytop, w, kind, title=None, body=None, h=None, center=False, min_h=0.0, lw=None):
    """A box with an optional bold title and body text, wrapped to the box width. Returns (height, bottom)."""
    st = style_of(kind)
    iw = w - 2 * PAD
    tl = lines_for(title, iw, TITLE, "bold") if title else []
    bl = lines_for(body, iw, BODY) if body else []
    th = text_height_in(tl, TITLE, "bold") if tl else 0
    bh = text_height_in(bl, BODY) if bl else 0
    gap = 0.035 if (tl and bl) else 0
    need = PAD + th + gap + bh + PAD
    hh = max(need, min_h) if h is None else h
    assert hh >= need - 1e-6, f"text does not fit: {title!r} {body!r} needs {need:.2f} in, has {hh:.2f}"
    lwv = lw if lw is not None else (1.0 if kind == "held" else 0.7)
    rbox(x, ytop, w, hh, st["fc"], st["ec"], lw=lwv, ls=st["ls"])
    ytext = ytop + (hh - (th + gap + bh)) / 2 if center else ytop + PAD
    cx = x + w / 2 if center else x + PAD
    ha = "center" if center else "left"
    if tl:
        put(tl, cx, ytext, TITLE, "bold", st["tc"], ha)
    if bl:
        put(bl, cx, ytext + th + gap, BODY, "normal", st["tc"], ha)
    return hh


def arrow(p0, p1, lw=0.9, ms=7, z=6):
    a = FancyArrowPatch((p0[0], Y(p0[1])), (p1[0], Y(p1[1])), arrowstyle="-|>", mutation_scale=ms, lw=lw,
                        color=ARROW, shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter", capstyle="butt")
    ax.add_patch(a)


def seg(p0, p1, lw=0.9, z=6):
    ax.plot([p0[0], p1[0]], [Y(p0[1]), Y(p1[1])], color=ARROW, lw=lw, solid_capstyle="butt", zorder=z)


# --------------------------------------------------------------------------------------------------------------
# Column headers
# --------------------------------------------------------------------------------------------------------------
HEADERS = [
    "Dataset",
    "DOME Copilot processing, first development prototype",
    "Evaluation of the prototype",
    "DOME Copilot processing, final system",
    "Evaluation of the final system",
]
for i, htxt in enumerate(HEADERS):
    hl = lines_for(htxt, COLW[i], HEAD, "bold")
    hh = text_height_in(hl, HEAD, "bold")
    assert hh <= HEAD_H - 0.05, f"header too tall: {htxt!r}"
    # text sits on the rule, aligned to its bottom
    put(hl, COLX[i], RULE_Y - 0.045 - hh, HEAD, "bold", S.INK, "left")
    ax.plot([COLX[i], COLX[i] + COLW[i]], [Y(RULE_Y), Y(RULE_Y)], color=RULE, lw=1.6, solid_capstyle="butt", zorder=3)

# --------------------------------------------------------------------------------------------------------------
# Column 1: Dataset
# --------------------------------------------------------------------------------------------------------------
c1x, c1w = COLX[0], COLW[0]
title1 = "Benchmark dataset of 222 publications (PMCID)"
tl1 = lines_for(title1, c1w - 2 * PAD, TITLE, "bold")
th1 = text_height_in(tl1, TITLE, "bold")
MINI_H = 0.2
MINI_GAP = 0.05
main_h = PAD + th1 + 0.07 + 2 * MINI_H + MINI_GAP + PAD
rbox(c1x, T0, c1w, main_h, PANEL_FILL, PANEL_EDGE)
put(tl1, c1x + PAD, T0 + PAD, TITLE, "bold", S.INK)
y_mini = T0 + PAD + th1 + 0.07
for kind, label in (("dev", "30 development"), ("held", "192 held-out")):
    st = style_of(kind)
    rbox(c1x + PAD, y_mini, c1w - 2 * PAD, MINI_H, st["fc"], st["ec"], lw=1.0 if kind == "held" else 0.7, ls=st["ls"], z=3)
    assert S.text_width_pt(label, BODY) < (c1w - 2 * PAD - 0.08) * 72, label
    ax.text(c1x + c1w / 2, Y(y_mini + MINI_H / 2), label, fontsize=BODY, color=st["tc"], ha="center", va="center", zorder=5)
    y_mini += MINI_H + MINI_GAP
main_bottom = T0 + main_h

# two sources of the dataset, with a bracket
SUB_H = 0.34
sub_top = main_bottom + 0.20
bx = c1x + 0.07
seg((bx, main_bottom), (bx, sub_top + SUB_H + 0.10 + SUB_H / 2))
for k, label in enumerate(("Human DOME reports", "PDFs with supplementaries")):
    top = sub_top + k * (SUB_H + 0.10)
    text_box(c1x + 0.20, top, c1w - 0.20, "panel", body=label, h=SUB_H, center=True)
    seg((bx, top + SUB_H / 2), (c1x + 0.20, top + SUB_H / 2))
sub_bottom = sub_top + 2 * SUB_H + 0.10

# --------------------------------------------------------------------------------------------------------------
# Row-1 boxes, centred on one arrow line
# --------------------------------------------------------------------------------------------------------------
Y_MID = T0 + main_h / 2

# column 2
b2 = "The 222 publications"
bl2 = lines_for(b2, COLW[1] - 2 * PAD, BODY)
h2 = max(0.52, text_height_in(bl2, BODY) + 2 * PAD)
top2 = Y_MID - h2 / 2
text_box(COLX[1], top2, COLW[1], "panel", body=b2, h=h2, center=True)

# column 3: manual evaluation of 30 development papers, then the checks
t3 = "30 papers"
b3 = "Manual review by the curator, prototype against human entries"
tl3 = lines_for(t3, COLW[2] - 2 * PAD, TITLE, "bold")
bl3 = lines_for(b3, COLW[2] - 2 * PAD, BODY)
h3 = PAD + text_height_in(tl3, TITLE, "bold") + 0.035 + text_height_in(bl3, BODY) + PAD
top3 = Y_MID - h3 / 2
text_box(COLX[2], top3, COLW[2], "dev", title=t3, body=b3, h=h3)
bottom3 = top3 + h3

b3b = "Qualitative and quantitative findings"
bl3b = lines_for(b3b, COLW[2] - 2 * PAD, BODY)
h3b = max(0.44, text_height_in(bl3b, BODY) + 2 * PAD)
top3b = bottom3 + 0.26
text_box(COLX[2], top3b, COLW[2], "panel", body=b3b, h=h3b, center=True)
arrow((COLX[2] + COLW[2] / 2, bottom3), (COLX[2] + COLW[2] / 2, top3b))
y_checks_mid = top3b + h3b / 2

# the three blind LLM judges rate the same prototype answers; they did not guide the refinement, so this box is fed
# by the prototype outputs only and has no arrow to the final system
topj = top3b + h3b + 0.16
hj = text_box(COLX[2], topj, COLW[2], "dev", title="Same 30 papers",
              body="3 blind LLM judges, agreement with the curator")
y_j = topj + hj / 2
x_p = COLX[1] + COLW[1] / 2
seg((x_p, top2 + h2), (x_p, y_j))
arrow((x_p, y_j), (COLX[2], y_j))

# column 4: final system
b4 = "The 222 publications processed again"
bl4 = lines_for(b4, COLW[3] - 2 * PAD, BODY)
h4 = max(0.52, text_height_in(bl4, BODY) + 2 * PAD)
top4 = Y_MID - h4 / 2
text_box(COLX[3], top4, COLW[3], "panel", body=b4, h=h4, center=True)
bottom4 = top4 + h4

# --------------------------------------------------------------------------------------------------------------
# Column 5: evaluation of the final system, four stacked cards
# --------------------------------------------------------------------------------------------------------------
c5x, c5w = COLX[4], COLW[4]
iw5 = c5w - 2 * PAD
LETTER_W = 0.13
cards = []  # (top, height)


def card(top, letter, title, subs=None, body=None):
    """Panel with a bold title, optional body text and optional inner boxes of kind dev or held."""
    tl = lines_for(title, iw5 - LETTER_W, TITLE, "bold")
    th = text_height_in(tl, TITLE, "bold")
    bl = lines_for(body, iw5, BODY) if body else []
    bh = text_height_in(bl, BODY) if bl else 0
    sub_specs = []
    for kind, stitle, sbody in (subs or []):
        sw = iw5
        stl = lines_for(stitle, sw - 2 * 0.05, BODY, "bold") if stitle else []
        sbl = lines_for(sbody, sw - 2 * 0.05, BODY)
        sh = 0.04 + (text_height_in(stl, BODY, "bold") if stl else 0) + text_height_in(sbl, BODY) + 0.04
        sub_specs.append((kind, stl, sbl, sh))
    total = PAD + th + 0.05 + (bh + 0.04 if bl else 0) + sum(s[3] + 0.05 for s in sub_specs) - (0.05 if sub_specs else 0) + PAD
    st = style_of("panel")
    rbox(c5x, top, c5w, total, st["fc"], st["ec"])
    # letter tag and title
    ax.text(c5x + PAD, Y(top + PAD), letter, fontsize=TITLE, fontweight="bold", color=S.BLUE[600], ha="left", va="top",
            zorder=5)
    put(tl, c5x + PAD + LETTER_W, top + PAD, TITLE, "bold", S.INK)
    y = top + PAD + th + 0.05
    if bl:
        put(bl, c5x + PAD, y, BODY, "normal", S.INK)
        y += bh + 0.04
    for kind, stl, sbl, sh in sub_specs:
        sst = style_of(kind)
        rbox(c5x + PAD, y, iw5, sh, sst["fc"], sst["ec"], lw=1.0 if kind == "held" else 0.7, ls=sst["ls"], z=3)
        yy = y + 0.04
        if stl:
            yy += put(stl, c5x + PAD + 0.05, yy, BODY, "bold", sst["tc"])
        put(sbl, c5x + PAD + 0.05, yy, BODY, "normal", sst["tc"])
        y += sh + 0.05
    return total


CARD_GAP = 0.085
y = T0
spec = [
    ("a", "Blind LLM judges (3)", [("held", None, "192 held-out papers, against human entries")], None),
    ("b", "Similarity metrics", [("held", None, "192 held-out papers, against human entries")], None),
    ("c", "Reproducibility", None, "10 repeated runs on the AlphaFold 2 paper and on each of the 30 development papers"),
    ("d", "Pipeline checks", None, "Answer format, links, text extraction and supplements"),
]
for letter, title, subs, body in spec:
    h_ = card(y, letter, title, subs, body)
    cards.append((y, h_))
    y += h_ + CARD_GAP
stack_bottom = y - CARD_GAP

# --------------------------------------------------------------------------------------------------------------
# Arrows between the stages
# --------------------------------------------------------------------------------------------------------------
# dataset -> prototype -> manual evaluation -> final system
arrow((COLX[0] + COLW[0], Y_MID), (COLX[1], Y_MID))
arrow((COLX[1] + COLW[1], Y_MID), (COLX[2], Y_MID))
arrow((COLX[2] + COLW[2], Y_MID), (COLX[3], Y_MID))

# refinement: from the checks back into the final system
x_ref = COLX[3] + COLW[3] / 2
seg((COLX[2] + COLW[2], y_checks_mid), (x_ref, y_checks_mid))
arrow((x_ref, y_checks_mid), (x_ref, bottom4))
lbl = "Refinement"
lw_ = S.text_width_pt(lbl, BODY, style="italic") / 72
ax.text((COLX[2] + COLW[2] + x_ref) / 2, Y(y_checks_mid - 0.035), lbl, fontsize=BODY, fontstyle="italic", color=S.INK,
        ha="center", va="bottom", zorder=6)

# final system -> evaluation: a trunk with one arrow into each card
x_trunk = COLX[3] + COLW[3] + GAPS[3] * 0.45
mids = [t + h_ / 2 for t, h_ in cards]
seg((COLX[3] + COLW[3], Y_MID), (x_trunk, Y_MID))
seg((x_trunk, min(mids[0], Y_MID)), (x_trunk, mids[-1]))
for m in mids:
    arrow((x_trunk, m), (c5x, m), ms=6)

# --------------------------------------------------------------------------------------------------------------
# Legend: the two box styles, centred under columns 2 to 4 and level with the bottom of the last card
# --------------------------------------------------------------------------------------------------------------
LEG_W, LEG_H, LEG_GAP = 0.26, 0.17, 0.30
entries = [("dev", "Development papers (30)"), ("held", "Held-out papers (192)")]
widths = [LEG_W + 0.07 + S.text_width_pt(lab, BODY) / 72 for _, lab in entries]
total_w = sum(widths) + LEG_GAP * (len(entries) - 1)
area_l, area_r = COLX[1], COLX[3] + COLW[3]
lx = area_l + (area_r - area_l - total_w) / 2
leg_top = stack_bottom - LEG_H
for (kind, label), w_ in zip(entries, widths):
    st = style_of(kind)
    rbox(lx, leg_top, LEG_W, LEG_H, st["fc"], st["ec"], lw=1.0 if kind == "held" else 0.7, ls=st["ls"], z=3)
    ax.text(lx + LEG_W + 0.07, Y(leg_top + LEG_H / 2), label, fontsize=BODY, color=S.INK, ha="left", va="center", zorder=5)
    lx += w_ + LEG_GAP
legend_bottom = leg_top + LEG_H

# --------------------------------------------------------------------------------------------------------------
# Trim the canvas to the content and save
# --------------------------------------------------------------------------------------------------------------
bottom = max(stack_bottom, legend_bottom, sub_bottom) + 0.06
fig.set_size_inches(W, bottom)
ax.set_ylim(0, bottom)
# y values were computed with the provisional height H, so shift the view instead of recomputing
ax.set_ylim(H - bottom, H)
paths = S.save(fig, "Fig3")
print("saved", *paths, sep="\n  ")
print(f"size {W:.3f} x {bottom:.3f} in")
