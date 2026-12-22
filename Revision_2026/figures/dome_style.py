"""
Shared look for the figures of the DOME Copilot revision paper.

Every figure script in this folder imports this module, so that all figures use one palette, one typeface,
one page width and one way of saving. It reads no data.

Palette. The colours come from the documented blue, orange and grey steps of the dataviz skill palette and were
checked with its validator (light surface #ffffff, all pairs, because the four rating colours always sit side by
side in a legend):
    DOME Copilot better   #1757ac  dark blue     sufficient, shade 1
    Tie at high quality   #6aabf1  light blue    sufficient, shade 2
    Human better          #f47230  orange        contrasting hue
    Tie at low quality    #757575  grey          always at the far end of each bar
Worst pair of the four: normal vision 17.7 (floor 15), protanopia and deuteranopia 12.7 (target 8). The grey fails
the validator's chroma floor by design, because it is the neutral class. The light blue and the orange are below
3:1 against white, so every use of them carries a visible text label (the relief rule of the skill).

Other figures take their single-series colour from the same documented set (green #008a17 for BERTScore) and their
structure from the blue ramp, the inks and the greys below.

Wording rules checked on every text of a figure by lint_figure(): no "v0", "v1" or "v2", no "version", no en or em
dash, no unnamed systems, and no text under 7 pt at the final size.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# Where things live
# ----------------------------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PAPER_FINAL = Path("/home/gavinfarrell/PhD_Code/dome-copilot-paper-2026/figures/final")
REPO_COPY = HERE / "final"  # copy of the outputs that is committed with the scripts
DATA_ROOT = HERE.parent.parent  # DOME-Copilot-Data-Analysis

# ----------------------------------------------------------------------------------------------------------------
# Page geometry and type
# ----------------------------------------------------------------------------------------------------------------
FIG_W_CM = 16.0
FIG_W_IN = FIG_W_CM / 2.54  # 6.30 in, the width of every figure
MIN_PT = 7.0  # smallest text at final size


def _first_font(candidates):
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in have:
            return name
    return "DejaVu Sans"


# Liberation Sans has the metrics of Arial; the SVG gets Arial and Helvetica as fallbacks (see save)
FONT = _first_font(["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"])
FONT_STACK = [FONT]

# ----------------------------------------------------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"  # primary text
INK2 = "#666666"  # secondary text: axis ticks and titles, notes
GRID = "#e7e7e7"  # hairline grid
AXIS = "#c2c2c2"  # baseline and axis lines
PLANE = "#f9f9f9"

# Blue ramp of the skill palette (sequential steps 100 to 700)
BLUE = {
    100: "#cce3fd", 150: "#b6d5f8", 200: "#9dc8f7", 250: "#84b9f3", 300: "#6aabf1", 350: "#519ced",
    400: "#338ced", 450: "#257de0", 500: "#2370cd", 550: "#1b64be", 600: "#1757ac", 650: "#0f4a96", 700: "#0e3d7e",
}
ORANGE = "#f47230"  # categorical slot 2
GREEN = "#008a17"  # categorical slot 6, used for BERTScore
GREY = "#757575"

# The four ratings of the manual review rubric. The order is the stacking order in every bar: the two sufficient
# ratings first (two shades of one hue), then human better (contrasting hue), then the low-quality tie in grey.
RATING_ORDER = ["copilot_better", "tie_high", "human_better", "tie_low"]
RATING = {
    "copilot_better": {"label": "DOME Copilot better", "color": BLUE[600], "text": "#ffffff"},
    "tie_high": {"label": "Tie at high quality", "color": BLUE[300], "text": INK},
    "human_better": {"label": "Human better", "color": ORANGE, "text": INK},
    "tie_low": {"label": "Tie at low quality", "color": GREY, "text": "#ffffff"},
}
# Codes used in the review logs (Rank column of evaluation_results.tsv): A is the human entry, B is DOME Copilot.
RANK_TO_RATING = {"B_Better": "copilot_better", "Tie_High": "tie_high", "A_Better": "human_better", "Tie_Low": "tie_low"}

# DOME fields in the order of the DOME schema, grouped by section (publication fields are not rated here)
SECTIONS = [
    ("Dataset", "dataset", ["provenance", "splits", "redundancy", "availability"]),
    ("Optimization", "optimization", ["algorithm", "meta", "encoding", "parameters", "features", "fitting",
                                        "regularization", "config"]),
    ("Model", "model", ["interpretability", "output", "duration", "availability"]),
    ("Evaluation", "evaluation", ["method", "measure", "comparison", "confidence", "availability"]),
]
FIELD_ORDER = [f"{key}/{f}" for _, key, fields in SECTIONS for f in fields]  # 21 field ids


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def wash(color: str, alpha: float, base: str = SURFACE) -> str:
    """The colour at the given opacity over the base, as an opaque hex (for fills that must not show through)."""
    c, b = hex_to_rgb(color), hex_to_rgb(base)
    return "#" + "".join(f"{round((alpha * x + (1 - alpha) * y) * 255):02x}" for x, y in zip(c, b))


# ----------------------------------------------------------------------------------------------------------------
# Matplotlib setup
# ----------------------------------------------------------------------------------------------------------------
def setup() -> None:
    mpl.rcParams.update({
        "font.family": FONT_STACK,
        "font.size": MIN_PT,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": MIN_PT,
        "ytick.labelsize": MIN_PT,
        "legend.fontsize": MIN_PT,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.solid_capstyle": "round",
        "svg.fonttype": "none",  # keep text as text in the SVG
        "svg.hashsalt": "dome-copilot",  # stable ids, so a re-run gives the same file
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


# ----------------------------------------------------------------------------------------------------------------
# Text measuring, used to wrap and to fit text inside boxes of a schematic
# ----------------------------------------------------------------------------------------------------------------
_measure_canvas = FigureCanvasAgg(Figure(dpi=72))
_measure_renderer = _measure_canvas.get_renderer()


def fontprops(size: float, weight: str = "normal", style: str = "normal") -> FontProperties:
    return FontProperties(family=FONT_STACK, size=size, weight=weight, style=style)


def text_width_pt(s: str, size: float, weight: str = "normal", style: str = "normal") -> float:
    w, _h, _d = _measure_renderer.get_text_width_height_descent(s, fontprops(size, weight, style), ismath=False)
    return w  # 72 dpi, so pixels are points


def _wrap_greedy(para: str, max_width_pt: float, size: float, weight: str, style: str) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in para.split(" "):
        trial = word if not cur else cur + " " + word
        if cur and text_width_pt(trial, size, weight, style) > max_width_pt:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return lines


def wrap(s: str, max_width_pt: float, size: float, weight: str = "normal", style: str = "normal",
         balance: bool = True) -> list[str]:
    """Word wrap of s into lines no wider than max_width_pt. Newlines in s are kept. With balance, the lines are
    made about equally long (the narrowest width that keeps the same number of lines), so no word is left alone."""
    out: list[str] = []
    for para in s.split("\n"):
        lines = _wrap_greedy(para, max_width_pt, size, weight, style)
        if balance and len(lines) > 1:
            n = len(lines)
            lo = max(text_width_pt(w, size, weight, style) for w in para.split(" "))
            hi = max_width_pt
            for _ in range(24):
                mid = (lo + hi) / 2
                if len(_wrap_greedy(para, mid, size, weight, style)) <= n:
                    hi = mid
                else:
                    lo = mid
            lines = _wrap_greedy(para, hi + 0.01, size, weight, style)
        out += lines
    return out


# ----------------------------------------------------------------------------------------------------------------
# Bars with a square baseline end and a rounded data end, for axes whose units are inches (equal x and y scale)
# ----------------------------------------------------------------------------------------------------------------
def rounded_bar(ax, x0, y0, x1, y1, color, end: str = "right", radius: float = 0.04, zorder: int = 3):
    """Draw a bar between (x0, y0) and (x1, y1). end is the side of the data end: 'right' or 'top'. The baseline end
    is square and the two corners of the data end are rounded."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    xa, xb = min(x0, x1), max(x0, x1)
    ya, yb = min(y0, y1), max(y0, y1)
    r = max(0.0, min(radius, (xb - xa) / 2, (yb - ya) / 2))
    k = 0.5523 * r
    M, L, C, Z = MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CLOSEPOLY
    if end == "right":
        v = [(xa, ya), (xb - r, ya), (xb - r + k, ya), (xb, ya + r - k), (xb, ya + r), (xb, yb - r),
             (xb, yb - r + k), (xb - r + k, yb), (xb - r, yb), (xa, yb), (xa, ya)]
    elif end == "top":
        v = [(xa, ya), (xb, ya), (xb, yb - r), (xb, yb - r + k), (xb - r + k, yb), (xb - r, yb), (xa + r, yb),
             (xa + r - k, yb), (xa, yb - r + k), (xa, yb - r), (xa, ya)]
    else:
        raise ValueError(end)
    codes = [M, L, C, C, C, L, C, C, C, L, Z] if end == "right" else [M, L, L, C, C, C, L, C, C, C, Z]
    patch = PathPatch(MPath(v, codes), fc=color, ec="none", lw=0, zorder=zorder)
    ax.add_patch(patch)
    return patch


# ----------------------------------------------------------------------------------------------------------------
# Wording and size checks, then saving
# ----------------------------------------------------------------------------------------------------------------
_BANNED = [
    (re.compile(r"\bv\d\b"), "version label such as v0, v1 or v2 (lower case; model names such as V4 are allowed)"),
    (re.compile(r"version", re.I), "the word version"),
    (re.compile("[\u2012\u2013\u2014\u2015\u2212]"), "dash or minus sign (use a hyphen, or the word to for a range)"),
]

# Names that must not appear in a figure are kept in a local, untracked file, one name per line (lines starting with
# # are comments). The check is skipped when the file is absent.
_NAMES_FILE = Path(__file__).resolve().parent / ".lint_names.txt"
if _NAMES_FILE.exists():
    _names = [n.strip() for n in _NAMES_FILE.read_text(encoding="utf-8").splitlines() if n.strip() and not n.startswith("#")]
    if _names:
        _BANNED.append((re.compile("|".join(re.escape(n) for n in _names), re.I), "name that must not appear"))


def lint_texts(texts) -> list[str]:
    problems = []
    for s in texts:
        for rx, what in _BANNED:
            if rx.search(s):
                problems.append(f"{what}: {s!r}")
    return problems


def lint_figure(fig, min_pt: float = MIN_PT) -> None:
    """Raise if any visible text breaks the wording rules or is smaller than min_pt at the final size."""
    problems = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not s.strip() or not t.get_visible():
            continue
        problems += lint_texts([s])
        if t.get_fontsize() < min_pt - 1e-6:
            problems.append(f"text under {min_pt} pt ({t.get_fontsize():.1f} pt): {s!r}")
    if problems:
        raise ValueError("figure lint failed:\n  " + "\n  ".join(problems))


def _patch_svg_fonts(path: Path) -> None:
    """Give the SVG text a fallback list, so a viewer without Liberation Sans still gets a sans face."""
    txt = path.read_text(encoding="utf-8")
    txt = txt.replace("'Liberation Sans'", "'Liberation Sans', Arial, Helvetica, sans-serif")
    path.write_text(txt, encoding="utf-8")


def save(fig, stem: str, mirror: bool = True) -> list[Path]:
    """Save stem.svg, stem.pdf and stem.png (300 dpi) to the paper figures folder, and copy them next to the
    scripts for the commit. The page width is not changed by tight cropping."""
    lint_figure(fig)
    PAPER_FINAL.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("svg", "pdf", "png"):
        p = PAPER_FINAL / f"{stem}.{ext}"
        meta = {"svg": {"Date": None, "Creator": "DOME Copilot figure script"},
                "pdf": {"CreationDate": None, "ModDate": None, "Creator": "DOME Copilot figure script"},
                "png": {"Software": "DOME Copilot figure script"}}[ext]
        fig.savefig(p, dpi=300, metadata=meta)
        if ext == "svg":
            _patch_svg_fonts(p)
        out.append(p)
    if mirror:
        REPO_COPY.mkdir(parents=True, exist_ok=True)
        for p in out:
            shutil.copy2(p, REPO_COPY / p.name)
    return out
