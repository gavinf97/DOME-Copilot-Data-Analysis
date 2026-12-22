#!/usr/bin/env python3
"""
Supplementary Figure 4.2: BLEU, METEOR and ROUGE-L by DOME field. This figure is copied, not redrawn.

Reads  dome-copilot-paper-2026/figures/v3/supp/s-135-003.png  (the picture of the first draft, 2048 x 1365 pixels,
which is 325 dpi at the 16 cm page width).
Writes dome-copilot-paper-2026/figures/final/SuppFig4_2.png, byte for byte the same image, and a copy next to the
scripts.

Why it is not redrawn. Every label of the picture was read at full size and follows the wording rules: the legend
reads BLEU Score, METEOR and ROUGE-L, the axis reads Score, the four section titles are Dataset, Optimization, Model
and Evaluation, and the 21 field names are the short names of the DOME fields. There is no version label, no dash
apart from the hyphen in ROUGE-L, and no system name.

Two things to know when it sits next to SuppFig4_1 (see suppfig4_1_bertscore.py):
  * the colours of the first draft (blue, orange and red) are not the paper palette, and
  * the first draft was made by the same R script as the old BERTScore figure, which dropped papers without a PubMed
    identifier, so it may show fewer than the 192 held-out papers.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dome_style as S  # noqa: E402

SRC = S.PAPER_FINAL.parent / "v3" / "supp" / "s-135-003.png"
DST = S.PAPER_FINAL / "SuppFig4_2.png"

assert SRC.is_file(), SRC
S.PAPER_FINAL.mkdir(parents=True, exist_ok=True)
S.REPO_COPY.mkdir(parents=True, exist_ok=True)
shutil.copyfile(SRC, DST)
shutil.copyfile(SRC, S.REPO_COPY / DST.name)
print("copied", SRC, "->", DST)
