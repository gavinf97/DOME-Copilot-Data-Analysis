"""Summarise the paper-text cache: size, pages, supplement PDFs and extraction failures per set.

Input
    raw/text_cache_rows.json, written by stats/textcache.py (one row per paper).
Output
    results/text_cache.md and results/text_cache.json
Backs in the paper
    Supporting numbers for the PDF parsing and supplement points: papers per set, characters and pages per paper,
    papers with supplement PDFs, the 6 negatives without a main PDF and the supplement PDFs without a text layer.
Run
    python stats/textcache_summary.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, md_table, save

rows = json.loads((RAW / "text_cache_rows.json").read_text())
names = {"222": "222 registry papers", "pos": "1,012 positives", "neg": "1,012 negatives"}
out, table, fail_lines = {}, [], []
for k in ("222", "pos", "neg"):
    r = [x for x in rows if x["set"] == k]
    ch = np.array([x["chars"] for x in r]); pg = np.array([x["pages"] for x in r])
    fails = [(x["pmcid"], f) for x in r for f in x["failures"]]
    out[k] = {"papers": len(r), "chars_median": float(np.median(ch)), "chars_q1": float(np.percentile(ch, 25)), "chars_q3": float(np.percentile(ch, 75)),
              "pages_median": float(np.median(pg)), "papers_with_supplement_pdfs": sum(x["n_supp_pdfs"] > 0 for x in r),
              "supplement_pdfs_total": sum(x["n_supp_pdfs"] for x in r), "papers_without_main": sum(not x["has_main"] for x in r),
              "papers_with_zero_chars": sum(x["chars"] < 50 for x in r), "pdf_failures": len(fails),
              "papers_with_failures": len({p for p, _ in fails}), "failures": [{"pmcid": p, **f} for p, f in fails],
              "per_paper": [{k2: x[k2] for k2 in ("pmcid", "chars", "main_chars", "pages", "n_supp_pdfs", "has_main")} for x in r]}
    table.append([names[k], len(r), f"{np.median(ch):,.0f} [{np.percentile(ch,25):,.0f}, {np.percentile(ch,75):,.0f}]", f"{np.median(pg):.0f}",
                  out[k]["papers_with_supplement_pdfs"], out[k]["supplement_pdfs_total"], out[k]["papers_without_main"], out[k]["pdf_failures"]])
    fail_lines += [f"| {k} | {p} | {f['file']} | {f['error']} |" for p, f in fails]
md = ["# Paper text cache (pdftotext, plain mode)", "", "Text of the main PDF followed by each supplement PDF under `=== SUPPLEMENT: <filename> ===`, in `raw/text/<set>/<PMCID>.txt` (git-ignored). "
      "Pages are counted from form feeds. A failure is a non-zero exit, a timeout, or a PDF with under 50 characters of text (no text layer).", "",
      md_table(["Set", "Papers", "Characters, median [IQR]", "Median pages", "Papers with supplement PDFs", "Supplement PDFs", "Papers without main PDF", "PDF failures"], table), ""]
if fail_lines: md += ["## Failures", "", "| Set | PMCID | File | Error |", "|---|---|---|---|"] + fail_lines
else: md.append("No extraction failures.")
save("text_cache", out, "\n".join(md) + "\n")
print(table)
