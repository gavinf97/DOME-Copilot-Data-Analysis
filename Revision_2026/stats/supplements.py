"""Supplement PDFs per paper in the three PDF folders, and what the download scripts do with other file types.

Input
    The PDF folders of the 222, the 1,012 positives and the 1,012 negatives (one folder per PMCID holding
    <PMCID>_main.pdf and the supplement PDFs) and the scripts in the Download_* folders (extensions kept, names dropped).
Output
    results/supplements.md and results/supplements.json
Backs in the paper
    Supplement scope: papers with 0, 1 and 2 or more supplement PDFs per set (222: 114 / 34 / 74; positives:
    823 / 127 / 62; negatives: 912 / 81 / 19), total supplement PDFs, papers without a main PDF (6 negatives), and the
    statement that only PDF supplements were kept (Excel, CSV, Word, zip and text files were dropped and cannot be counted).
Run
    python stats/supplements.py
"""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, PDF_DIRS, md_table, save

names = {"222": "222 registry papers", "pos": "1,012 positives", "neg": "1,012 negatives"}
res, rows, set_level_files = {}, [], set()
for k, base in PDF_DIRS.items():
    set_level_files |= {f.name for f in base.iterdir() if f.is_file()}
    counts, other, nomain = [], 0, []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file()]
        pdfs = [f for f in files if f.suffix.lower() == ".pdf"]
        other += len(files) - len(pdfs)
        if not any(f.name == f"{d.name}_main.pdf" for f in pdfs): nomain.append(d.name)
        counts.append(len([f for f in pdfs if f.name != f"{d.name}_main.pdf"]))
    n = len(counts)
    res[k] = {"papers": n, "supp_0": sum(c == 0 for c in counts), "supp_1": sum(c == 1 for c in counts), "supp_2plus": sum(c >= 2 for c in counts),
              "max_supp_pdfs": max(counts), "total_supp_pdfs": sum(counts), "non_pdf_files_in_folders": other, "papers_without_main_pdf": nomain}
    rows.append([names[k], n, f"{res[k]['supp_0']} ({100*res[k]['supp_0']/n:.1f}%)", f"{res[k]['supp_1']} ({100*res[k]['supp_1']/n:.1f}%)",
                 f"{res[k]['supp_2plus']} ({100*res[k]['supp_2plus']/n:.1f}%)", res[k]["total_supp_pdfs"], len(nomain)])
# what the download scripts do with non-PDF files
dl = {}
for d in DATA.glob("Download_*"):
    for py in d.glob("*.py"):
        t = py.read_text()
        m = re.search(r"KEEP_EXTENSIONS\s*=\s*(\{[^}]*\})", t); r = re.search(r"REMOVE_KWS\s*=\s*(\[[^\]]*\])", t)
        if m or r: dl[d.name] = {"script": py.name, "keep_extensions": m.group(1) if m else None, "drop_filename_keywords": r.group(1) if r else None}
tsvs = [str(p.relative_to(DATA)) for d in DATA.glob("Download_*") for p in d.rglob("*") if p.suffix in (".tsv", ".csv") and "status" in p.name.lower()]
res["download_scripts"] = dl; res["download_status_reports_found"] = tsvs
md = ["# Supplement PDFs per paper", "", "Counted from the paper folders (PDFs other than `<PMCID>_main.pdf`). Reviewer reports and revisions can sit among them in the 222 set, since that set was cleaned by a different script.", "",
      md_table(["Set", "Papers", "0 supplement PDFs", "1", "2 or more", "Total supplement PDFs", "Papers with no main PDF"], rows), "",
      f"Non-PDF files inside the paper folders: {sum(res[k]['non_pdf_files_in_folders'] for k in PDF_DIRS)} "
      f"(the only other file in each set folder is {', '.join(sorted(set_level_files))}).", "",
      "## Non-PDF supplementary files left out", "",
      "No download report TSVs (for example `positive_entries_status.tsv` or `*_TSV_Files/`) exist in the `Download_*` folders; they hold only the scripts, Dockerfiles, notebooks and the input PMCID lists. "
      "The count of non-PDF supplementary files left out cannot therefore be taken from a report. What the scripts show:", ""]
for k, v in dl.items(): md.append(f"- `{k}` / `{v['script']}`: keeps only extensions {v['keep_extensions']}; removes supplement files whose names contain {v['drop_filename_keywords']}.")
md += ["", "Supplementary packages are downloaded as archives from the NCBI OA service and only `.pdf` entries are extracted, so Excel, CSV, Word, zip and text supplements were dropped without a record. "
       "Recounting them needs a fresh query of the OA service (not done here)."]
save("supplements", res, "\n".join(md) + "\n")
print(rows)
