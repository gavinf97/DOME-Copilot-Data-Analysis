"""Extract the text of the main and supplement PDFs of every paper with pdftotext (plain mode).

Input
    The three PDF folders: the 222 registry papers, the 1,012 positives and the 1,012 negatives
    (<PMCID>_main.pdf plus any supplement PDFs per paper folder).
Output
    <out_dir>/<222|pos|neg>/<PMCID>.txt: the main PDF text, then each supplement PDF under "=== SUPPLEMENT: <file> ===".
    <out_dir>/../text_cache_rows.json: one row per paper (characters, pages, supplement PDFs, failures).
    The default out_dir is raw/text (git-ignored), which stats/urls.py reads. Pass another folder to repeat the
    extraction without touching the cache in use, for example to check that it reproduces byte for byte.
Backs in the paper
    The paper text behind the URL check (stats/urls.py), summarised by stats/textcache_summary.py.
Run
    python stats/textcache.py [out_dir]     (needs the pdftotext command; two worker processes)
"""
import json, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import PDF_DIRS, RAW

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else RAW / "text"

def pdftotext(path):
    try:
        r = subprocess.run(["pdftotext", "-q", str(path), "-"], capture_output=True, timeout=180)
        if r.returncode != 0: return None, f"exit {r.returncode}"
        return r.stdout.decode("utf-8", "replace"), None
    except subprocess.TimeoutExpired:
        return None, "timeout"

def do_paper(args):
    key, pmcid = args
    folder = PDF_DIRS[key] / pmcid
    dst = OUT / key / f"{pmcid}.txt"
    pdfs = sorted(f for f in folder.iterdir() if f.suffix.lower() == ".pdf")
    main = [f for f in pdfs if f.name == f"{pmcid}_main.pdf"]
    supp = [f for f in pdfs if f not in main]
    parts, fails, pages, main_chars = [], [], 0, 0
    for f in main + supp:
        txt, err = pdftotext(f)
        if txt is None: fails.append({"file": f.name, "error": err}); continue
        if len(txt.strip()) < 50: fails.append({"file": f.name, "error": "no text layer"})
        if f in supp: parts.append(f"\n=== SUPPLEMENT: {f.name} ===\n")
        else: main_chars = len(txt)
        parts.append(txt); pages += txt.count("\f")
    text = "".join(parts)
    dst.write_text(text, encoding="utf-8")
    return {"set": key, "pmcid": pmcid, "chars": len(text), "main_chars": main_chars, "pages": pages,
            "has_main": bool(main), "n_supp_pdfs": len(supp), "failures": fails}

if __name__ == "__main__":
    jobs = []
    for key, base in PDF_DIRS.items():
        (OUT / key).mkdir(parents=True, exist_ok=True)
        jobs += [(key, p.name) for p in sorted(base.iterdir()) if p.is_dir()]
    print(len(jobs), "papers", flush=True)
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap(do_paper, jobs, chunksize=4)):
            rows.append(r)
            if i % 200 == 0: print(i, flush=True)
    (OUT.parent / "text_cache_rows.json").write_text(json.dumps(rows))
    print("done")
