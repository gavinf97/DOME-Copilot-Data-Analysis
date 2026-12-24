"""Extraction check: Europe PMC full-text XML against the text of the PDFs from pypdf, pdftotext and, when installed, pypdfium2.

Input
    30 papers of the 192-paper holdout (the 222 minus the 30 human-evaluated papers), pinned in SAMPLE: the first 30 in
    random order (seed 20261221) that returned usable full-text XML from the Europe PMC REST service on the day of the
    draw. The XML is cached in raw/epmc/<PMCID>.xml (git-ignored), so a rerun needs no network when the cache is complete.
    The main PDF of each paper is parsed with pypdf and with pdftotext, and with pypdfium2 when that package is importable
    (pip install --target raw/pylib pypdfium2; raw/ is git-ignored).
Reference
    XML paragraphs outside figures and tables plus section titles (citation marks removed); table cells for the tables.
Measures (median [IQR] over papers)
    Token recall (share of XML word tokens found in the PDF text), the same after joining hyphenated line breaks,
    share of XML sentences found intact, share of XML table cells found, and hyphenation splits per paper.
Output
    results/extraction.md and results/extraction.json
Backs in the paper
    PDF text quality: token recall pypdf 98.4%, pdftotext 99.6%; sentences intact 45.7% and 70.1%; table cells 100%;
    pypdf hyphenation splits median 52 a paper against none for pdftotext; the same measures for pypdfium2.
Run
    python stats/extraction.py     (needs httpx, pypdf, numpy, pandas and the pdftotext command; pypdfium2 is optional)
"""
import re, subprocess, sys, time, unicodedata, logging
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import httpx, numpy as np, pandas as pd
from pypdf import PdfReader
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, PDF_DIRS, RAW, SEED, load_set, md_table, save

sys.path.append(str(RAW / "pylib"))   # optional packages installed with pip --target
try:
    import pypdfium2
except ImportError:
    pypdfium2 = None

try:  # pypdf 7 caps the parsing work per content stream; a few figure-heavy pages exceed the default
    from pypdf import overwrite_configuration
    overwrite_configuration(stream_parsing_work_maximum_count=100_000_000)
except ImportError:
    pass
logging.getLogger("pypdf").setLevel(logging.ERROR)
CACHE = RAW / "epmc"; CACHE.mkdir(exist_ok=True)
URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
UA = {"User-Agent": "research-script/0.1 (polite, one request per second)"}

# The sample, pinned so that a rerun measures the same papers. It was drawn on 21 Dec 2026: the 192-paper holdout in
# random order (seed 20261221), the first 30 papers with usable full-text XML, 35 papers tried. Two papers that failed
# to download on that day (PMC7333383, PMC11512451) return XML now; they stay out of the sample.
SAMPLE = ["PMC10659119", "PMC6214550", "PMC6457539", "PMC10483879", "PMC10783149", "PMC7520974", "PMC6036855",
          "PMC7876317", "PMC6664791", "PMC12087453", "PMC11299106", "PMC12080225", "PMC4315436", "PMC7845959",
          "PMC5976622", "PMC11816797", "PMC6732622", "PMC8192578", "PMC11734293", "PMC2660303", "PMC7493359",
          "PMC8668950", "PMC7648120", "PMC10174551", "PMC7237030", "PMC5550971", "PMC7794018", "PMC6242780",
          "PMC7751093", "PMC10316696"]
TRIED_IN_DRAW = 35

def fetch(client, pmcid):
    f = CACHE / f"{pmcid}.xml"
    if f.exists(): return f.read_text() or None
    for attempt in range(4):
        time.sleep(1.0)
        try:
            r = client.get(URL.format(pmcid), headers=UA, timeout=60)
        except httpx.HTTPError: continue
        if r.status_code == 200 and r.text.lstrip().startswith("<"): f.write_text(r.text); return r.text
        if r.status_code == 404: f.write_text(""); return None
        time.sleep(3 * (attempt + 1))
    return None  # not cached: retried on the next run

def itertext_skip(el, skip_tags, drop_bibr=True):
    """Text of el without table-wrap, fig, and bibliography citation marks."""
    out = [el.text or ""]
    for ch in el:
        drop = ch.tag in skip_tags or (drop_bibr and ch.tag == "xref" and ch.get("ref-type") == "bibr")
        if not drop: out.append(itertext_skip(ch, skip_tags, drop_bibr))
        out.append(ch.tail or "")
    return "".join(out)

def parse_xml(xml):
    root = ET.fromstring(xml)
    body = root.find(".//body")
    skip = {"table-wrap", "fig", "supplementary-material", "table-wrap-group", "disp-formula"}
    paras, titles, cells = [], [], []
    for sec in body.iter("sec"):
        t = sec.find("title")
        if t is not None: titles.append("".join(t.itertext()))
    def walk(el):
        for ch in el:
            if ch.tag in skip: continue
            if ch.tag == "p": paras.append(itertext_skip(ch, skip))
            else: walk(ch)
    walk(body)
    for tw in body.iter("table-wrap"):
        for c in tw.iter():
            if c.tag in ("td", "th"):
                cells.append("".join(c.itertext()))
    return paras, titles, cells

def norm(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()
def squash(s): return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).lower()
def toks(s): return re.findall(r"\w+", unicodedata.normalize("NFKC", s).lower())
def dehyph(s): return re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", s)
HYPH = re.compile(r"[A-Za-z]-\n[a-z]")

def pdf_texts(pdf):
    t_pypdf = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    t_poppler = subprocess.run(["pdftotext", "-q", str(pdf), "-"], capture_output=True, timeout=180).stdout.decode("utf-8", "replace")
    texts = {"pypdf": t_pypdf, "pdftotext": t_poppler}
    if pypdfium2 is not None:
        doc = pypdfium2.PdfDocument(str(pdf))
        texts["pypdfium2"] = "\n".join(page.get_textpage().get_text_range() for page in doc).replace("\r\n", "\n")
        doc.close()
    return texts

def measure(paras, titles, cells, text):
    xml_tok = Counter(t for s in paras + titles for t in toks(s))
    def recall(text_):
        pt = Counter(toks(text_)); tot = sum(xml_tok.values())
        return sum(min(c, pt[t]) for t, c in xml_tok.items()) / tot if tot else float("nan")
    ct = [norm(c) for c in cells if len(norm(c)) > 0]; sq = squash(text)
    cells_found = [squash(c) in sq for c in ct]; long_ = [squash(c) in sq for c in ct if len(squash(c)) >= 4]
    nt = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).lower()
    sents = [norm(s) for p in paras for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", re.sub(r"\s+", " ", p.strip())) if len(norm(s)) >= 20]
    sf = [s in nt for s in sents]
    return {"token_recall": recall(text), "token_recall_dehyphenated": recall(dehyph(text)),
            "table_cell_recall": float(np.mean(cells_found)) if cells_found else None, "n_cells": len(ct),
            "table_cell_recall_ge4chars": float(np.mean(long_)) if long_ else None,
            "sentence_intact": float(np.mean(sf)) if sf else None, "n_sentences": len(sents),
            "hyphenation_splits": len(HYPH.findall(text)), "chars": len(text)}

if __name__ == "__main__":
    t222 = set(load_set("222_v2"))
    thirty = set(pd.read_csv(DATA / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "30_papers_metadata.tsv", sep="\t").PMCID)
    assert len(thirty & t222) == 30
    holdout = sorted(t222 - thirty)
    assert len(SAMPLE) == 30 and set(SAMPLE) <= set(holdout)
    rows = []
    with httpx.Client(follow_redirects=True) as client:
        for i, p in enumerate(SAMPLE, 1):
            xml = fetch(client, p)
            if xml is None: sys.exit(f"no usable Europe PMC full-text XML for {p} (cache raw/epmc and service)")
            paras, titles, cells = parse_xml(xml)
            texts = pdf_texts(PDF_DIRS["222"] / p / f"{p}_main.pdf")
            for parser, text in texts.items():
                rows.append({"pmcid": p, "parser": parser, "n_xml_paragraphs": len(paras), "n_xml_titles": len(titles), **measure(paras, titles, cells, text)})
            print(i, p, flush=True)
    df = pd.DataFrame(rows)
    out = {"holdout_size": len(holdout), "papers_tried": TRIED_IN_DRAW, "papers_used": SAMPLE, "seed": SEED, "per_paper": rows, "summary": {}}
    cols = ["token_recall", "token_recall_dehyphenated", "table_cell_recall", "table_cell_recall_ge4chars", "sentence_intact", "hyphenation_splits"]
    for parser, g in df.groupby("parser"):
        out["summary"][parser] = {c: {"median": float(g[c].median()), "q1": float(g[c].quantile(.25)), "q3": float(g[c].quantile(.75)), "n": int(g[c].notna().sum())} for c in cols}
        out["summary"][parser]["hyphenation_splits_total"] = int(g.hyphenation_splits.sum())
    def f(s, c, pct=True):
        v = s[c]; k = 100 if pct else 1
        return f"{k*v['median']:.1f} [{k*v['q1']:.1f}, {k*v['q3']:.1f}]" if pct else f"{v['median']:.0f} [{v['q1']:.0f}, {v['q3']:.0f}]"
    P = [p for p in ("pypdf", "pdftotext", "pypdfium2") if p in out["summary"]]
    md = ["# Extraction check: Europe PMC XML vs PDF text", "",
          f"Papers: {len(SAMPLE)} of the {len(holdout)}-paper holdout (222 minus the 30 human-evaluated), random order with seed {SEED}, first {len(SAMPLE)} that returned usable full-text XML ({TRIED_IN_DRAW} tried); the sample is pinned in the script. "
          "XML reference = paragraphs outside figures and tables, plus section titles (bibliography citation marks removed); tables = table cells. PDF text = the main PDF only. "
          "Token recall = multiset share of XML word tokens (\\w+, lowercased) found in the PDF text. Sentences = XML paragraphs split at sentence ends, 20+ characters, found as an exact substring after NFKC, lowercasing and whitespace collapsing. "
          "Cells = non-empty XML table cells found as a substring after removing all whitespace. Hyphenation splits = line-end hyphen followed by a lowercase letter on the next line. Values are median [IQR] over papers, in %, except splits (count per paper).", "",
          md_table(["Measure"] + P, [["Token recall, %"] + [f(out["summary"][p], "token_recall") for p in P],
                                      ["Token recall after joining hyphenated line breaks, %"] + [f(out["summary"][p], "token_recall_dehyphenated") for p in P],
                                      ["Sentences found intact, %"] + [f(out["summary"][p], "sentence_intact") for p in P],
                                      ["Table cells found, % (all non-empty)"] + [f(out["summary"][p], "table_cell_recall") for p in P],
                                      ["Table cells found, % (4+ characters)"] + [f(out["summary"][p], "table_cell_recall_ge4chars") for p in P],
                                      ["Hyphenation splits per paper"] + [f(out["summary"][p], "hyphenation_splits", False) for p in P],
                                      ["Hyphenation splits, total"] + [out["summary"][p]["hyphenation_splits_total"] for p in P]]), "",
          f"Papers without any table cells in the XML are left out of the cell rows. Papers used: {', '.join(SAMPLE)}.", ""]
    save("extraction", out, "\n".join(md))
    print(out["summary"])
