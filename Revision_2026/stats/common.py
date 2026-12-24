"""Shared paths and helpers for the free re-analyses in Revision_2026/stats.

DATA is the root of the public analysis repository (processed JSON, PDF folders, metadata). RESULTS is
Revision_2026/results (committed). RAW is Revision_2026/raw (git-ignored): the pdftotext cache raw/text/<222|pos|neg>,
the Europe PMC XML cache raw/epmc and the R library raw/Rlib. SEED fixes every random choice.
Set names: the files say v0 and v2; the paper says "first development prototype" and "final system".
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent  # the public analysis repo itself
RESULTS = ROOT / "results"
RAW = ROOT / "raw"
SEED = 20261221

JSON_DIR = DATA / "Copilot_Processed_Datasets_JSON"
SETS = {
    "222_v0": JSON_DIR / "Copilot_222_v0_Processed_2025-12-04",
    "222_v2": JSON_DIR / "Copilot_222_v2_Processed_2026-03-02",
    "pos_v0": JSON_DIR / "Copilot_1012_v0_Processed_2026-01-15",
    "pos_v2": JSON_DIR / "Copilot_1012_v2_Pos_Processed_2026-03-02",
    "neg_v2": JSON_DIR / "Copilot_1012_v2_Neg_Processed_2026-03-02",
}
PDF_DIRS = {
    "222": DATA / "DOME_Registry_222_PMCID_PDFs_PMC_Full_Text_and_Supplementary",
    "pos": DATA / "Positive_1012_PDFs_PMCID_Full_Text_and_Supplementary",
    "neg": DATA / "Negative_1012_PDFs_PMCID_Full_Text_and_Supplementary",
}
META_DIR = DATA / "Datasets_Metadata"
META_FILES = {"222": "DOME_Registry_222_Metadata.tsv", "pos": "Positive_1012_Metadata.tsv",
              "neg": "Negative_1012_Metadata.tsv"}
REJECT = "Not a relevant AI or machine learning publication"


def load_set(name):
    """Return {pmcid: {field: value}} for one processed set."""
    out = {}
    for p in sorted(SETS[name].glob("PMC*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def final_drafts():
    """The final-system draft of each of the 222 Registry papers. The 24 files in results/gate_off stand in for their
    files of 2 March 2026, which hold no draft."""
    out = load_set("222_v2")
    for p in sorted((RESULTS / "gate_off").glob("PMC*.json")):
        out[p.stem] = json.loads(p.read_text())
    assert len(out) == 222 and not any(is_rejected(r) for r in out.values())
    return out


def dome_fields(rec):
    return [k for k in rec if not k.startswith("publication/")]


def is_rejected(rec):
    """A paper is gate-rejected if its DOME fields hold the rejection text."""
    return any(isinstance(rec[k], str) and REJECT in rec[k] for k in dome_fields(rec))


def save(name, obj, md):
    """Write results/<name>.json and results/<name>.md."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    (RESULTS / f"{name}.md").write_text(md)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
