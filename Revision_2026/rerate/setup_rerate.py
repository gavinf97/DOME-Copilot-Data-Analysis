"""Set up the re-rating of the two papers whose human side was wrong in the 30-paper evaluation.

Why
    In Human_30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs the files PMC2752621_human.json (PineSAP) and
    PMC3967921_human.json (Cdx2 ChIP-seq) hold Registry text about other papers (stats/check_human_side.py). The Copilot
    side and the PDFs of both papers are right. The two papers are rated again against their own Registry entries.
What it does
    1. Checks the conversion: the flattened Registry entry of a paper with a correct file (PMC4289375) must equal its
       existing _human.json on the 21 DOME fields. Stops otherwise.
    2. Writes raw/rerate_source/<PMCID>/ (git-ignored): <PMCID>_human.json from the paper's own Registry entry, and the
       original _copilot.json and PDFs copied unchanged.
    3. Seeds rerate/rerate_results.tsv with the ratings that stay valid: fields whose old human text equals the
       paper's own entry (2 fields of PMC3967921). Never overwrites an existing rerate_results.tsv.
The original evaluation_results.tsv is only read, never written.
Run
    python3 -I Revision_2026/rerate/setup_rerate.py
    python3 -I Revision_2026/rerate/rerate_app.py        (the rating window; saves to rerate/rerate_results.tsv)
"""
import json, shutil, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Human_30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs"
EVAL = ROOT / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv"
REVIEWS = ROOT / "DOME_Registry_Human_Reviews_258_20260205.json"
OUT_SRC = ROOT / "Revision_2026" / "raw" / "rerate_source"
OUT_TSV = ROOT / "Revision_2026" / "rerate" / "rerate_results.tsv"
PAPERS = ["PMC2752621", "PMC3967921"]
CHECK = "PMC4289375"
SECTIONS = ("publication", "dataset", "optimization", "model", "evaluation")


def squeeze(s): return " ".join(str(s).split())


def flatten(entry):
    out = {}
    for sec in SECTIONS:
        for k, v in (entry.get(sec) or {}).items():
            out[f"{sec}/{k}"] = "" if v is None else v
    return out


entries = json.loads(REVIEWS.read_text())
own = {e["publication"]["pmcid"]: e for e in entries if isinstance(e["publication"].get("pmcid"), str)}

# 1. conversion check on a paper whose file is right
old = json.loads((SRC / CHECK / f"{CHECK}_human.json").read_text())
new = flatten(own[CHECK])
dome = [k for k in old if k.split("/")[0] in SECTIONS[1:] and not k.endswith(("/done", "/skip"))]
bad = [k for k in dome if squeeze(old.get(k, "")) != squeeze(new.get(k, ""))]
if len(dome) != 21 or bad:
    sys.exit(f"conversion check failed for {CHECK}: {len(dome)} fields, differing {bad}")
print(f"conversion check ok: {CHECK}, 21 of 21 DOME fields equal")

# 2. corrected source folders
for p in PAPERS:
    d = OUT_SRC / p
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{p}_human.json").write_text(json.dumps(flatten(own[p]), indent=2, ensure_ascii=False))
    for f in (SRC / p).iterdir():
        if not f.name.endswith("_human.json"):
            shutil.copy2(f, d / f.name)
    print(p, "->", d, sorted(x.name for x in d.iterdir()))

# 3. seed the ratings that stay valid
ev = pd.read_csv(EVAL, sep="\t", dtype=str, keep_default_na=False)
ev = ev[ev.PMCID.isin(PAPERS) & ~ev.Field.str.startswith("publication/") & (ev.Rank != "")]
keep = ev[[squeeze(r.Value_A_Human) == squeeze(flatten(own[r.PMCID]).get(r.Field, "")) for r in ev.itertuples()]]
print("ratings kept (old human text equals the paper's own entry):", list(zip(keep.PMCID, keep.Field)))
print("fields to rate again:", 21 * len(PAPERS) - len(keep))
if OUT_TSV.exists():
    print(f"{OUT_TSV} exists, left unchanged")
else:
    keep.to_csv(OUT_TSV, sep="\t", index=False)
    print("seeded", OUT_TSV, len(keep), "rows")
