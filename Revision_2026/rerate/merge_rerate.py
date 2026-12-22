"""Build the corrected 30-paper rating file after the re-rating of PMC2752621 and PMC3967921.

Input
    Human_30_Copilot_vs_Human_Evaluations_Interface/evaluation_results.tsv  original ratings (read only)
    Revision_2026/rerate/rerate_results.tsv                                  new ratings of the two papers (21 fields each)
Output
    Revision_2026/rerate/evaluation_results_30_corrected.tsv: the original rows of the other 28 papers and, for the two
    papers, the 21 re-rated DOME fields (their old rows are dropped, publication/* rows included). Same columns.
Stops if either paper does not have all 21 DOME fields rated with a valid rank.
Run
    python3 -I Revision_2026/rerate/merge_rerate.py
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv"
NEW = ROOT / "Revision_2026" / "rerate" / "rerate_results.tsv"
OUT = ROOT / "Revision_2026" / "rerate" / "evaluation_results_30_corrected.tsv"
PAPERS = ["PMC2752621", "PMC3967921"]
RANKS = {"A_Better", "B_Better", "Tie_High", "Tie_Low"}

orig = pd.read_csv(ORIG, sep="\t", dtype=str, keep_default_na=False)
new = pd.read_csv(NEW, sep="\t", dtype=str, keep_default_na=False)
new = new[new.PMCID.isin(PAPERS) & ~new.Field.str.startswith("publication/")]
dome = sorted(set(orig[~orig.Field.str.startswith("publication/")].Field))
assert len(dome) == 21
for p in PAPERS:
    g = new[new.PMCID == p]
    missing = sorted(set(dome) - set(g[g.Rank.isin(RANKS)].Field))
    if missing or g.Field.duplicated().any():
        sys.exit(f"{p}: not finished, {len(missing)} fields without a valid rating: {missing}")
out = pd.concat([orig[~orig.PMCID.isin(PAPERS)], new[orig.columns]], ignore_index=True)
out.to_csv(OUT, sep="\t", index=False)
d = out[~out.Field.str.startswith("publication/") & out.Rank.isin(RANKS)]
print(f"wrote {OUT}: {d.PMCID.nunique()} papers, {len(d)} DOME ratings")
print(new.groupby("PMCID").Rank.value_counts().unstack(fill_value=0).to_string())
