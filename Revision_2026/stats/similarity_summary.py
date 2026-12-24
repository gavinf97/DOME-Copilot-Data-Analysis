"""Means, spread and quartiles of the text similarity scores (Supplementary Section D and Supplementary Figures 4 and 5).

Input
    results/similarity/lexical.csv and results/similarity/bertscore.csv (stats/similarity.py), and the 30 development papers in
    rerate/evaluation_results_30_corrected.tsv, which are left out of the held-out figures.
Method
    Per metric: the mean over the 21 fields of the field mean, and the mean over the 21 fields of the field standard deviation (n - 1).
    Quartiles are those of the papers with a score for the field. The AlphaFold 2 row is the mean over the fields of PMC8371605.
Output
    results/similarity/similarity.json and .md, results/similarity/per_field.csv, and results/numbers_similarity.tsv (keys sim.*)
Run
    python stats/similarity_summary.py
"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, ROOT, md_table

OUT = RESULTS / "similarity"
METRICS = {"bleu": "BLEU", "rougeL": "ROUGE-L", "meteor": "METEOR", "bertscore": "BERTScore"}
AF2 = "PMC8371605"


def main():
    d = pd.read_csv(OUT / "lexical.csv").merge(pd.read_csv(OUT / "bertscore.csv"), on=["pmcid", "field"], how="outer", validate="one_to_one")
    assert not d.isna().any().any() and d.pmcid.nunique() == 222 and d.field.nunique() == 21
    dev = set(pd.read_csv(ROOT / "rerate" / "evaluation_results_30_corrected.tsv", sep="\t", dtype=str).PMCID)
    assert len(dev) == 30 and AF2 in set(d.pmcid)
    h = d[~d.pmcid.isin(dev)]
    assert h.pmcid.nunique() == 192
    keys = {"sim.papers": 192, "sim.pairs": len(h)}
    res, field_rows = {}, []
    for m, name in METRICS.items():
        g = h.groupby("field")[m]
        af = d[d.pmcid == AF2][m]
        q = g.quantile([.25, .5, .75]).unstack()
        res[name] = {"mean": g.mean().mean(), "sd": g.std().mean(), "field_mean_min": g.mean().min(), "field_mean_max": g.mean().max(),
                     "q1_min": q[.25].min(), "q1_max": q[.25].max(), "q3_min": q[.75].min(), "q3_max": q[.75].max(),
                     "q1_median": q[.25].median(), "q3_median": q[.75].median(),
                     "af2_mean": af.mean(), "af2_fields": len(af), "share_heldout_papers_below_af2": float((h.groupby("pmcid")[m].mean() < af.mean()).mean())}
        for k, v in res[name].items(): keys[f"sim.{m}.{k}"] = f"{v:.3f}" if isinstance(v, float) else v
        for f in q.index:
            field_rows.append({"field": f, "metric": name, "papers": int(g.count()[f]), "mean": round(g.mean()[f], 4), "sd": round(g.std()[f], 4),
                               "q1": round(q.loc[f, .25], 4), "median": round(q.loc[f, .5], 4), "q3": round(q.loc[f, .75], 4)})
    pd.DataFrame(field_rows).to_csv(OUT / "per_field.csv", index=False, lineterminator="\n")
    (OUT / "similarity.json").write_text(json.dumps({"heldout_papers": 192, "pairs": len(h), "metrics": res}, indent=1) + "\n")
    F = lambda x: f"{x:.3f}"
    b = [r for r in field_rows if r["metric"] == "BERTScore"]
    md = ["# Text similarity between the final drafts and the human entries", "",
          f"192 held-out papers, {len(h):,} pairs of texts (a pair needs text on both sides). Each draft is compared with the human entry of the same paper.", "",
          md_table(["Metric", "Mean", "SD", "Field means", "Field lower quartiles", "Field upper quartiles", "AlphaFold 2 paper"],
                   [[n, F(r["mean"]), F(r["sd"]), f'{F(r["field_mean_min"])} to {F(r["field_mean_max"])}', f'{F(r["q1_min"])} to {F(r["q1_max"])}',
                     f'{F(r["q3_min"])} to {F(r["q3_max"])}', F(r["af2_mean"])] for n, r in res.items()]), "",
          "## BERTScore by field", "", md_table(["Field", "Papers", "Mean", "SD", "Q1", "Median", "Q3"],
                                                 [[r["field"], r["papers"]] + [F(r[k]) for k in ("mean", "sd", "q1", "median", "q3")] for r in b]), ""]
    (OUT / "similarity.md").write_text("\n".join(md))
    with (RESULTS / "numbers_similarity.tsv").open("w") as fh:
        fh.write("key\tvalue\tscript\tresult_file\n")
        for k, v in keys.items(): fh.write(f"{k}\t{v}\tstats/similarity_summary.py\tsimilarity/similarity.json\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
