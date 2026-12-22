"""Relevance gate of the final system (v2): which papers it lets through and which it rejects.

Input
    Processed v2 JSON of the 222 registry papers, the 1,012 positives and the 1,012 negatives
    (Copilot_Processed_Datasets_JSON/*_v2_*) and Datasets_Metadata/*.tsv for titles and journals.
    A paper counts as rejected when its DOME fields hold the gate's rejection text.
    The 222 and the 1,012 positives should pass, the 1,012 negatives should be rejected.
    The 95% CIs of MCC and F1 are percentile intervals from 10,000 bootstrap resamples (seed 20261221) that resample the positives
    and the negatives separately, because the size of each class is fixed by design.
Output
    results/gate.md and results/gate.json
    results/negatives_passed_sample100.tsv: a random 100 of the negatives that passed (seed 20261221), for labelling.
Backs in the paper
    Gate sensitivity (1,012 positives, the 222, pooled), specificity on the 1,012 negatives, precision, NPV, F1 and MCC
    with Wilson 95% CIs, and the list of 38 falsely rejected papers (24 of the 222, 14 of the positives).
Run
    python stats/gate.py
"""
import math, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
sys.path.insert(0, str(Path(__file__).parent))
from common import META_DIR, META_FILES, REJECT, RESULTS, ROOT, SEED, is_rejected, load_set, md_table, save

meta = {k: pd.read_csv(META_DIR / v, sep="\t", dtype=str).set_index("pmcid") for k, v in META_FILES.items()}
sets = {"222": load_set("222_v2"), "pos": load_set("pos_v2"), "neg": load_set("neg_v2")}
rej = {k: {p: is_rejected(r) for p, r in v.items()} for k, v in sets.items()}

def wilson(k, n):
    if n == 0: return [None, None]
    lo, hi = proportion_confint(k, n, method="wilson"); return [float(lo), float(hi)]
def rate(k, n): return {"k": int(k), "n": int(n), "rate": k / n if n else None, "wilson95": wilson(k, n)}

def mcc_f1(tp, fn, tn, fp):
    """MCC and F1 of a 2 x 2 table (arrays work too)."""
    return (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), 2 * tp / (2 * tp + fp + fn)

def bootstrap_ci(tp, fn, tn, fp, B=10_000):
    """95% percentile CIs of MCC and F1, resampling the positives and the negatives separately."""
    rng = np.random.default_rng(SEED)
    pos, neg = tp + fn, tn + fp
    t = rng.binomial(pos, tp / pos, size=B); u = rng.binomial(neg, tn / neg, size=B)
    mcc, f1 = mcc_f1(t, pos - t, u, neg - u)
    return [float(x) for x in np.percentile(mcc, [2.5, 97.5])], [float(x) for x in np.percentile(f1, [2.5, 97.5])]

counts = {k: {"n": len(v), "rejected": sum(v.values()), "passed": len(v) - sum(v.values())} for k, v in rej.items()}
pos_pass = counts["pos"]["passed"]; c222_pass = counts["222"]["passed"]; neg_rej = counts["neg"]["rejected"]; neg_pass = counts["neg"]["passed"]
TP = pos_pass + c222_pass; FN = counts["pos"]["rejected"] + counts["222"]["rejected"]
TN = neg_rej; FP = neg_pass
f1 = 2 * TP / (2 * TP + FP + FN)
mcc = (TP * TN - FP * FN) / math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
metrics = {"sensitivity_positives": rate(pos_pass, counts["pos"]["n"]), "sensitivity_222": rate(c222_pass, counts["222"]["n"]),
           "sensitivity_pooled": rate(TP, TP + FN), "specificity_negatives": rate(TN, TN + FP),
           "precision_pooled": rate(TP, TP + FP), "npv_pooled": rate(TN, TN + FN),
           "f1_pooled": f1, "mcc_pooled": mcc, "confusion_pooled": {"TP": TP, "FN": FN, "TN": TN, "FP": FP}}
metrics["mcc_pooled_ci95"], metrics["f1_pooled_ci95"] = bootstrap_ci(TP, FN, TN, FP)
# positives only (1,012 positives against 1,012 negatives)
TPp, FNp = pos_pass, counts["pos"]["rejected"]
metrics["positives_vs_negatives_only"] = {
    "precision": rate(TPp, TPp + FP), "npv": rate(TN, TN + FNp),
    "f1": 2 * TPp / (2 * TPp + FP + FNp),
    "mcc": (TPp * TN - FP * FNp) / math.sqrt((TPp + FP) * (TPp + FNp) * (TN + FP) * (TN + FNp))}
metrics["positives_vs_negatives_only"]["mcc_ci95"], metrics["positives_vs_negatives_only"]["f1_ci95"] = bootstrap_ci(TPp, FNp, TN, FP)

fn_list = []
for s in ("222", "pos"):
    for p, r in rej[s].items():
        if r:
            m = meta[s].loc[p] if p in meta[s].index else None
            fn_list.append({"set": s, "pmcid": p, "journal": None if m is None else m.journal,
                            "year": None if m is None else m.year, "title": None if m is None else m.title})

# negatives that passed: random 100
neg_passed = sorted(p for p, r in rej["neg"].items() if not r)
rnd = random.Random(SEED); samp = sorted(rnd.sample(neg_passed, min(100, len(neg_passed))))
RESULTS.mkdir(exist_ok=True)
out = RESULTS / "negatives_passed_sample100.tsv"
pd.DataFrame([{"PMCID": p, "title": meta["neg"].loc[p].title if p in meta["neg"].index else "",
               "journal": meta["neg"].loc[p].journal if p in meta["neg"].index else ""} for p in samp]
             ).to_csv(out, sep="\t", index=False)

res = {"counts": counts, "metrics": metrics, "falsely_rejected": fn_list, "negatives_passed": len(neg_passed),
       "sample_file": str(out.relative_to(ROOT)), "sample_seed": SEED}
def ci(c): return f"bootstrap 95% CI {c[0]:.4f} to {c[1]:.4f}"
def fmt(r): return f"{100*r['rate']:.1f}% ({r['k']}/{r['n']}; Wilson 95% CI {100*r['wilson95'][0]:.1f} to {100*r['wilson95'][1]:.1f})"
md = ["# Relevance gate (v2)", "", "A paper is rejected when its DOME fields hold \"" + REJECT + "\".", "",
      md_table(["Set", "Papers", "Rejected", "Passed"], [[k, c["n"], c["rejected"], c["passed"]] for k, c in
                [("222 v2", counts["222"]), ("1,012 positive v2", counts["pos"]), ("1,012 negative v2", counts["neg"])]]), "",
      "Positives are expected to pass, negatives to be rejected.", "",
      md_table(["Metric", "Value"], [
          ["Sensitivity, 1,012 positives", fmt(metrics["sensitivity_positives"])],
          ["Sensitivity, 222", fmt(metrics["sensitivity_222"])],
          ["Sensitivity, pooled (1,234)", fmt(metrics["sensitivity_pooled"])],
          ["Specificity, 1,012 negatives", fmt(metrics["specificity_negatives"])],
          ["Precision, pooled positives vs negatives", fmt(metrics["precision_pooled"])],
          ["NPV, pooled", fmt(metrics["npv_pooled"])],
          ["F1, pooled", f"{f1:.4f} ({ci(metrics['f1_pooled_ci95'])})"], ["MCC, pooled", f"{mcc:.4f} ({ci(metrics['mcc_pooled_ci95'])})"],
          ["Precision, 1,012 positives vs 1,012 negatives only", fmt(metrics["positives_vs_negatives_only"]["precision"])],
          ["NPV, 1,012 vs 1,012 only", fmt(metrics["positives_vs_negatives_only"]["npv"])],
          ["F1, 1,012 vs 1,012 only", f"{metrics['positives_vs_negatives_only']['f1']:.4f} ({ci(metrics['positives_vs_negatives_only']['f1_ci95'])})"],
          ["MCC, 1,012 vs 1,012 only", f"{metrics['positives_vs_negatives_only']['mcc']:.4f} ({ci(metrics['positives_vs_negatives_only']['mcc_ci95'])})"]]), "",
      f"Pooled confusion matrix: TP {TP}, FN {FN}, TN {TN}, FP {FP}. Pooled precision and NPV depend on the 1,234 : 1,012 mix of positives and negatives.", "",
      f"## Falsely rejected positives and 222 papers ({len(fn_list)})", "",
      md_table(["Set", "PMCID", "Journal", "Year", "Title"], [[f["set"], f["pmcid"], f["journal"], f["year"], f["title"]] for f in fn_list]), "",
      f"Random sample of 100 of the {len(neg_passed)} negatives that passed (seed {SEED}): `{res['sample_file']}`.", ""]
save("gate", res, "\n".join(md))
print(counts, {k: v for k, v in metrics.items() if k.startswith(("sens", "spec"))})
