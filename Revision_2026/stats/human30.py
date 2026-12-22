"""Human 30-paper evaluation: Copilot (first development prototype, v0) against the author-written Registry entries.

Input
    Human_30_Copilot_vs_Human_Evaluations_Interface/evaluation_results.tsv: 30 papers x 21 DOME fields, one rater.
    Rank A_Better = human entry better, B_Better = Copilot better, Tie_High / Tie_Low = equal at high / low quality.
    The 27 rows per paper include publication/* fields, which are excluded (21 DOME fields remain, n = 630).
Output
    results/human30.md and results/human30.json
    raw/human30_long.csv and raw/human30_clmm.json (git-ignored; the mixed model is fitted by stats/human30_clmm.R)
Stops with exit code 1 if the published numbers are not reproduced:
    n 630, Copilot better 375, human better 67, ties 188 (121 high, 67 low), mean preference 0.489, sign test p 5.27e-53.
Subset run
    --exclude PMC2752621,PMC3967921 --tag human28 repeats every analysis without the listed papers and writes
    results/human28.md and results/human28.json (same structure as human30.json; raw/human28_long.csv for the mixed model).
    Those two papers are left out because the human text filed under them is about other papers (stats/check_human_side.py).
    In a subset run the published-number check is skipped (matches_published is null), the key names that carry 630 keep
    that name while n holds the real count, claimed_table_check still compares the draft's 30-paper table (read it only
    for the 30-paper run), and the md ends with a Data check section. The default run is unchanged.
Backs in the paper
    Headline preference, win rate and sufficiency with cluster-bootstrap CIs (paper-level Wilcoxon), Wilson CIs for the
    tie split, the per-field table (exact sign test, Benjamini-Hochberg q, Holm p; 16 / 16 / 13 fields significant),
    the cumulative link mixed model, the minimum detectable effect (0.52 against 2.22 observed) and the check of the
    earlier draft's per-field table.
Corrected run (main analysis of the paper)
    --source corrected --tag human30_corrected reads rerate/evaluation_results_30_corrected.tsv (rerate/merge_rerate.py):
    the original ratings of 28 papers and the re-rating of PMC2752621 and PMC3967921 against their own Registry entries
    (22 Dec 2026). All 30 papers count; the published-number check is skipped and the md ends with the Data check of the
    corrected file.
Run
    python stats/human30.py --source corrected --tag human30_corrected       (main: all 30 papers, corrected human side)
    python stats/human30.py                                                   (all 30 papers as originally rated)
    python stats/human30.py --exclude PMC2752621,PMC3967921 --tag human28     (28 papers with a verified human entry)
    Needs numpy, scipy, pandas, statsmodels; Rscript with the ordinal package in raw/Rlib.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ROOT, SEED, save, md_table

ap = argparse.ArgumentParser(description="Human 30-paper evaluation; --exclude and --tag repeat it on a subset of the papers.")
ap.add_argument("--exclude", default="", help="comma-separated PMCIDs to leave out, for example PMC2752621,PMC3967921")
ap.add_argument("--source", default="original", choices=["original", "corrected"],
                help="original: evaluation_results.tsv as rated; corrected: rerate/evaluation_results_30_corrected.tsv")
ap.add_argument("--tag", default="human30", help="name of the outputs: results/<tag>.md and .json, raw/<tag>_long.csv")
args = ap.parse_args()
EXCLUDE = [x.strip() for x in args.exclude.split(",") if x.strip()]
TAG, SUBSET, CORRECTED = args.tag, bool(EXCLUDE), args.source == "corrected"

SRC = (ROOT / "rerate" / "evaluation_results_30_corrected.tsv" if CORRECTED
       else DATA / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv")
MAP = {"A_Better": -1, "B_Better": 1, "Tie_High": 0, "Tie_Low": 0}

df = pd.read_csv(SRC, sep="\t").dropna(subset=["Rank"])
# PMC5550971 occurs only in evaluation_results_backup.tsv; the filter keeps the script safe if that file is ever used
df = df[df.Rank.isin(MAP) & (df.PMCID != "PMC5550971") & ~df.Field.str.startswith("publication/")].copy()
df["pref"] = df.Rank.map(MAP)
assert df.PMCID.nunique() == 30 and len(df) == 630
assert set(EXCLUDE) <= set(df.PMCID), f"not among the 30 papers: {sorted(set(EXCLUDE) - set(df.PMCID))}"
n_excluded = int(df.PMCID.isin(EXCLUDE).sum())
df = df[~df.PMCID.isin(EXCLUDE)].copy()
n = len(df)
n_papers = df.PMCID.nunique()
assert n == 21 * n_papers
c = df.Rank.value_counts()
W, H, TH, TL = c["B_Better"], c["A_Better"], c["Tie_High"], c["Tie_Low"]

# ---- reproduction of the published numbers
binom_p = stats.binomtest(int(W), int(W + H), 0.5).pvalue
repro = {"n": n, "copilot_better": int(W), "human_better": int(H), "ties": int(TH + TL), "tie_high": int(TH),
         "tie_low": int(TL), "mean_preference": float(df.pref.mean()), "binomial_sign_p": binom_p,
         "ttest_p": float(stats.ttest_1samp(df.pref, 0).pvalue)}
expected = {"n": 630, "copilot_better": 375, "human_better": 67, "ties": 188, "tie_high": 121, "tie_low": 67}
ok = all(repro[k] == v for k, v in expected.items()) and round(repro["mean_preference"], 3) == 0.489 \
    and f"{binom_p:.2e}" == "5.27e-53"
repro["matches_published"] = None if (SUBSET or CORRECTED) else bool(ok)   # the published numbers: original file, 30 papers
if not SUBSET and not CORRECTED and not ok:
    print("MISMATCH", repro); sys.exit(1)

def wilson(k, m):
    lo, hi = proportion_confint(k, m, method="wilson")
    return [float(lo), float(hi)]

# ---- a. paper-level (cluster) analysis
papers = sorted(df.PMCID.unique())
piv = df.pivot_table(index="PMCID", columns="Rank", values="pref", aggfunc="count", fill_value=0).reindex(papers)
for col in MAP: piv[col] = piv.get(col, 0)
paper_mean = df.groupby("PMCID").pref.mean().reindex(papers)
wil = stats.wilcoxon(paper_mean.values, alternative="two-sided")
rng = np.random.default_rng(SEED)
B = 10000
cnt = piv[["B_Better", "A_Better", "Tie_High", "Tie_Low"]].values.astype(float)  # per paper counts
idx = rng.integers(0, n_papers, size=(B, n_papers))
tot = cnt[idx].sum(axis=1)                          # B x 4
N = tot.sum(axis=1)
boot = {"mean_preference": (tot[:, 0] - tot[:, 1]) / N, "copilot_win_rate": tot[:, 0] / N,
        "sufficiency_rate": (tot[:, 0] + tot[:, 2]) / N}
point = {"mean_preference": (W - H) / n, "copilot_win_rate": W / n, "sufficiency_rate": (W + TH) / n}
cluster = {k: {"point": float(point[k]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
           for k, v in boot.items()}
paper_level = {"n_papers": n_papers, "paper_mean_preference_mean": float(paper_mean.mean()),
               "paper_mean_preference_sd": float(paper_mean.std(ddof=1)),
               "paper_mean_min": float(paper_mean.min()), "paper_mean_max": float(paper_mean.max()),
               "papers_with_positive_mean": int((paper_mean > 0).sum()),
               "wilcoxon_W": float(wil.statistic), "wilcoxon_p_two_sided": float(wil.pvalue),
               "bootstrap": {"resamples": B, "seed": SEED, "unit": "paper"}, "cluster_bootstrap_ci": cluster}

# ---- b. ties split, sufficiency
suff = {"sufficiency_all_630": {"k": int(W + TH), "n": n, "rate": float((W + TH) / n), "wilson95": wilson(W + TH, n)},
        "sufficiency_excl_low_ties": {"k": int(W + TH), "n": int(n - TL), "rate": float((W + TH) / (n - TL)),
                                      "wilson95": wilson(W + TH, n - TL)},
        "tie_high": {"k": int(TH), "n": n, "wilson95": wilson(TH, n)},
        "tie_low": {"k": int(TL), "n": n, "wilson95": wilson(TL, n)},
        "copilot_win": {"k": int(W), "n": n, "wilson95": wilson(W, n)},
        "human_win": {"k": int(H), "n": n, "wilson95": wilson(H, n)}}

# ---- c. per field
rows = []
for f, g in df.groupby("Field"):
    r = g.Rank.value_counts()
    w, h, th, tl = (int(r.get(k, 0)) for k in ("B_Better", "A_Better", "Tie_High", "Tie_Low"))
    p = stats.binomtest(w, w + h, 0.5).pvalue if w + h else 1.0
    s = g.pref
    p_t = float(stats.ttest_1samp(s, 0).pvalue) if s.std() > 0 else (1.0 if s.mean() == 0 else 0.0)
    rows.append({"field": f, "copilot_wins": w, "human_wins": h, "tie_high": th, "tie_low": tl, "n": len(g),
                 "net_preference": float(s.mean()), "sufficiency_pct": 100 * (w + th) / len(g),
                 "sign_test_p": float(p), "published_ttest_p": p_t})
F = pd.DataFrame(rows).sort_values("net_preference", ascending=False, kind="stable").reset_index(drop=True)
F["q_bh"] = multipletests(F.sign_test_p, method="fdr_bh")[1]
F["p_holm"] = multipletests(F.sign_test_p, method="holm")[1]
sig = {"sign_test_raw": int((F.sign_test_p < .05).sum()), "bh_q_lt_0.05": int((F.q_bh < .05).sum()),
       "holm_lt_0.05": int((F.p_holm < .05).sum()), "published_ttest_raw": int((F.published_ttest_p < .05).sum()),
       "published_ttest_bh": int((multipletests(F.published_ttest_p, method="fdr_bh")[1] < .05).sum()),
       "published_ttest_holm": int((multipletests(F.published_ttest_p, method="holm")[1] < .05).sum())}
fields_json = F.to_dict("records")

# ---- d. mixed model
long = df[["PMCID", "Field", "pref"]].rename(columns={"PMCID": "paper", "Field": "field"})
csv = ROOT / "raw" / f"{TAG}_long.csv"; csv.parent.mkdir(exist_ok=True); long.to_csv(csv, index=False)
out_json = ROOT / "raw" / f"{TAG}_clmm.json"
conda_bin = Path.home() / "anaconda3" / "bin"
env = {"PATH": f"{conda_bin}:/usr/bin:/bin", "HOME": str(Path.home())}
rscript = str(conda_bin / "Rscript") if (conda_bin / "Rscript").exists() else shutil.which("Rscript") or "Rscript"
try:
    r = subprocess.run([rscript, str(ROOT / "stats" / "human30_clmm.R"), str(csv), str(out_json)], cwd=ROOT,
                       capture_output=True, text=True, env=env, timeout=900)
    if r.returncode != 0: raise RuntimeError(r.stderr[-800:])
    mixed = json.loads(out_json.read_text()); mixed["used"] = "R ordinal::clmm"
except Exception as e:  # fallback
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    nt = long[long.pref != 0].copy(); nt["win"] = (nt.pref == 1).astype(int)
    m = BinomialBayesMixedGLM.from_formula("win ~ 1", {"paper": "0 + C(paper)", "field": "0 + C(field)"}, nt).fit_vb()
    mixed = {"used": "statsmodels BinomialBayesMixedGLM (fallback)", "error": str(e)[:300],
             "fe_mean": m.fe_mean.tolist(), "vcp_mean": m.vcp_mean.tolist()}

# ---- e. power for the paper-level Wilcoxon
z = stats.norm.ppf
ARE = 0.955
mde = (z(0.975) + z(0.80)) / np.sqrt(n_papers * ARE)
obs_d = float(paper_mean.mean() / paper_mean.std(ddof=1))
power = {"n": n_papers, "alpha": 0.05, "power": 0.8, "ARE": ARE, "min_detectable_standardized_effect": float(mde),
         "observed_standardized_effect_dz": obs_d,
         "approx_power_at_observed": float(stats.norm.cdf(obs_d * np.sqrt(n_papers * ARE) - z(0.975)))}

# ---- f. claimed table
short = {"regularization": "optimization/regularization", "encoding": "optimization/encoding",
         "evaluation/method": "evaluation/method", "confidence": "evaluation/confidence",
         "comparison": "evaluation/comparison", "provenance": "dataset/provenance",
         "fitting": "optimization/fitting", "redundancy": "dataset/redundancy", "features": "optimization/features",
         "measure": "evaluation/measure", "output": "model/output", "interpretability": "model/interpretability",
         "duration": "model/duration", "parameters": "optimization/parameters",
         "dataset/availability": "dataset/availability", "splits": "dataset/splits",
         "algorithm": "optimization/algorithm", "config": "optimization/config",
         "evaluation/availability": "evaluation/availability", "meta": "optimization/meta",
         "model/availability": "model/availability"}
claimed = [("regularization", 25, 0, 4, 1), ("encoding", 26, 2, 1, 1), ("evaluation/method", 27, 3, 0, 0),
           ("confidence", 23, 0, 3, 4), ("comparison", 24, 1, 3, 2), ("provenance", 22, 0, 6, 2),
           ("fitting", 24, 3, 0, 3), ("redundancy", 21, 1, 3, 5), ("features", 20, 1, 7, 2),
           ("measure", 20, 1, 8, 1), ("output", 18, 1, 10, 1), ("interpretability", 16, 2, 8, 4),
           ("duration", 13, 1, 13, 3), ("parameters", 15, 4, 3, 8), ("dataset/availability", 17, 6, 3, 4),
           ("splits", 13, 3, 9, 5), ("algorithm", 12, 7, 5, 6), ("config", 13, 8, 4, 5),
           ("evaluation/availability", 9, 7, 9, 5), ("meta", 9, 7, 14, 0), ("model/availability", 8, 9, 8, 5)]
Fi = F.set_index("field")
claim_rows, n_diff = [], 0
for name, cw, ch, chq, clq in claimed:
    a = Fi.loc[short[name]]
    mine = (int(a.copilot_wins), int(a.human_wins), int(a.tie_high), int(a.tie_low))
    diff = [lab for lab, x, y in zip(("copilot_wins", "human_wins", "HQ", "LQ"), (cw, ch, chq, clq), mine) if x != y]
    n_diff += bool(diff)
    claim_rows.append({"claimed_name": name, "field": short[name], "claimed": [cw, ch, chq, clq], "computed": list(mine),
                       "differs_in": diff})
claim = {"rows": claim_rows, "rows_differing": n_diff, "claimed_BH_sig": 16, "claimed_Holm_sig": 13,
         "computed_BH_sig": sig["bh_q_lt_0.05"], "computed_Holm_sig": sig["holm_lt_0.05"]}

result = {"reproduction": repro, "paper_level": paper_level, "sufficiency": suff, "fields": fields_json,
          "fields_significant": sig, "mixed_model": mixed, "power": power, "claimed_table_check": claim}

# ---- markdown
def pct(x): return f"{100*x:.1f}%"
def ci(x): return f"[{100*x[0]:.1f}, {100*x[1]:.1f}]"
counts_line = (f"n={n}, Copilot better {W} ({pct(W/n)}), human better {H} ({pct(H/n)}), ties {TH+TL} (high {TH}, low {TL}), "
               f"mean preference {repro['mean_preference']:.3f}, binomial sign test p = {binom_p:.3g} (one-sample t-test p = {repro['ttest_p']:.3g}).")
if CORRECTED:
    head = [f"# {n_papers} papers, corrected human side (main analysis)", "",
            f"Source: `rerate/evaluation_results_30_corrected.tsv`, {n_papers} papers x 21 DOME fields (publication/* excluded). "
            "The original ratings of 28 papers, and the re-rating (22 Dec 2026) of PMC2752621 and PMC3967921 against their own "
            "Registry entries, whose human side in the first rating was another paper's text (Data check at the end)."
            + (f" Left out: {', '.join(EXCLUDE)} ({n_excluded} ratings)." if SUBSET else ""), "",
            "## Counts", counts_line + " All 30 papers as originally rated: n=630, Copilot better 375, human better 67, ties 188, mean preference 0.489.", ""]
elif SUBSET:
    head = [f"# {n_papers} papers with a verified human entry", "",
            f"Source: `evaluation_results.tsv`, {n_papers} papers x 21 DOME fields (publication/* excluded). "
            f"Left out: {', '.join(EXCLUDE)} ({n_excluded} ratings), because the human text filed under them is about other papers (Data check at the end).", "",
            "## Counts", counts_line + " All 30 papers, as published: n=630, Copilot better 375, human better 67, ties 188, mean preference 0.489.", ""]
else:
    head = ["# Human 30-paper evaluation: reproduction and added analyses", "",
            "Source: `evaluation_results.tsv`, 30 papers x 21 DOME fields (publication/* excluded).", "",
            "## Reproduction of published numbers", "All matched: " + counts_line, ""]
md = head + [
      "## a. Paper-level (cluster) analysis",
      f"Per-paper mean preference (n = {n_papers}): mean {paper_level['paper_mean_preference_mean']:.3f}, SD {paper_level['paper_mean_preference_sd']:.3f}, "
      f"range {paper_level['paper_mean_min']:.3f} to {paper_level['paper_mean_max']:.3f}; {paper_level['papers_with_positive_mean']} of {n_papers} papers above 0.",
      f"Wilcoxon signed-rank against 0 (two-sided): W = {wil.statistic:.1f}, p = {wil.pvalue:.3g}.", "",
      f"Cluster bootstrap ({B} resamples of papers, seed {SEED}), 95% percentile CI:", ""]
md.append(md_table(["Measure", "Point", "95% CI"], [
    ["Mean preference", f"{point['mean_preference']:.3f}", f"[{cluster['mean_preference']['ci95'][0]:.3f}, {cluster['mean_preference']['ci95'][1]:.3f}]"],
    ["Copilot win rate", pct(point["copilot_win_rate"]), ci(cluster["copilot_win_rate"]["ci95"])],
    ["Sufficiency rate", pct(point["sufficiency_rate"]), ci(cluster["sufficiency_rate"]["ci95"])]]))
md += ["", "## b. Ties split and sufficiency (Wilson 95% CI, treating fields as independent)", ""]
md.append(md_table(["Measure", "k / n", "Rate", "Wilson 95% CI"], [
    ["Copilot win", f"{W}/{n}", pct(W/n), ci(suff["copilot_win"]["wilson95"])],
    ["Human win", f"{H}/{n}", pct(H/n), ci(suff["human_win"]["wilson95"])],
    ["High-quality tie", f"{TH}/{n}", pct(TH/n), ci(suff["tie_high"]["wilson95"])],
    ["Low-quality tie", f"{TL}/{n}", pct(TL/n), ci(suff["tie_low"]["wilson95"])],
    ["Sufficiency (wins + high ties), all fields", f"{W+TH}/{n}", pct((W+TH)/n), ci(suff["sufficiency_all_630"]["wilson95"])],
    ["Sufficiency, fields without a low-quality tie", f"{W+TH}/{n-TL}", pct((W+TH)/(n-TL)), ci(suff["sufficiency_excl_low_ties"]["wilson95"])]]))
md += ["", f"## c. Per field (n = {n_papers} each)", "",
       "Sign test is exact two-sided binomial on non-tied pairs. q = Benjamini-Hochberg, Holm = Holm-adjusted p, both across the 21 fields. "
       "Published p = one-sample t-test p from the published report (recomputed).", ""]
def fp(p): return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"
md.append(md_table(["Field", "Copilot", "Human", "High tie", "Low tie", "Net pref.", "Suff. %", "Sign p", "BH q", "Holm p", "Published t-test p"],
    [[r["field"], r["copilot_wins"], r["human_wins"], r["tie_high"], r["tie_low"], f"{r['net_preference']:.3f}",
      f"{r['sufficiency_pct']:.1f}", fp(r["sign_test_p"]), fp(r["q_bh"]), fp(r["p_holm"]), fp(r["published_ttest_p"])] for r in fields_json]))
md += ["", f"Fields significant at 0.05 (of 21): raw sign test {sig['sign_test_raw']}, BH q {sig['bh_q_lt_0.05']}, Holm {sig['holm_lt_0.05']}. "
       f"Published t-test: raw {sig['published_ttest_raw']}, BH {sig['published_ttest_bh']}, Holm {sig['published_ttest_holm']}.", "",
       "## d. Mixed model", f"Model used: {mixed['used']}."]
if "thresholds" in mixed:
    th_ = mixed["thresholds"]; se_ = mixed["thresholds_se"]; vc_ = mixed["var_components"]
    md += [f"clmm(preference ~ 1 + (1|paper) + (1|field)), ordered outcome human < tie < copilot, n = {mixed['n']}, ordinal {mixed['ordinal_version']}.", "",
           md_table(["Term", "Estimate", "SE"], [[k.replace("|", " to "), f"{v:.3f}", f"{se_[k]:.3f}"] for k, v in th_.items()] +
                    [[f"variance {k}", f"{v:.3f}", ""] for k, v in vc_.items()]), "",
           "Implied probabilities: ", md_table(["", "Human better", "Tie", "Copilot better"], [
               ["Typical paper and field (random effects 0)"] + [f"{mixed['prob_at_zero_random_effects'][k]:.3f}" for k in ("human", "tie", "copilot")],
               ["Averaged over random effects"] + [f"{mixed['prob_marginal_over_random_effects'][k]:.3f}" for k in ("human", "tie", "copilot")]]),
           "", f"Log-likelihood: both random effects {mixed['logLik']:.1f}; paper only {mixed['loglik_paper_only']:.1f}; field only {mixed['loglik_field_only']:.1f}; none {mixed['loglik_no_random']:.1f}."]
else:
    md.append(f"R failed: {mixed.get('error')}. Fixed-effect mean (logit Copilot win vs human win) {mixed['fe_mean']}; random-effect SDs (log) {mixed['vcp_mean']}.")
md += ["", "## e. Power, paper-level Wilcoxon",
       f"n = {n_papers}, two-sided alpha 0.05, power 0.80, ARE 0.955: minimum detectable standardized effect = {mde:.3f}. "
       f"Observed standardized effect (mean / SD of paper means) = {obs_d:.3f}."]
if CORRECTED:
    from check_human_side import compute, data_check_md   # the Data check of the corrected file
    md += ["", data_check_md(compute(SRC)[1], heading="## Data check of the corrected file", file_label="rerate/evaluation_results_30_corrected.tsv").rstrip("\n")]
elif SUBSET:
    from check_human_side import compute, data_check_md   # the Data check: why the excluded papers are left out
    md += ["", data_check_md(compute()[1]).rstrip("\n")]
else:
    md += ["", "## f. Check of the claimed table", "", f"Claimed fields significant after BH: 16; after Holm: 13. Computed: {sig['bh_q_lt_0.05']} and {sig['holm_lt_0.05']}. "
           "Claimed format: Copilot wins / human wins, high-quality ties (HQ), low-quality ties (LQ).", ""]
    md.append(md_table(["Field", "Claimed (wins/human, HQ, LQ)", "Computed", "Status"],
        [[r["claimed_name"], f"{r['claimed'][0]}/{r['claimed'][1]}, {r['claimed'][2]}, {r['claimed'][3]}",
          f"{r['computed'][0]}/{r['computed'][1]}, {r['computed'][2]}, {r['computed'][3]}",
          "ok" if not r["differs_in"] else "DIFFERS: " + ", ".join(r["differs_in"])] for r in claim_rows]))
    md += ["", f"Rows that differ: {n_diff} of 21."]
save(TAG, result, "\n".join(md) + "\n")
print("done", repro["matches_published"], sig, n_diff)
