"""Collect every number from the free re-analyses that the paper can quote into one table.

Input
    The JSON files that the other scripts in stats/ write to results/: human30_corrected.json, human30.json, human28.json, human_side_check.json,
    human_copilot_version.json, gate.json, v0v2.json, urls.json, urls_handcheck.json, extraction.json, supplements.json, text_cache.json,
    observatory_count.json. Run those scripts first (the order is in README.md).
Output
    results/numbers_free.tsv with the columns key, value, note, script, result_file.
    One row per number. The value is formatted as it would be quoted: percentages are written without the % sign and
    with one decimal, intervals as "low to high", p-values in scientific notation, counts as integers.
Key prefixes
    h        all 30 papers with the corrected human side (the primary human analysis): the original ratings of 28 papers
             and the re-rating of PMC2752621 and PMC3967921 against their own Registry entries (rerate/, 22 Dec 2026)
    h28      the 28 papers without the two re-rated papers (sensitivity analysis)
    h30      all 30 papers, as originally rated in the first draft
    gate     relevance gate of the final system
    v0v2     first development prototype (v0) and final system (v2), answer style on the 222 and the 1,012 positives
    urls     links and identifiers in the final system's answers against the paper text
    urls.hc  the hand review of not-found links (30 cases per set)
    ext      extraction check of pypdf and pdftotext against Europe PMC XML
    supp     supplement PDFs per paper
    text     text cache
    obs      DOME Observatory count and the curation time it implies
Backs in the paper
    Every figure of the free analyses in the results and methods text.
Run
    python stats/numbers_free.py
"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, ROOT

rows = []


def add(key, value, note, script, result_file):
    rows.append({"key": key, "value": value, "note": note, "script": script, "result_file": result_file})


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def pct(x, nd=1): return f"{100 * x:.{nd}f}"
def num(x, nd=3): return f"{x:.{nd}f}"
def sci(x): return f"{x:.2e}"
def ci_pct(ci): return f"{100 * ci[0]:.1f} to {100 * ci[1]:.1f}"
def ci_num(ci, nd=3): return f"{ci[0]:.{nd}f} to {ci[1]:.{nd}f}"


# ---------------------------------------------------------------- human evaluation
def human(pre, name, script, scope):
    f = f"results/{name}.json"
    d = load(name)
    rp, pl, su, fs, mm, pw = d["reproduction"], d["paper_level"], d["sufficiency"], d["fields_significant"], d["mixed_model"], d["power"]
    n, npap = rp["n"], pl["n_papers"]
    boot = pl["cluster_bootstrap_ci"]
    A = lambda key, value, note: add(f"{pre}.{key}", value, note, script, f)
    A("n_papers", npap, f"papers rated ({scope})")
    A("n_ratings", n, f"ratings: {npap} papers x 21 DOME fields, one rater")
    A("copilot_better_n", rp["copilot_better"], f"ratings where the first development prototype answer was better than the human entry, of {n}")
    A("copilot_better_pct", pct(rp["copilot_better"] / n), "percent of ratings")
    A("copilot_better_wilson95", ci_pct(su["copilot_win"]["wilson95"]), "Wilson 95% CI in percent, ratings treated as independent")
    A("copilot_better_cluster_ci95", ci_pct(boot["copilot_win_rate"]["ci95"]), "cluster bootstrap 95% CI in percent, 10,000 resamples of papers, seed 20261221")
    A("human_better_n", rp["human_better"], f"ratings where the human entry was better, of {n}")
    A("human_better_pct", pct(rp["human_better"] / n), "percent of ratings")
    A("human_better_wilson95", ci_pct(su["human_win"]["wilson95"]), "Wilson 95% CI in percent")
    A("ties_n", rp["ties"], f"ties, of {n}")
    A("ties_pct", pct(rp["ties"] / n), "percent of ratings")
    A("tie_high_n", rp["tie_high"], "ties where both answers were of high quality")
    A("tie_high_pct", pct(rp["tie_high"] / n), "percent of ratings")
    A("tie_high_wilson95", ci_pct(su["tie_high"]["wilson95"]), "Wilson 95% CI in percent")
    A("tie_low_n", rp["tie_low"], "ties where both answers were of low quality")
    A("tie_low_pct", pct(rp["tie_low"] / n), "percent of ratings")
    A("tie_low_wilson95", ci_pct(su["tie_low"]["wilson95"]), "Wilson 95% CI in percent")
    A("mean_preference", num(rp["mean_preference"]), "mean of +1 (Copilot better), 0 (tie), -1 (human better) over all ratings")
    A("mean_preference_cluster_ci95", ci_num(boot["mean_preference"]["ci95"]), "cluster bootstrap 95% CI, resampling papers")
    s = su["sufficiency_all_630"]
    A("sufficiency_n", s["k"], f"ratings where the answer was at least as good as the human entry and of high quality (better or high tie), of {s['n']}")
    A("sufficiency_pct", pct(s["rate"]), "percent of ratings")
    A("sufficiency_wilson95", ci_pct(s["wilson95"]), "Wilson 95% CI in percent")
    A("sufficiency_cluster_ci95", ci_pct(boot["sufficiency_rate"]["ci95"]), "cluster bootstrap 95% CI in percent")
    e = su["sufficiency_excl_low_ties"]
    A("sufficiency_excl_low_ties_pct", pct(e["rate"]), f"sufficiency among the {e['n']} ratings without a low-quality tie, percent")
    A("sufficiency_excl_low_ties_wilson95", ci_pct(e["wilson95"]), "Wilson 95% CI in percent")
    A("sign_test_p", sci(rp["binomial_sign_p"]), "exact two-sided binomial sign test on non-tied ratings, ratings treated as independent (an upper bound on the evidence)")
    A("ttest_p", sci(rp["ttest_p"]), "one-sample t-test of the ratings against 0, as in the first draft; ratings treated as independent")
    A("paper_mean_preference_sd", num(pl["paper_mean_preference_sd"]), "SD of the per-paper mean preference")
    A("paper_mean_min", num(pl["paper_mean_min"]), "lowest per-paper mean preference")
    A("paper_mean_max", num(pl["paper_mean_max"]), "highest per-paper mean preference")
    A("papers_above_zero", pl["papers_with_positive_mean"], f"papers with a per-paper mean preference above 0, of {npap}")
    A("wilcoxon_W", pl["wilcoxon_W"], "Wilcoxon signed-rank statistic of the per-paper mean preference against 0")
    A("wilcoxon_p", sci(pl["wilcoxon_p_two_sided"]), "two-sided p-value of that test; the paper is the unit")
    A("fields_sig_raw", fs["sign_test_raw"], "fields (of 21) with an exact sign test p below 0.05, unadjusted")
    A("fields_sig_bh", fs["bh_q_lt_0.05"], "fields (of 21) significant after Benjamini-Hochberg, q below 0.05")
    A("fields_sig_holm", fs["holm_lt_0.05"], "fields (of 21) significant after Holm, p below 0.05")
    A("clmm_threshold_human_tie", num(mm["thresholds"]["human|tie"]), "ordinal mixed model with paper and field random effects, threshold between human better and tie")
    A("clmm_threshold_tie_copilot", num(mm["thresholds"]["tie|copilot"]), "threshold between tie and Copilot better")
    A("clmm_se_human_tie", num(mm["thresholds_se"]["human|tie"]), "standard error of that threshold")
    A("clmm_se_tie_copilot", num(mm["thresholds_se"]["tie|copilot"]), "standard error of that threshold")
    A("clmm_var_paper", num(mm["var_components"]["paper"]), "variance of the paper random effect")
    A("clmm_var_field", num(mm["var_components"]["field"]), "variance of the field random effect")
    A("clmm_p_copilot_marginal_pct", pct(mm["prob_marginal_over_random_effects"]["copilot"]), "model probability that Copilot is better, averaged over the random effects, percent")
    A("clmm_p_tie_marginal_pct", pct(mm["prob_marginal_over_random_effects"]["tie"]), "model probability of a tie, averaged over the random effects, percent")
    A("clmm_p_human_marginal_pct", pct(mm["prob_marginal_over_random_effects"]["human"]), "model probability that the human entry is better, averaged over the random effects, percent")
    A("clmm_p_copilot_typical_pct", pct(mm["prob_at_zero_random_effects"]["copilot"]), "model probability that Copilot is better for a typical paper and field (random effects at 0), percent")
    A("clmm_aic", num(mm["AIC"], 1), "AIC of the mixed model")
    A("mde_dz", num(pw["min_detectable_standardized_effect"]), f"smallest standardized effect (Cohen dz) detectable with {npap} papers, alpha 0.05, power 0.80, Wilcoxon test (ARE 0.955)")
    A("observed_dz", num(pw["observed_standardized_effect_dz"]), "observed standardized effect of the per-paper mean preference")
    return d


def human_all():
    d30 = human("h30", "human30", "stats/human30.py", "all 30 papers as originally rated in the first draft")
    human("h", "human30_corrected", "stats/human30.py --source corrected --tag human30_corrected",
          "all 30 papers, corrected human side (main analysis)")
    human("h28", "human28", "stats/human30.py --exclude PMC2752621,PMC3967921 --tag human28",
          "28 papers without the two re-rated papers (sensitivity analysis)")
    rr = list(csv.DictReader((ROOT / "rerate" / "rerate_results.tsv").open(), delimiter="\t"))
    rr = [r for r in rr if not r["Field"].startswith("publication/")]
    new = [r for r in rr if r["Timestamp"].startswith("2026-12-22")]
    s, f = "rerate/setup_rerate.py, rerate/merge_rerate.py", "rerate/rerate_results.tsv"
    add("h.rerated_papers", len({r["PMCID"] for r in rr}), "papers re-rated against their own Registry entries: PMC2752621 (PineSAP) and PMC3967921 (Cdx2 ChIP-seq), whose first human text was about other papers", s, f)
    add("h.rerated_fields", len(new), "fields of those two papers rated again on 22 Dec 2026", s, f)
    add("h.rerated_kept_fields", len(rr) - len(new), "fields whose first human text already equalled the paper's own entry, so the first rating stands", s, f)
    add("h30.claimed_table_rows_differing", d30["claimed_table_check"]["rows_differing"], "rows of the first draft's per-field table (of 21) that differ from the recomputed table", "stats/human30.py", "results/human30.json")
    add("h30.claimed_fields_sig_bh", d30["claimed_table_check"]["claimed_BH_sig"], "fields significant after BH in the first draft's table", "stats/human30.py", "results/human30.json")
    add("h30.claimed_fields_sig_holm", d30["claimed_table_check"]["claimed_Holm_sig"], "fields significant after Holm in the first draft's table", "stats/human30.py", "results/human30.json")
    ver = load("human_copilot_version")["dome_fields_21"]
    vs, vf = "stats/human_copilot_version.py", "results/human_copilot_version.json"
    add("h30.copilot_side_equals_v0_n", ver["v0"], f"of {ver['rows']} Copilot texts in the 21 DOME fields of the 30 papers, identical to the first development prototype's answer", vs, vf)
    add("h30.copilot_side_equals_v2_n", ver["v2"], "of the same texts, identical to the final system's answer", vs, vf)
    chk = load("human_side_check")
    cs, cf = "stats/check_human_side.py", "results/human_side_check.json"
    add("h.check_papers", chk["n_papers"], "papers whose human text was compared with the paper's own Registry entry", cs, cf)
    add("h.check_papers_all_fields_equal", chk["papers_matching_all_fields"], "papers where all 21 human fields equal the paper's own entry", cs, cf)
    for p in chk["papers"]:
        if p["pmcid"] in chk["flagged"]:
            add(f"h.check_{p['pmcid']}_fields_equal", int(p["exact_matches"]), f"of 21 fields, equal to the paper's own Registry entry ({p['title'][:60]})", cs, cf)


# ---------------------------------------------------------------- relevance gate
def gate():
    d = load("gate")
    f, s = "results/gate.json", "stats/gate.py"
    c, m = d["counts"], d["metrics"]
    for k, label in (("222", "222 registry papers"), ("pos", "1,012 positives"), ("neg", "1,012 negatives")):
        add(f"gate.{k}_rejected", c[k]["rejected"], f"{label} rejected by the gate, of {c[k]['n']}", s, f)
        add(f"gate.{k}_passed", c[k]["passed"], f"{label} passed by the gate", s, f)

    def rate(key, name, label):
        r = m[name]
        add(f"gate.{key}_pct", pct(r["rate"]), f"{label}, percent ({r['k']} of {r['n']})", s, f)
        add(f"gate.{key}_wilson95", ci_pct(r["wilson95"]), "Wilson 95% CI in percent", s, f)
    rate("sensitivity_positives", "sensitivity_positives", "sensitivity on the 1,012 positives")
    rate("sensitivity_222", "sensitivity_222", "sensitivity on the 222 registry papers")
    rate("sensitivity_pooled", "sensitivity_pooled", "sensitivity pooled over 1,234 positives")
    rate("specificity", "specificity_negatives", "specificity on the 1,012 negatives")
    rate("precision_pooled", "precision_pooled", "precision, pooled positives against the 1,012 negatives")
    rate("npv_pooled", "npv_pooled", "negative predictive value, pooled")
    add("gate.f1_pooled", num(m["f1_pooled"]), "F1, pooled", s, f)
    add("gate.f1_pooled_ci95", ci_num(m["f1_pooled_ci95"]), "bootstrap 95% CI, 10,000 resamples, positives and negatives resampled separately, seed 20261221", s, f)
    add("gate.mcc_pooled", num(m["mcc_pooled"]), "Matthews correlation coefficient, pooled", s, f)
    add("gate.mcc_pooled_ci95", ci_num(m["mcc_pooled_ci95"]), "bootstrap 95% CI, same method", s, f)
    for k, v in m["confusion_pooled"].items():
        add(f"gate.confusion_{k.lower()}", v, f"pooled confusion matrix, {k}", s, f)
    pv = m["positives_vs_negatives_only"]
    add("gate.pos_vs_neg_precision_pct", pct(pv["precision"]["rate"]), "precision, 1,012 positives against 1,012 negatives only", s, f)
    add("gate.pos_vs_neg_npv_pct", pct(pv["npv"]["rate"]), "NPV, 1,012 against 1,012 only", s, f)
    add("gate.pos_vs_neg_f1", num(pv["f1"]), "F1, 1,012 against 1,012 only", s, f)
    add("gate.pos_vs_neg_f1_ci95", ci_num(pv["f1_ci95"]), "bootstrap 95% CI", s, f)
    add("gate.pos_vs_neg_mcc", num(pv["mcc"]), "MCC, 1,012 against 1,012 only", s, f)
    add("gate.pos_vs_neg_mcc_ci95", ci_num(pv["mcc_ci95"]), "bootstrap 95% CI", s, f)
    add("gate.falsely_rejected_n", len(d["falsely_rejected"]), "papers of the 222 and the positives that the gate rejected", s, f)
    add("gate.negatives_passed_n", d["negatives_passed"], "negatives that the gate let through (up to 100 of them can be labelled by hand)", s, f)


# ---------------------------------------------------------------- v0 against v2
V0V2_METRICS = [("n_answers", "answers", int), ("len_median", "median length in characters", lambda x: f"{x:.0f}"),
                ("len_q1", "first quartile of the length in characters", lambda x: f"{x:.0f}"),
                ("len_q3", "third quartile of the length in characters", lambda x: f"{x:.0f}"),
                ("pct_not_applicable", "answers that say not applicable, percent", lambda x: f"{x:.2f}"),
                ("pct_nei_text", "answers that contain the text 'not enough information', percent", lambda x: f"{x:.1f}"),
                ("pct_nei_only", "answers that consist only of that text, percent", lambda x: f"{x:.2f}"),
                ("urls_per_answer", "links per answer", lambda x: f"{x:.3f}"),
                ("pct_with_url", "answers with at least one link, percent", lambda x: f"{x:.1f}"),
                ("pct_url_own_line_of_all", "answers with a link on its own line, percent of all answers", lambda x: f"{x:.1f}"),
                ("pct_url_own_line_of_with_url", "answers with a link on its own line, percent of answers with a link", lambda x: f"{x:.1f}"),
                ("pct_labelled", "answers with at least one labelled sub-answer, percent", lambda x: f"{x:.1f}"),
                ("pct_labelled_2plus", "answers with two or more labelled sub-answers, percent", lambda x: f"{x:.1f}")]


def v0v2():
    d = load("v0v2")
    f, s = "results/v0v2.json", "stats/v0v2.py"
    for key, tag, label in (("222", "222", "all 222 registry papers"), ("1012_positive", "pos", "1,012 positives that pass the gate")):
        blk = d[key]
        add(f"v0v2.{tag}.n_papers", blk["n_papers"], f"{label}", s, f)
        add(f"v0v2.{tag}.n_rejected_v2_excluded", blk["n_rejected_v2_excluded"], "papers that the final system rejected and that are left out of this comparison", s, f)
        add(f"v0v2.{tag}.n_gate_off_drafts", blk["n_gate_off_drafts"], "papers compared through a final-system draft made with the relevance gate off (results/gate_off)", s, f)
        for ver, vname in (("v0", "first development prototype"), ("v2", "final system")):
            for m, desc, fmt in V0V2_METRICS:
                add(f"v0v2.{tag}.{ver}.{m}", fmt(blk["overall"][ver][m]), f"{vname}, {desc} ({label})", s, f)
        w = blk["wilcoxon_paper_mean_length"]
        add(f"v0v2.{tag}.length_wilcoxon_W", w["W"], "Wilcoxon signed-rank statistic of the per-paper mean answer length, prototype against final system", s, f)
        add(f"v0v2.{tag}.length_wilcoxon_p", sci(w["p"]), "two-sided p-value", s, f)
        add(f"v0v2.{tag}.paper_mean_length_median_v0", f"{w['median_paper_mean_v0']:.0f}", "median over papers of the mean answer length, first development prototype, characters", s, f)
        add(f"v0v2.{tag}.paper_mean_length_median_v2", f"{w['median_paper_mean_v2']:.0f}", "median over papers of the mean answer length, final system, characters", s, f)
        pf = blk["wilcoxon_per_field_p"]
        add(f"v0v2.{tag}.fields_length_p_below_0.05", sum(p < 0.05 for p in pf.values()), "fields (of 21) where the answer length differs between the versions at p below 0.05, unadjusted per-field Wilcoxon tests", s, f)


# ---------------------------------------------------------------- links and identifiers
def urls():
    d = load("urls")
    f, s = "results/urls.json", "stats/urls.py"
    t = d["total"]
    add("urls.mentions", t["mentions"], "links and identifiers (URLs, DOIs, accessions) in the final system's answers for the 222 and the 1,012 positives", s, f)
    add("urls.found_verbatim_n", t["found_verbatim"], "found word for word in the pdftotext text of the paper and its supplement PDFs (first run)", s, f)
    add("urls.found_verbatim_pct", pct(t["found_verbatim"] / t["mentions"]), "percent of mentions", s, f)
    add("urls.found_lenient_pct", pct(t["found_lenient"] / t["mentions"]), "found after also ignoring a trailing full stop or bracket, percent", s, f)
    add("urls.found_invisible_removed_n", t["found_invisible_removed"], "found word for word after removing invisible characters (zero-width spaces, soft hyphens) from the text", s, f)
    add("urls.found_invisible_removed_pct", pct(t["found_invisible_removed"] / t["mentions"]), "percent of mentions", s, f)
    add("urls.unique_pairs", t["unique_per_paper"], "distinct (paper, link) pairs, a link repeated in one paper counted once", s, f)
    add("urls.unique_found_verbatim_pct", pct(t["unique_found_verbatim"] / t["unique_per_paper"]), "distinct pairs found word for word, first run, percent", s, f)
    add("urls.unique_found_invisible_removed_n", t["unique_found_invisible_removed"], "distinct pairs found after removing invisible characters", s, f)
    add("urls.unique_found_invisible_removed_pct", pct(t["unique_found_invisible_removed"] / t["unique_per_paper"]), "percent of distinct pairs", s, f)
    add("urls.papers_with_any_item", d["papers_with_any_item"], "papers with at least one link or identifier in an answer", s, f)
    for k, label in (("222", "222 registry papers"), ("pos", "1,012 positives")):
        b = d["by_set"][k]
        add(f"urls.{k}.mentions", b["mentions"], f"mentions, {label}", s, f)
        add(f"urls.{k}.found_verbatim_pct", pct(b["found_verbatim"] / b["mentions"]), f"found word for word, first run, percent ({label})", s, f)
        add(f"urls.{k}.found_invisible_removed_pct", pct(b["found_invisible_removed"] / b["mentions"]), f"found after removing invisible characters, percent ({label})", s, f)
        add(f"urls.{k}.unique_found_invisible_removed_pct", pct(b["unique_found_invisible_removed"] / b["unique_per_paper"]), f"distinct pairs found after removing invisible characters, percent ({label})", s, f)
    for k, b in d["by_kind"].items():
        add(f"urls.kind.{k}.mentions", b["mentions"], f"mentions of kind {k}", s, f)
        add(f"urls.kind.{k}.found_verbatim_pct", pct(b["found_verbatim"] / b["mentions"]), f"found word for word, first run, percent (kind {k})", s, f)
        add(f"urls.kind.{k}.found_invisible_removed_pct", pct(b["found_invisible_removed"] / b["mentions"]), f"found after removing invisible characters, percent (kind {k})", s, f)
    for k in ("dataset/availability", "model/availability", "dataset/provenance", "optimization/config"):
        b = d["by_field"][k]
        add(f"urls.field.{k}.mentions", b["mentions"], f"mentions in the field {k}", s, f)
        add(f"urls.field.{k}.found_verbatim_pct", pct(b["found_verbatim"] / b["mentions"]), f"found word for word, first run, percent (field {k})", s, f)
        add(f"urls.field.{k}.found_invisible_removed_pct", pct(b["found_invisible_removed"] / b["mentions"]), f"found after removing invisible characters, percent (field {k})", s, f)


GROUP_SLUGS = ["in_paper_missed_by_check", "generic_cut_or_derivable", "only_supplement_or_figure", "unsupported"]   # same order as GROUPS in urls_handcheck.py


def handcheck():
    d = load("urls_handcheck")
    f, s = "results/urls_handcheck.json", "stats/urls_handcheck.py"
    p = d["population"]
    add("urls.hc.not_found_first_run", p["not_found_first_run"], "mentions not found word for word in the first run", s, f)
    add("urls.hc.not_found_invisible_removed", p["not_found_invisible_removed"], "mentions still not found after removing invisible characters", s, f)
    add("urls.hc.papers_with_not_found", p["papers_with_not_found"], "papers that hold those mentions", s, f)
    add("urls.hc.largest_residual_paper", p["largest_residual_paper"], "paper with the most still-not-found mentions", s, f)
    add("urls.hc.largest_residual_paper_mentions", p["largest_residual_paper_mentions"], "its still-not-found mentions (the answer lists many datasets that the paper never mentions)", s, f)
    add("urls.hc.distinct_not_found", p["distinct_not_found"], "distinct (paper, link) pairs still not found after removing invisible characters", s, f)
    for tag, desc in (("A", "set A, 30 random not-found mentions of the first run (clustered: a few answers repeat links)"),
                      ("B", "set B, 30 random distinct (paper, link) pairs still not found (preferred)")):
        b = d["sets"][tag]
        add(f"urls.hc.{tag}.n_cases", b["n_cases"], f"cases read by hand, {desc}", s, f)
        add(f"urls.hc.{tag}.papers_in_sample", b["papers_in_sample"], f"papers the {b['n_cases']} cases come from", s, f)
        for c, k in b["counts"].items():
            add(f"urls.hc.{tag}.class.{c}", k, f"cases of class {c}, {desc}", s, f)
        for slug, (g, k) in zip(GROUP_SLUGS, b["groups"].items()):
            add(f"urls.hc.{tag}.group.{slug}", k, f"cases in the group '{g}'", s, f)
        for key, label in (("unsupported", "unsupported addresses (address_added plus fabricated), the likely fabrication share"), ("fabricated_only", "fabricated only, the resource is not named in the paper")):
            u = b[key]
            add(f"urls.hc.{tag}.{key}_k", u["k"], f"cases that are {label}", s, f)
            add(f"urls.hc.{tag}.{key}_pct", pct(u["share"]), f"percent of the {b['n_cases']} cases; a share of the {b['not_found_population']:,} not-found {b['unit']}", s, f)
            add(f"urls.hc.{tag}.{key}_wilson95", ci_pct(u["wilson95"]), f"Wilson 95% CI in percent, based on {b['n_cases']} cases", s, f)
            add(f"urls.hc.{tag}.{key}_of_all_pct", pct(u["share_of_all"]["point"]), f"scaled to {u['share_of_all']['denominator']}, percent", s, f)
            add(f"urls.hc.{tag}.{key}_of_all_ci95", ci_pct(u["share_of_all"]["wilson95_scaled"]), "scaled Wilson 95% CI in percent", s, f)


# ---------------------------------------------------------------- extraction, supplements, text cache
def extraction():
    d = load("extraction")
    f, s = "results/extraction.json", "stats/extraction.py"
    add("ext.holdout_size", d["holdout_size"], "papers in the held-out set that has Europe PMC full-text XML to compare with", s, f)
    add("ext.papers_used", len(d["papers_used"]), f"papers compared (random draw, seed {d['seed']}; {d['papers_tried']} tried, the rest had no XML)", s, f)
    for parser, label in (("pdftotext", "pdftotext"), ("pypdf", "pypdf")):
        b = d["summary"][parser]
        add(f"ext.{parser}.token_recall_median_pct", pct(b["token_recall"]["median"]), f"{label}: median share of the XML words found in the extracted text, percent", s, f)
        add(f"ext.{parser}.token_recall_iqr_pct", ci_pct([b["token_recall"]["q1"], b["token_recall"]["q3"]]), "interquartile range in percent", s, f)
        add(f"ext.{parser}.token_recall_dehyphenated_median_pct", pct(b["token_recall_dehyphenated"]["median"]), f"{label}: the same after joining words split by a line-break hyphen, percent", s, f)
        add(f"ext.{parser}.table_cell_recall_median_pct", pct(b["table_cell_recall"]["median"]), f"{label}: median share of table cells found, percent ({b['table_cell_recall']['n']} papers with tables)", s, f)
        add(f"ext.{parser}.sentence_intact_median_pct", pct(b["sentence_intact"]["median"]), f"{label}: median share of XML sentences found whole, percent", s, f)
        add(f"ext.{parser}.sentence_intact_iqr_pct", ci_pct([b["sentence_intact"]["q1"], b["sentence_intact"]["q3"]]), "interquartile range in percent", s, f)
        add(f"ext.{parser}.hyphenation_splits_total", b["hyphenation_splits_total"], f"{label}: words split by a line-break hyphen, summed over the papers", s, f)


def supplements():
    d = load("supplements")
    f, s = "results/supplements.json", "stats/supplements.py"
    for k, label in (("222", "222 registry papers"), ("pos", "1,012 positives"), ("neg", "1,012 negatives")):
        b = d[k]
        add(f"supp.{k}.papers", b["papers"], f"papers ({label})", s, f)
        add(f"supp.{k}.with_0", b["supp_0"], f"papers with no supplement PDF ({label})", s, f)
        add(f"supp.{k}.with_1", b["supp_1"], f"papers with one supplement PDF ({label})", s, f)
        add(f"supp.{k}.with_2plus", b["supp_2plus"], f"papers with two or more supplement PDFs ({label})", s, f)
        add(f"supp.{k}.with_any_pct", pct((b["papers"] - b["supp_0"]) / b["papers"]), f"papers with at least one supplement PDF, percent ({label})", s, f)
        add(f"supp.{k}.total_pdfs", b["total_supp_pdfs"], f"supplement PDFs in total ({label})", s, f)
        add(f"supp.{k}.max_pdfs", b["max_supp_pdfs"], f"most supplement PDFs for one paper ({label})", s, f)
        add(f"supp.{k}.without_main_pdf", len(b["papers_without_main_pdf"]), f"papers without a main PDF ({label})", s, f)


def textcache():
    d = load("text_cache")
    f, s = "results/text_cache.json", "stats/textcache.py"
    for k, label in (("222", "222 registry papers"), ("pos", "1,012 positives"), ("neg", "1,012 negatives")):
        b = d[k]
        add(f"text.{k}.chars_median", f"{b['chars_median']:.0f}", f"median characters of extracted text per paper, main PDF plus supplement PDFs ({label})", s, f)
        add(f"text.{k}.pages_median", f"{b['pages_median']:.0f}", f"median pages of the main PDF ({label})", s, f)
        add(f"text.{k}.pdf_failures", b["pdf_failures"], f"PDF files that pdftotext could not read ({label})", s, f)
        add(f"text.{k}.papers_with_failures", b["papers_with_failures"], f"papers with at least one unreadable PDF ({label})", s, f)
        add(f"text.{k}.papers_without_main", b["papers_without_main"], f"papers without a main PDF ({label})", s, f)


# ---------------------------------------------------------------- Observatory
def observatory():
    d = load("observatory_count")
    f, s = "results/observatory_count.json", "stats/observatory_curation.py"
    n = d["ai_ml_methods_papers"]
    add("obs.ai_ml_papers", n, "AI/ML methods papers that the DOME Observatory counted in Europe PMC (classification positive)", s, f)
    add("obs.date", d["date"], "date of the count (MCP corpus_stats answer)", s, f)
    add("obs.corpus_total", d["corpus_total"], "records in the Observatory corpus", s, f)
    add("obs.supervised_papers", d["supervised_papers"], "AI/ML methods papers with a supervised learning paradigm", s, f)
    add("obs.linked_to_dome_registry", d["papers_linked_to_dome_registry"], "papers whose data resources include the DOME Registry", s, f)
    add("obs.linked_to_dome_registry_pct", pct(d["papers_linked_to_dome_registry"] / n, 2), "percent of the AI/ML methods papers", s, f)
    add("obs.earlier_figure", d["earlier_figure"]["papers"], f"count on {d['earlier_figure']['date']}, used in the earlier plan", s, f)
    for est, tag, label in (("estimate_all_ai_ml_papers", "all", "all AI/ML methods papers"), ("estimate_supervised_papers", "supervised", "supervised papers only")):
        for e in d[est]:
            h = e["hours_per_paper"]
            add(f"obs.curation.{tag}.{h}h.hours", e["total_hours"], f"hours for one curator at {h} h per paper ({label})", s, f)
            add(f"obs.curation.{tag}.{h}h.years_8h_days", f"{e['years_8-hour days, 220 working days a year']:.1f}", f"years at {h} h per paper, 8-hour days, 220 working days a year ({label})", s, f)
            add(f"obs.curation.{tag}.{h}h.years_nonstop", f"{e['years_non-stop, 24 hours a day, 365 days a year']:.1f}", f"years at {h} h per paper, non-stop, 24 hours a day, 365 days a year ({label})", s, f)


def main():
    human_all(); gate(); v0v2(); urls(); handcheck(); extraction(); supplements(); textcache(); observatory()
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})
    out = RESULTS / "numbers_free.tsv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "value", "note", "script", "result_file"], delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} numbers written to {out.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
