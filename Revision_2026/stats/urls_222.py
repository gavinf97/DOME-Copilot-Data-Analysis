"""Links, DOIs and accession numbers in the final system's answers for the 222 Registry papers only, with labels for two samples.

Why
    The paper reports the link check on the 222 Registry papers with a human entry. stats/urls.py and
    stats/urls_handcheck.py pool these with other papers; this script keeps the same rules and classes and restricts
    every count and both random samples to the 222.
Input
    As stats/urls_handcheck.py. Labels: results/urls_222_link_labels.tsv (case_id, class, note), written after
    reading the evidence and the paper text (labels by Claude Opus 5.5 for the 22 Dec 2026 revision, not verified by hand) in results/urls_222_link_labels_cases.tsv. Labels of cases that already had a label in
    results/urls_handcheck_labels.tsv (same paper, field and item) are copied in as a starting point.
Sets
    A  30 random not-found mentions of the first run among the 222 (seed 20261221). Mention level.
    B  30 random distinct (paper, link) pairs of the 222 still not found once invisible characters are removed
       (seed 20261221). Distinct-link level.
Output
    results/urls_222.json and .md (counts by kind), results/urls_222_link_labels_cases.tsv, results/urls_222_link_labels.json and
    .md, and the keys u222.* in results/numbers_urls_222.tsv.
Run
    python stats/urls_222.py
"""
import csv, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, ROOT, SEED, load_set, md_table, save
from urls import build_records, squash
from urls_handcheck import CLASSES, GROUPS, UNSUPPORTED, N_SAMPLE, evidence, wilson

LABELS = RESULTS / "urls_222_link_labels.tsv"
CASES = RESULTS / "urls_222_link_labels_cases.tsv"
OLD = RESULTS / "urls_handcheck_cases.tsv"


def pct(k, n):
    return 100 * k / n if n else 0.0


def main():
    rec = [r for r in build_records() if r["set"] == "222"]
    s222 = load_set("222_v2")
    answers = {("222", r["pmcid"], r["field"]): str(s222[r["pmcid"]][r["field"]]) for r in rec}

    # ---- counts by kind (as stats/urls.py)
    def block(rs):
        n = len(rs)
        return {"mentions": n, "verbatim": sum(r["verbatim"] for r in rs), "pct_verbatim": pct(sum(r["verbatim"] for r in rs), n),
                "clean": sum(r["clean"] for r in rs), "pct_clean": pct(sum(r["clean"] for r in rs), n)}
    kinds = sorted({r["kind"] for r in rec})
    res = {"total": block(rec), "by_kind": {k: block([r for r in rec if r["kind"] == k]) for k in kinds},
           "papers_with_any_item": len({r["pmcid"] for r in rec})}
    md = ["# Links and identifiers in the final system's answers, 222 Registry papers", "",
          md_table(["Kind", "Mentions", "Found word for word", "%", "Found after removing invisible characters", "%"],
                   [["All", res["total"]["mentions"], res["total"]["verbatim"], f'{res["total"]["pct_verbatim"]:.1f}', res["total"]["clean"], f'{res["total"]["pct_clean"]:.1f}']] +
                   [[k, b["mentions"], b["verbatim"], f'{b["pct_verbatim"]:.1f}', b["clean"], f'{b["pct_clean"]:.1f}'] for k, b in res["by_kind"].items()]), ""]
    save("urls_222", res, "\n".join(md))

    # ---- samples
    miss = [r for r in rec if not r["verbatim"]]
    case_a = random.Random(SEED).sample(miss, min(N_SAMPLE, len(miss)))
    groups = defaultdict(list)
    for r in rec: groups[(r["pmcid"], r["kind"], squash(r["item"]))].append(r)
    residual = sorted(k for k, v in groups.items() if not any(x["clean"] for x in v))
    case_b = [groups[k][0] for k in random.Random(SEED).sample(residual, min(N_SAMPLE, len(residual)))]
    rows = []
    for tag, cases in (("A", case_a), ("B", case_b)):
        for i, r in enumerate(cases, 1):
            rows.append({"case_id": f"{tag}{i:02d}", "set": "222", "pmcid": r["pmcid"], "field": r["field"], "kind": r["kind"], "item": r["item"], **evidence(r, answers)})
    cases = pd.DataFrame(rows)

    # labels: copy earlier labels of the same case as a start, if no labels file exists yet
    if not LABELS.exists():
        old = pd.read_csv(OLD, sep="\t", dtype=str, keep_default_na=False)
        old = {(o.pmcid, o.field, o.item): (o.hand_class, o.hand_note) for o in old.itertuples() if o.hand_class}
        with LABELS.open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t"); w.writerow(["case_id", "class", "note"])
            for c in cases.itertuples():
                cl, note = old.get((c.pmcid, c.field, c.item), ("", ""))
                w.writerow([c.case_id, cl, note])
    lab = pd.read_csv(LABELS, sep="\t", dtype=str, keep_default_na=False)
    assert set(lab.case_id) == set(cases.case_id) and lab.case_id.is_unique, "labels must cover every case once"
    cases = cases.merge(lab.rename(columns={"class": "label_class", "note": "label_note"}), on="case_id", how="left")
    cases.to_csv(CASES, sep="\t", index=False)
    todo = cases[cases.label_class == ""]
    if len(todo):
        print(f"{len(todo)} cases still need a label in {LABELS.name}: {', '.join(todo.case_id)}"); return
    assert set(cases.label_class) <= set(CLASSES), sorted(set(cases.label_class) - set(CLASSES))

    # ---- shares
    n_all = len(rec); n0 = sum(r["verbatim"] for r in rec); n1 = sum(r["clean"] for r in rec)
    n_u = len(groups); n_u1 = n_u - len(residual)
    res_ment = [r for r in rec if not r["clean"]]
    top_pmcid, top_n = Counter(r["pmcid"] for r in res_ment).most_common(1)[0]
    pop = {"mentions": n_all, "found_first_run": n0, "found_invisible_removed": n1, "not_found_invisible_removed": n_all - n1,
           "distinct_pairs": n_u, "distinct_not_found": len(residual), "largest_residual_paper": top_pmcid, "largest_residual_paper_mentions": top_n,
           "papers": len({r["pmcid"] for r in rec})}
    out = {"population": pop, "sets": {}}
    keys = {"u222.mentions": n_all, "u222.found_first": n0, "u222.found_first_pct": f"{pct(n0, n_all):.1f}",
            "u222.found_clean": n1, "u222.found_clean_pct": f"{pct(n1, n_all):.1f}", "u222.residual": n_all - n1, "u222.residual_a": n_all - n0,
            "u222.top_paper": top_n, "u222.pairs": n_u, "u222.pairs_residual": len(residual), "u222.papers": pop["papers"]}
    for k, b in res["by_kind"].items():
        keys[f"u222.pct_{k}"] = f'{b["pct_verbatim"]:.1f}'
        keys[f"u222.pct_clean_{k}"] = f'{b["pct_clean"]:.1f}'
    md = ["# Links not found in the paper text, 222 Registry papers: labels by an AI assistant, not verified by hand", "",
          f"Mentions {n_all:,}; found word for word {n0:,} ({pct(n0, n_all):.1f}%); after removing invisible characters {n1:,} ({pct(n1, n_all):.1f}%); "
          f"distinct (paper, link) pairs {n_u:,}, of which {len(residual)} still not found. Largest paper among the mentions still not found: {top_pmcid} with {top_n} of {n_all - n1}.", ""]
    for tag, unit, not_found, denom, pre in (("A", "mentions", n_all - n0, n_all, "u222.a"), ("B", "distinct pairs", len(residual), n_u, "u222.b")):
        d = cases[cases.case_id.str.startswith(tag)]
        cnt = Counter(d.label_class); n = len(d)
        k_un = sum(cnt.get(c, 0) for c in UNSUPPORTED)
        lo, hi = wilson(k_un, n)
        g4 = {g: sum(cnt.get(c, 0) for c in cs) for g, cs in GROUPS.items()}
        sh = {"point": not_found * k_un / n / denom, "wilson95_scaled": [not_found * lo / denom, not_found * hi / denom]}
        out["sets"][tag] = {"n_cases": n, "counts": {c: cnt.get(c, 0) for c in CLASSES}, "groups": g4, "unsupported_k": k_un,
                            "unsupported_wilson95": [lo, hi], "share_of_all": sh, "not_found_population": not_found, "denominator": denom,
                            "papers_in_sample": int(d.pmcid.nunique())}
        keys.update({f"{pre}.n_cases": n, f"{pre}.missed": g4["In the paper, missed by the check"],
                     f"{pre}.generic": g4["Generic, cut or derivable from the paper"], f"{pre}.supp": g4["Only in a supplement or figure"],
                     f"{pre}.unsup": k_un, f"{pre}.fab": cnt.get("fabricated", 0), f"{pre}.added": cnt.get("address_added", 0), f"{pre}.unsup_all": f"{100 * sh['point']:.1f}",
                     f"{pre}.unsup_all_ci": f"{100 * sh['wilson95_scaled'][0]:.1f} to {100 * sh['wilson95_scaled'][1]:.1f}",
                     f"{pre}.papers": int(d.pmcid.nunique())})
        md += [f"## Set {tag} ({unit})", "", md_table(["Class", "Cases"], [[c, cnt.get(c, 0)] for c in CLASSES]), "",
               md_table(["Group", "Cases"], [[g, v] for g, v in g4.items()]), "",
               f"Unsupported: {k_un} of {n} ({100*k_un/n:.1f}%, Wilson {100*lo:.1f} to {100*hi:.1f}%) of {not_found:,} not-found {unit}; "
               f"scaled to all {denom:,}: {100*sh['point']:.1f}% ({100*sh['wilson95_scaled'][0]:.1f} to {100*sh['wilson95_scaled'][1]:.1f}%). "
               f"Cases come from {d.pmcid.nunique()} papers.", ""]
    # ---- set B on the held-out papers: the 222 without the 30 development papers
    dev = set(pd.read_csv(ROOT / "rerate" / "evaluation_results_30_corrected.tsv", sep="\t", dtype=str).PMCID)
    assert len(dev) == 30, len(dev)
    d = cases[cases.case_id.str.startswith("B") & ~cases.pmcid.isin(dev)]
    ho_pairs = sum(k[0] not in dev for k in groups); ho_miss = sum(k[0] not in dev for k in residual)
    k_un, n = int(d.label_class.isin(UNSUPPORTED).sum()), len(d)
    lo, hi = wilson(k_un, n)
    share = [100 * ho_miss * x / ho_pairs for x in (k_un / n, lo, hi)]
    out["heldout_192"] = {"distinct_pairs": ho_pairs, "distinct_not_found": ho_miss, "n_cases": n, "unsupported_k": k_un,
                          "unsupported_wilson95": [lo, hi], "share_of_all_pct": share[0], "share_of_all_pct_ci95": share[1:]}
    keys.update({"u222.ho.pairs": ho_pairs, "u222.ho.pairs_residual": ho_miss, "u222.ho.n_cases": n, "u222.ho.unsup": k_un,
                 "u222.ho.unsup_all": f"{share[0]:.1f}", "u222.ho.unsup_all_ci": f"{share[1]:.1f} to {share[2]:.1f}"})
    md += ["## Set B on the 192 held-out papers", "",
           f"Distinct pairs {ho_pairs:,}, of which {ho_miss} not found. Unsupported: {k_un} of the {n} sampled pairs; "
           f"scaled to all {ho_pairs:,}: {share[0]:.1f}% ({share[1]:.1f} to {share[2]:.1f}%).", ""]
    md += ["## All cases", "", md_table(["Case", "PMCID", "Field", "Item", "Rule", "Label", "Note"],
                                         [[r.case_id, r.pmcid, r.field, "`" + r.item[:70] + "`", r.rule_class, r.label_class, r.label_note] for r in cases.itertuples()]), ""]
    save("urls_222_link_labels", out, "\n".join(md))
    with (RESULTS / "numbers_urls_222.tsv").open("w") as f:
        f.write("key\tvalue\tscript\tresult_file\n")
        for k, v in keys.items():
            f.write(f"{k}\t{v}\tstats/urls_222.py\turls_222_link_labels.json\n")
    print(json.dumps(keys, indent=0))


if __name__ == "__main__":
    main()
