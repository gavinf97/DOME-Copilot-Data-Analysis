#!/usr/bin/env python3
"""Run-to-run variability of the final system on the 30 manually reviewed papers.

Reads the repeated runs of rerun/repeat_runs.py (results/repeat/<PMCID>/run_XX.json and runs.csv)
and measures, on the 21 DOME fields, how much the drafts of one paper change from run to run.
The measures are the ones of analyse_runs.py (the ten AlphaFold runs): normalised edit distance,
ROUGE-L F1, identical texts, agreement on "Not enough information", and links and numbers seen
in every run. Corpus figures are means over papers with a 95% bootstrap CI that resamples papers.

Only balanced data are used: the first K runs of every paper that has at least K runs, where K is
the largest number of complete rounds (or --k).

    Revision_2026/.venv/bin/python Revision_2026/rerun/analyse_repeat.py [--k 5]

Outputs in results/repeat: summary.md, numbers_repeat.tsv, per_paper.csv, per_field.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse_runs as ar  # noqa: E402

REV = ar.REV
REPO = ar.REPO
RES = REV / "results" / "repeat"
MARCH = REPO / "Copilot_Processed_Datasets_JSON" / "Copilot_222_v2_Processed_2026-03-02"
GATE_OFF = REV / "results" / "gate_off"
REFUSAL = "Not a relevant AI or machine learning publication"
SCRIPT = "Revision_2026/rerun/analyse_repeat.py"
OUT_REL = "Revision_2026/results/repeat"
SECTIONS = ar.SECTIONS
B = 10000


def dome_fields(run: dict) -> list[str]:
    return [k for k in run if k.split("/")[0] in SECTIONS]


def boot_ci(values: list[float], seed: int = 7) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean, resampling the given units (papers)."""
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(rnd.choice(values) for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def load(k_forced: int | None):
    runs: dict[str, dict[int, dict]] = {}
    for d in sorted(p for p in RES.iterdir() if p.is_dir() and p.name.startswith("PMC")):
        rs = {int(f.stem.split("_")[1]): json.loads(f.read_text(encoding="utf-8")) for f in d.glob("run_*.json")}
        if rs:
            runs[d.name] = rs

    def consecutive(rs):
        n = 0
        while n + 1 in rs:
            n += 1
        return n

    counts = {p: consecutive(rs) for p, rs in runs.items()}
    k = k_forced or (min(counts.values()) if counts else 0)
    papers = sorted(p for p, c in counts.items() if c >= k)
    data = {p: [runs[p][i] for i in range(1, k + 1)] for p in papers}
    return data, k, counts


def march_text(pmcid: str) -> tuple[dict | None, str]:
    f = MARCH / f"{pmcid}.json"
    if not f.exists():
        return None, "missing"
    d = json.loads(f.read_text(encoding="utf-8"))
    if all(v == REFUSAL for v in d.values()):
        g = GATE_OFF / f"{pmcid}.json"
        return (json.loads(g.read_text(encoding="utf-8")), "gate_off") if g.exists() else (None, "refused")
    return d, "march"


def paper_measures(runs: list[dict], fields: list[str]):
    """Field-level measures for one paper over its K runs."""
    k = len(runs)
    pairs = list(itertools.combinations(range(k), 2))
    out = {}
    for f in fields:
        texts = [r.get(f, "") for r in runs]
        levs = [ar.lev(texts[i], texts[j]) for i, j in pairs]
        rls = [ar.rouge_l_f1(texts[i], texts[j]) for i, j in pairs]
        out[f] = {
            "lev": ar.mean(levs),
            "rougeL": ar.mean(rls),
            "identical": len(set(texts)) == 1,
            "identical_norm": len({ar.norm_text(t) for t in texts}) == 1,
            "distinct": len(set(texts)),
            "abstain_n": sum(ar.has_abstain(t) for t in texts),
            "chars_mean": ar.mean(len(t) for t in texts),
            "chars_cv": (ar.sd([len(t) for t in texts]) / ar.mean(len(t) for t in texts))
            if ar.mean(len(t) for t in texts) else float("nan"),
        }
    # Sub-answers with the same label path in every run
    unit_sets = []
    for r in runs:
        u = {}
        for f in fields:
            for path, val in ar.parse_units(r.get(f, "")).items():
                u[f"{f} :: {path}"] = val
        unit_sets.append(u)
    common = set(unit_sets[0]).intersection(*unit_sets[1:]) if unit_sets else set()
    unit_abstain = [sum(ar.has_abstain(u[key]) for u in unit_sets) for key in sorted(common)]
    union_units = set().union(*unit_sets) if unit_sets else set()
    urls = [set().union(*(ar.urls_of(r.get(f, "")) for f in fields)) for r in runs]
    nums = [set().union(*(ar.numbers_of(r.get(f, ""))["numbers"] for f in fields)) for r in runs]
    return out, {
        "units_union": len(union_units),
        "units_common": len(common),
        "unit_abstain": unit_abstain,
        "urls": ar.stability(urls),
        "numbers": ar.stability(nums),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=None, help="runs per paper to use (default: largest balanced)")
    args = ap.parse_args()

    data, K, counts = load(args.k)
    if K < 2 or not data:
        raise SystemExit(f"Not enough runs: K={K}, papers={len(data)}")
    papers = sorted(data)
    fields = dome_fields(data[papers[0]][0])
    assert len(fields) == 21, fields
    nums = ar.Numbers()
    ar.SCRIPT = SCRIPT
    csv_log = list(csv.DictReader(open(RES / "runs.csv", encoding="utf-8")))

    # ---------------------------------------------------------------- per paper and field
    per = {}
    extra = {}
    for p in papers:
        per[p], extra[p] = paper_measures(data[p], fields)

    paper_lev = {p: ar.mean(per[p][f]["lev"] for f in fields) for p in papers}
    paper_rl = {p: ar.mean(per[p][f]["rougeL"] for f in fields) for p in papers}
    lev_mean = ar.mean(paper_lev.values())
    rl_mean = ar.mean(paper_rl.values())
    lev_ci = boot_ci(list(paper_lev.values()))
    rl_ci = boot_ci(list(paper_rl.values()))
    # Within a paper: SD of the field pairwise distances, averaged over papers; between: SD of paper means
    within_sd = ar.mean(ar.sd([per[p][f]["lev"] for f in fields]) for p in papers)
    between_sd = ar.sd(paper_lev.values())

    ident = sum(per[p][f]["identical"] for p in papers for f in fields)
    ident_norm = sum(per[p][f]["identical_norm"] for p in papers for f in fields)
    n_items = len(papers) * len(fields)
    distinct_mean = ar.mean(per[p][f]["distinct"] for p in papers for f in fields)

    # ---------------------------------------------------------------- abstention
    ab = [per[p][f]["abstain_n"] for p in papers for f in fields]
    ab_all = sum(1 for a in ab if a == K)
    ab_none = sum(1 for a in ab if a == 0)
    ab_split = n_items - ab_all - ab_none
    kappa_field = ar.fleiss_kappa(ab, K)
    unit_ab = [a for p in papers for a in extra[p]["unit_abstain"]]
    units_common = sum(extra[p]["units_common"] for p in papers)
    units_union = sum(extra[p]["units_union"] for p in papers)
    unit_same = sum(1 for a in unit_ab if a in (0, K))
    kappa_unit = ar.fleiss_kappa(unit_ab, K)

    # ---------------------------------------------------------------- links and numbers
    def pooled(kind):
        u = sum(extra[p][kind]["union"] for p in papers)
        a = sum(extra[p][kind]["in_all"] for p in papers)
        return u, a, (a / u if u else float("nan"))

    url_u, url_a, url_share = pooled("urls")
    num_u, num_a, num_share = pooled("numbers")

    # ---------------------------------------------------------------- per field
    field_rows = []
    for f in fields:
        lv = [per[p][f]["lev"] for p in papers]
        rl = [per[p][f]["rougeL"] for p in papers]
        lo, hi = boot_ci(lv)
        field_rows.append({
            "field": f, "lev": ar.mean(lv), "lev_lo": lo, "lev_hi": hi, "rougeL": ar.mean(rl),
            "identical_papers": sum(per[p][f]["identical"] for p in papers),
            "abstain_split_papers": sum(1 for p in papers if 0 < per[p][f]["abstain_n"] < K),
        })
    section_rows = []
    for s in SECTIONS:
        fs = [r for r in field_rows if r["field"].startswith(s + "/")]
        section_rows.append([s, len(fs), ar.mean(r["lev"] for r in fs), ar.mean(r["rougeL"] for r in fs),
                             sum(r["identical_papers"] for r in fs)])
    most = min(field_rows, key=lambda r: r["lev"])
    least = max(field_rows, key=lambda r: r["lev"])

    # ---------------------------------------------------------------- against March
    march_lev, march_rl, within_lev_same, march_src = [], [], [], Counter()
    for p in papers:
        m, src = march_text(p)
        march_src[src] += 1
        if m is None:
            continue
        pl = [ar.lev(r.get(f, ""), m.get(f, "")) for r in data[p] for f in fields]
        pr = [ar.rouge_l_f1(r.get(f, ""), m.get(f, "")) for r in data[p] for f in fields]
        march_lev.append(ar.mean(pl))
        march_rl.append(ar.mean(pr))
        within_lev_same.append(paper_lev[p])
    march_lev_mean = ar.mean(march_lev)
    march_rl_mean = ar.mean(march_rl)
    within_same_mean = ar.mean(within_lev_same)

    # ---------------------------------------------------------------- gate
    gate = defaultdict(list)
    for row in csv_log:
        if row["status"] != "ok" or row["pmcid"] not in data or int(row["run"]) > K:
            continue
        gate[row["pmcid"]].append((row.get("gate_answer") or "").strip().lower() == "false")
    gate_refusals = {p: sum(v) for p, v in gate.items()}
    gate_runs = sum(len(v) for v in gate.values())
    gate_refused_total = sum(gate_refusals.values())
    gate_any = sum(1 for v in gate_refusals.values() if v > 0)
    gate_all = sum(1 for p, v in gate_refusals.items() if v == len(gate[p]))
    march_refused = [p for p in papers if march_text(p)[1] == "gate_off"]
    other_answers = Counter((row.get("gate_answer") or "").strip() for row in csv_log
                            if row["status"] == "ok" and (row.get("gate_answer") or "").strip().lower() not in ("true", "false"))

    # ---------------------------------------------------------------- how many runs are enough
    suff = []
    for k in sorted({2, 3, 5, K} - {x for x in (2, 3, 5) if x > K}):
        if k < 2 or k > K:
            continue
        pl = []
        for p in papers:
            sub = data[p][:k]
            pairs = list(itertools.combinations(range(k), 2))
            pl.append(ar.mean(ar.mean(ar.lev(sub[i].get(f, ""), sub[j].get(f, "")) for i, j in pairs) for f in fields))
        lo, hi = boot_ci(pl)
        sub_ab = [sum(ar.has_abstain(r.get(f, "")) for r in data[p][:k]) for p in papers for f in fields]
        suff.append([k, ar.mean(pl), lo, hi, hi - lo, ar.fleiss_kappa(sub_ab, k)])

    # ---------------------------------------------------------------- timing
    ok_rows = [r for r in csv_log if r["status"] == "ok"]
    secs = sorted(float(r["seconds"]) for r in ok_rows)
    med_secs = secs[len(secs) // 2] if secs else float("nan")
    failed_rows = sum(1 for r in csv_log if r["status"] != "ok")  # runs whose attempts all failed (then run again)
    ok_keys = {(r["pmcid"], r["run"]) for r in ok_rows}
    still_failed = len({(r["pmcid"], r["run"]) for r in csv_log if r["status"] != "ok"} - ok_keys)
    retried = sum(1 for r in ok_rows if r["attempts"] != "1")

    # ---------------------------------------------------------------- files
    with open(RES / "per_paper.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pmcid", "runs", "mean_edit_distance", "mean_rougeL_f1", "fields_identical",
                    "urls_union", "urls_in_all", "numbers_union", "numbers_in_all", "gate_refusals", "gate_runs"])
        for p in papers:
            w.writerow([p, K, f"{paper_lev[p]:.4f}", f"{paper_rl[p]:.4f}",
                        sum(per[p][f]["identical"] for f in fields),
                        extra[p]["urls"]["union"], extra[p]["urls"]["in_all"],
                        extra[p]["numbers"]["union"], extra[p]["numbers"]["in_all"],
                        gate_refusals.get(p, ""), len(gate.get(p, []))])
    with open(RES / "per_field.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "mean_edit_distance", "ci_low", "ci_high", "mean_rougeL_f1",
                    "papers_identical", "papers_abstention_split"])
        for r in field_rows:
            w.writerow([r["field"], f"{r['lev']:.4f}", f"{r['lev_lo']:.4f}", f"{r['lev_hi']:.4f}",
                        f"{r['rougeL']:.4f}", r["identical_papers"], r["abstain_split_papers"]])

    rf = f"{OUT_REL}/summary.md"
    add = nums.add
    add("rep_papers", len(papers), "papers with balanced runs", rf)
    add("rep_k", K, "runs per paper used", rf)
    add("rep_runs_used", len(papers) * K, "runs analysed", rf)
    add("rep_runs_ok", len(ok_rows), "successful runs in the log", rf)
    add("rep_runs_failed", failed_rows, "runs whose attempts all failed, later run again", rf)
    add("rep_runs_never_ok", still_failed, "runs with no successful attempt at all", rf)
    add("rep_runs_retried", retried, "successful runs that needed the retry", rf)
    add("rep_secs_median", med_secs, "median seconds per run", rf)
    add("rep_lev_mean", lev_mean, "mean pairwise edit distance, mean over papers", rf)
    add("rep_lev_lo", lev_ci[0], "95% CI low, papers resampled", rf)
    add("rep_lev_hi", lev_ci[1], "95% CI high", rf)
    add("rep_rougel_mean", rl_mean, "mean pairwise ROUGE-L F1, mean over papers", rf)
    add("rep_rougel_lo", rl_ci[0], "95% CI low", rf)
    add("rep_rougel_hi", rl_ci[1], "95% CI high", rf)
    add("rep_lev_between_sd", between_sd, "SD of paper means", rf)
    add("rep_lev_within_sd", within_sd, "SD over fields within a paper, mean over papers", rf)
    add("rep_lev_paper_min", min(paper_lev.values()), "lowest paper mean", rf)
    add("rep_lev_paper_max", max(paper_lev.values()), "highest paper mean", rf)
    add("rep_items", n_items, "paper and field pairs", rf)
    add("rep_identical", ident, "paper and field pairs identical in all runs", rf)
    add("rep_identical_norm", ident_norm, "identical after removing format", rf)
    add("rep_distinct_mean", distinct_mean, "mean distinct texts per field", rf)
    add("rep_abstain_all", ab_all, "pairs with the phrase in all runs", rf)
    add("rep_abstain_none", ab_none, "pairs with the phrase in no run", rf)
    add("rep_abstain_split", ab_split, "pairs with the phrase in some runs", rf)
    add("rep_kappa_field", kappa_field, "Fleiss kappa, field level", rf)
    add("rep_units_union", units_union, "labelled sub-answers seen in any run", rf)
    add("rep_units_common", units_common, "sub-answers with the same label path in all runs", rf)
    add("rep_units_same_status", unit_same / len(unit_ab) if unit_ab else float("nan"), "share of common sub-answers with the same abstention status", rf)
    add("rep_kappa_unit", kappa_unit, "Fleiss kappa, sub-answer level", rf)
    add("rep_url_share", url_share, "share of distinct links in every run", rf)
    add("rep_num_share", num_share, "share of distinct numbers in every run", rf)
    add("rep_march_lev", march_lev_mean, "edit distance of the runs to the March output", rf)
    add("rep_march_rougel", march_rl_mean, "ROUGE-L F1 of the runs to the March output", rf)
    add("rep_within_same_lev", within_same_mean, "run-to-run edit distance on the same papers", rf)
    add("rep_gate_runs", gate_runs, "runs with a recorded gate answer", rf)
    add("rep_gate_refused", gate_refused_total, "runs the gate would have refused", rf)
    add("rep_gate_papers_any", gate_any, "papers refused in at least one run", rf)
    add("rep_gate_papers_all", gate_all, "papers refused in every run", rf)
    add("rep_most_stable", most["field"], "field with the lowest edit distance", rf)
    add("rep_least_stable", least["field"], "field with the highest edit distance", rf)
    for row in suff:
        add(f"rep_k{row[0]}_lev", row[1], f"mean edit distance from the first {row[0]} runs", rf)
        add(f"rep_k{row[0]}_ciw", row[4], f"width of the 95% CI from the first {row[0]} runs", rf)
    nums.write(RES / "numbers_repeat.tsv")

    # ---------------------------------------------------------------- summary
    f3 = ar.fmt
    lines = [
        "# Run-to-run variability of the final system, 30 reviewed papers",
        "",
        f"Each of the {len(papers)} papers was run {K} times with the final system (IFCA code e157c7b, Mistral Small 3.1 24B and Qwen3-Embedding-4B on AI4EOSC), "
        "with all its PDFs, no DOI and no post-processing, as in the bulk run of 2 March 2026. The relevance gate was asked in every run and its answer was recorded, "
        "but every field was answered whatever it said. The analysis uses the 21 DOME fields. Corpus figures are means over papers, with 95% bootstrap intervals that resample papers. "
        "No language model judged these runs.",
        "",
        "## In short",
        "",
        f"- {len(ok_rows)} runs succeeded; {retried} of them needed more than one attempt, and {failed_rows} runs whose attempts all failed were run again ({still_failed} still missing). A run took {med_secs / 60:.1f} minutes at the median.",
        f"- Mean pairwise edit distance {f3(lev_mean)} (95% CI {f3(lev_ci[0])} to {f3(lev_ci[1])}); mean pairwise ROUGE-L F1 {f3(rl_mean)} ({f3(rl_ci[0])} to {f3(rl_ci[1])}).",
        f"- Papers range from {f3(min(paper_lev.values()))} to {f3(max(paper_lev.values()))} in edit distance (SD between papers {f3(between_sd)}).",
        f"- {ident} of {n_items} paper and field pairs have the same text in all {K} runs ({ident_norm} after removing format).",
        f"- The phrase not enough information is in all runs for {ab_all} pairs, in none for {ab_none} and in some for {ab_split}; Fleiss kappa {f3(kappa_field)} at field level and {f3(kappa_unit)} over {units_common} sub-answers found in every run.",
        f"- {100 * url_share:.1f} percent of distinct links and {100 * num_share:.1f} percent of distinct numbers appear in every run of their paper.",
        f"- Runs against the March output: edit distance {f3(march_lev_mean)}, against {f3(within_same_mean)} between runs on the same papers.",
        f"- The relevance gate would have refused {gate_refused_total} of {gate_runs} runs; {gate_any} papers at least once and {gate_all} in every run.",
        "",
        "## By section",
        "",
        ar.md_table(["Section", "Fields", "Mean edit distance", "Mean ROUGE-L F1", "Paper and field pairs identical in all runs"], section_rows),
        "",
        f"The most stable field is {most['field']} (edit distance {f3(most['lev'])}); the least stable is {least['field']} ({f3(least['lev'])}).",
        "",
        "## Every field",
        "",
        ar.md_table(["Field", "Edit distance", "95% CI", "ROUGE-L F1", "Papers identical in all runs", "Papers with the phrase in some runs only"],
                    [[r["field"], r["lev"], f"{r['lev_lo']:.3f} to {r['lev_hi']:.3f}", r["rougeL"], r["identical_papers"], r["abstain_split_papers"]] for r in field_rows]),
        "",
        "## Every paper",
        "",
        ar.md_table(["Paper", "Edit distance", "ROUGE-L F1", "Fields identical", "Links in every run", "Numbers in every run", "Gate refusals"],
                    [[p, paper_lev[p], paper_rl[p], sum(per[p][f]["identical"] for f in fields),
                      f"{extra[p]['urls']['in_all']} of {extra[p]['urls']['union']}",
                      f"{extra[p]['numbers']['in_all']} of {extra[p]['numbers']['union']}",
                      f"{gate_refusals.get(p, 0)} of {len(gate.get(p, []))}"] for p in papers]),
        "",
        "## Relevance gate",
        "",
        f"The gate answer was recorded in {gate_runs} runs and was False in {gate_refused_total}. "
        f"Papers refused in at least one run: {gate_any}; in every run: {gate_all}. "
        f"The gate refused {len(march_refused)} of these papers in March ({', '.join(march_refused) or 'none'}); "
        + "; ".join(f"{p} {gate_refusals.get(p, 0)} of {len(gate.get(p, []))}" for p in march_refused) + "."
        + (f" Answers other than True or False: {dict(other_answers)}." if other_answers else ""),
        "",
        "## Against the March output",
        "",
        f"Every run is compared with the final-system output of 2 March 2026 for the same paper (for papers the gate refused then, the gate-off draft of 22 December). "
        f"Sources: {dict(march_src)}. Mean edit distance {f3(march_lev_mean)}, ROUGE-L F1 {f3(march_rl_mean)}; between runs on the same papers {f3(within_same_mean)}.",
        "",
        "## How many runs are enough",
        "",
        "The corpus mean recomputed from the first k runs of each paper. When the mean and the width of its interval no longer move as k grows, more runs add little.",
        "",
        ar.md_table(["Runs per paper", "Mean edit distance", "95% CI low", "95% CI high", "CI width", "Fleiss kappa, field level"], suff),
        "",
        "## Method",
        "",
        "Normalised edit distance is the Levenshtein distance divided by the length of the longer text (0 identical, 1 nothing in common). "
        "ROUGE-L F1 uses the tokens of the rouge_score package without stemming. Each field of each paper gives the mean over all pairs of runs; "
        "a paper's value is the mean over its 21 fields. A field abstains when it holds the phrase not enough information. "
        "Sub-answers are the labelled lines of a field; those with the same label path in every run are compared for abstention. "
        "Links and numbers are pooled over a paper's 21 fields. Measures and code are shared with analyse_runs.py.",
        "",
    ]
    text = "\n".join(lines)
    ar.style_check(text, "summary.md")
    (RES / "summary.md").write_text(text, encoding="utf-8")
    print(f"K={K}, papers={len(papers)}, lev={lev_mean:.3f} [{lev_ci[0]:.3f}, {lev_ci[1]:.3f}], rougeL={rl_mean:.3f}, "
          f"gate refused {gate_refused_total}/{gate_runs}, counts={dict(Counter(counts.values()))}")


if __name__ == "__main__":
    main()
