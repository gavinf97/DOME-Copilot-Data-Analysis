"""Check that the human side of the 30-paper evaluation belongs to the papers it is filed under.

Input
    Human_30_Copilot_vs_Human_Evaluations_Interface/evaluation_results.tsv: column Value_A_Human holds the human text the
    rater saw for each of the 21 DOME fields of each paper.
    DOME_Registry_Human_Reviews_258_20260205.json: the 258 Registry entries; a paper's own entry is found by publication.pmcid.
Test
    For every paper and field, is the TSV text equal to the paper's own Registry entry? Equal means identical after trimming
    and collapsing white space; an empty field equals an empty field. A paper is flagged when fewer than half of its 21
    fields match. For a flagged paper, every other Registry entry is scored by the number of non-empty fields with identical
    text and by the mean text similarity (difflib ratio on lower-cased letters and digits, first 400 characters).
Output
    results/human_side_check.tsv   PMCID, field, exact_match_with_own_registry_entry (30 papers x 21 fields)
    results/human_side_check.json  per-paper counts, flagged papers, best matching other entries
    results/human_side_check.md    the "Data check" section that results/human28.md repeats in short
Backs in the paper
    The exclusion of PMC2752621 (PineSAP) and PMC3967921 (Cdx2 ChIP-seq) from the main human analysis, whose human text
    is about other papers: stats/human30.py --exclude PMC2752621,PMC3967921 --tag human28.
Run
    python stats/check_human_side.py
"""
import difflib, json, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RESULTS, md_table

EVAL = DATA / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv"
REVIEWS = DATA / "DOME_Registry_Human_Reviews_258_20260205.json"
FLAG_BELOW = 0.5     # a paper is flagged when fewer than this share of its fields match
MATCH_SIMILARITY = 0.6   # mean similarity from which another entry counts as the source of the file text
TOP = 3              # best matching other entries listed per flagged paper


def squeeze(s): return " ".join(str(s).split())
def letters(s): return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def own_text(entry, field):
    section, key = field.split("/")
    v = entry.get(section, {}).get(key)
    return "" if v is None else str(v)


def similarity(a, b):
    a, b = letters(a), letters(b)
    return difflib.SequenceMatcher(None, a[:400], b[:400]).ratio() if len(a) >= 8 and len(b) >= 8 else None


def compute(eval_path=EVAL):
    """Return (rows, summary): one row per paper and field, and the per-paper summary with the flagged papers.
    eval_path: the rating file to check (default the original evaluation_results.tsv)."""
    ev = pd.read_csv(eval_path, sep="\t", dtype=str, keep_default_na=False)
    ev = ev[(ev.Rank != "") & ~ev.Field.str.startswith("publication/")]
    entries = json.loads(REVIEWS.read_text())
    own = {e["publication"]["pmcid"]: e for e in entries if isinstance(e["publication"].get("pmcid"), str)}
    rows, papers = [], {}
    for pmcid, g in sorted(ev.groupby("PMCID")):
        entry = own[pmcid]
        res = {"pmcid": pmcid, "title": entry["publication"].get("title"), "fields": len(g), "exact_matches": 0,
               "file_nonempty": 0, "empty_in_file_filled_in_entry": 0, "filled_in_file_empty_in_entry": 0, "differ_both_filled": 0}
        for _, r in g.sort_values("Field").iterrows():
            a, b = squeeze(r.Value_A_Human), squeeze(own_text(entry, r.Field))
            same = a == b
            rows.append({"PMCID": pmcid, "field": r.Field, "exact_match_with_own_registry_entry": same})
            res["exact_matches"] += same
            res["file_nonempty"] += bool(a)
            if not same:
                if not a: res["empty_in_file_filled_in_entry"] += 1
                elif not b: res["filled_in_file_empty_in_entry"] += 1
                else: res["differ_both_filled"] += 1
        res["flagged"] = res["exact_matches"] < FLAG_BELOW * res["fields"]
        papers[pmcid] = res
    for pmcid, res in papers.items():
        if not res["flagged"]: continue
        g = ev[ev.PMCID == pmcid]
        file_text = {r.Field: r.Value_A_Human for _, r in g.iterrows() if r.Value_A_Human.strip()}
        scored = []
        for e in entries:
            if e is own[pmcid]: continue
            n_same, sims = 0, []
            for field, text in file_text.items():
                n_same += squeeze(text) == squeeze(own_text(e, field))
                s = similarity(text, own_text(e, field))
                if s is not None: sims.append(s)
            pub = e["publication"]
            scored.append({"pmcid": pub["pmcid"] if isinstance(pub.get("pmcid"), str) else None, "doi": pub.get("doi"),
                           "title": pub.get("title"), "identical_nonempty_fields": int(n_same),
                           "mean_similarity": float(sum(sims) / len(sims)) if sims else 0.0, "fields_compared": len(sims)})
        scored.sort(key=lambda x: (x["mean_similarity"], x["identical_nonempty_fields"]), reverse=True)
        res["file_provenance_starts"] = file_text.get("dataset/provenance", "")[:120]
        res["best_matching_other_entries"] = scored[:TOP]
    flagged = [p for p, r in papers.items() if r["flagged"]]
    summary = {"papers": list(papers.values()), "flagged": flagged, "n_papers": len(papers),
               "papers_matching_all_fields": sum(r["exact_matches"] == r["fields"] for r in papers.values()),
               "flag_rule": f"fewer than {FLAG_BELOW:.0%} of the fields equal the paper's own Registry entry"}
    return rows, summary


def data_check_md(summary, heading="## Data check", detail=False, file_label="evaluation_results.tsv"):
    """The Data check section: match counts for all papers, the flagged papers and the entries that best match their text.

    detail=False is the short form repeated in results/human28.md; detail=True adds the top matching entries per flagged paper."""
    P = {r["pmcid"]: r for r in summary["papers"]}
    n = summary["n_papers"]; fields = summary["papers"][0]["fields"]
    out = [heading, "",
           f"Test: is the human text in `{file_label}` equal to the paper's own entry in `DOME_Registry_Human_Reviews_258_20260205.json` "
           f"(identical after trimming and collapsing white space; an empty field equals an empty field)? "
           f"{summary['papers_matching_all_fields']} of {n} papers match in all {fields} fields. Papers with fewer matches:", ""]
    low = sorted((r for r in P.values() if r["exact_matches"] < r["fields"]), key=lambda r: r["exact_matches"])
    out.append(md_table(["PMCID", "Title", f"Fields equal (of {fields})", "Empty in file, filled in entry", "Filled in file, empty in entry", "Both filled, different", "Flagged"],
                        [[r["pmcid"], (r["title"] or "")[:70], r["exact_matches"], r["empty_in_file_filled_in_entry"], r["filled_in_file_empty_in_entry"],
                          r["differ_both_filled"], "yes" if r["flagged"] else "no"] for r in low]))
    rule = summary['flag_rule'].split(' when ')[-1] if ' when ' in summary['flag_rule'] else summary['flag_rule']
    out += ["", f"A paper is flagged when {rule}. " + ("The flagged papers have human text that is about other papers:"
            if summary["flagged"] else "No paper is flagged."), ""]
    for pmcid in summary["flagged"]:
        r = P[pmcid]; best = r["best_matching_other_entries"][0]
        start = squeeze(r["file_provenance_starts"])[:100]
        label = best["pmcid"] or f"DOI {best['doi']}"
        if best["mean_similarity"] >= MATCH_SIMILARITY:
            where = (f"it matches the entry of {label} ({squeeze(best['title'] or '')[:70]}): {best['identical_nonempty_fields']} of {r['file_nonempty']} "
                     f"non-empty fields identical, mean similarity {best['mean_similarity']:.2f}")
        else:
            where = (f"no Registry entry matches it (best: {label}, mean similarity {best['mean_similarity']:.2f}, "
                     f"{best['identical_nonempty_fields']} of {r['file_nonempty']} non-empty fields identical)")
        out.append(f"- {pmcid} ({squeeze(r['title'] or '')[:60]}): the file text starts \"{start}\"; {where}.")
    if detail:
        for pmcid in summary["flagged"]:
            r = P[pmcid]
            out += ["", f"Best matching other Registry entries for {pmcid}:", "",
                    md_table(["PMCID", "Title", "Identical non-empty fields", "Mean similarity"],
                             [[b["pmcid"] or "no PMCID (" + str(b["doi"]) + ")", squeeze(b["title"] or "")[:80], f"{b['identical_nonempty_fields']} of {r['file_nonempty']}",
                               f"{b['mean_similarity']:.2f}"] for b in r["best_matching_other_entries"]])]
    return "\n".join(out) + "\n"


def main():
    rows, summary = compute()
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "human_side_check.tsv", sep="\t", index=False)
    (RESULTS / "human_side_check.json").write_text(json.dumps(summary, indent=2))
    md = ["# Human side of the 30-paper evaluation: data check", "", data_check_md(summary, heading="## Result", detail=True)]
    (RESULTS / "human_side_check.md").write_text("\n".join(md))
    print("flagged:", summary["flagged"], "| all fields equal:", summary["papers_matching_all_fields"], "of", summary["n_papers"])


if __name__ == "__main__":
    main()
