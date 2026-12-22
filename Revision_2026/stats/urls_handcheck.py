"""Hand review of the links and identifiers that the word-for-word check did not find in the paper text.

Why
    stats/urls.py found 64.2% of the 3,031 links and identifiers of the final system's answers word for word in the paper
    text, and 80.0% once invisible characters are removed. This script reads cases that were still not found and sorts them
    by the reason, to give a corrected share of links that look fabricated. The share is an estimate from a small sample
    (30 cases per set), not a count.
Input
    The v2 answers and the pdftotext cache (as stats/urls.py), the PDFs of the sampled papers (read with pypdf for the evidence
    only; cached in raw/pypdf), and results/urls_handcheck_labels.tsv: one line per case with the class and a note, written by
    a person after reading the evidence in results/urls_handcheck_cases.tsv.
Sets
    A  the 30 random not-found mentions of the first run (seed 20261221), as in results/urls.json. Mention level.
       Repeated mentions in one long answer make this sample clustered.
    B  30 random links of the 271 distinct (paper, link) pairs still not found once invisible characters are removed
       (seed 20261221). Distinct-link level, which counts a repeated link once.
Classes (one per case, chosen by a person after reading the paper text and the pypdf text)
    check_artefact               the address is in the paper and the check missed it: invisible characters, a space, hyphen or
                                 page header at a line break, a lost dot, or Markdown link syntax in the answer
    generic_or_truncated         the home page of a resource, or a cut form of an address, that the paper names or gives
    built_from_identifier        the standard link built from an accession or DOI that the paper gives
    copy_error                   the paper's address with a small mistake in the model's copy
    only_in_supplement_or_figure the paper points to the resource, but the exact address may sit in a figure, an image or a
                                 non-PDF supplement that the text does not hold
    address_added                a specific page for a resource or tool that the paper names but gives no address for
    fabricated                   nothing in the paper leads to the address and the resource is not named
    "Unsupported" below means address_added plus fabricated: an address that the paper neither gives nor lets a reader derive.
    Whether such an address points to an existing page was not tested.
Output
    results/urls_handcheck_cases.tsv   one row per case: the evidence, the rule's suggestion, the hand label
    results/urls_handcheck.md and results/urls_handcheck.json   counts per class, Wilson 95% CIs, the corrected shares
Backs in the paper
    The corrected share of links and identifiers that look fabricated, with its interval and the sample size.
Run
    python stats/urls_handcheck.py     (writes the cases file; with the labels file present it also writes the md and json)
"""
import json, logging, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
sys.path.insert(0, str(Path(__file__).parent))
from common import PDF_DIRS, RAW, RESULTS, SEED, load_set, md_table, save
from urls import TRAIL, build_records, core, squash, squash_clean

CLASSES = {
    "check_artefact": "The address is in the paper and the check missed it (invisible characters, a space, hyphen or page header at a line break, a lost dot, or Markdown syntax in the answer)",
    "generic_or_truncated": "The home page of a resource, or a cut form of an address, that the paper names or gives",
    "built_from_identifier": "The standard link built from an accession or DOI that the paper gives",
    "copy_error": "The paper's address with a small mistake in the model's copy",
    "only_in_supplement_or_figure": "The paper points to the resource; the exact address may sit in a figure or a non-PDF supplement",
    "address_added": "A specific page for a resource or tool that the paper names but gives no address for; added by the model from its own knowledge",
    "fabricated": "Nothing in the paper leads to the address and the resource is not named: added by the model",
}
UNSUPPORTED = ("address_added", "fabricated")
GROUPS = {"In the paper, missed by the check": ("check_artefact",),
          "Generic, cut or derivable from the paper": ("generic_or_truncated", "built_from_identifier", "copy_error"),
          "Only in a supplement or figure": ("only_in_supplement_or_figure",),
          "Unsupported (likely fabrication)": UNSUPPORTED}
LABELS = RESULTS / "urls_handcheck_labels.tsv"
CASES = RESULTS / "urls_handcheck_cases.tsv"
N_SAMPLE = 30


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return [float(lo), float(hi)]


def host_of(item):
    s = re.sub(r"^[a-z]+://", "", item.strip(), flags=re.I)
    return re.split(r"[/?#]", re.sub(r"^www\.", "", s, flags=re.I))[0].lower()


def identifier_tokens(item):
    """Accession-like parts of a link: path segments and query values of 5 or more characters that hold a digit."""
    rest = re.sub(r"^[a-z]+://[^/]+", "", item, flags=re.I)
    return [t for t in re.split(r"[/?&=#]", rest) if len(t) >= 5 and re.search(r"\d", t)]


def longest_prefix(q, text):
    lo, hi = 0, len(q)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if q[:mid] in text: lo = mid
        else: hi = mid - 1
    return lo


def pypdf_text(key, pmcid):
    """Text of every PDF of the paper from pypdf (the parser the final system used), cached in raw/pypdf."""
    f = RAW / "pypdf" / key / f"{pmcid}.txt"
    if f.exists(): return f.read_text(errors="replace")
    from pypdf import PdfReader, overwrite_configuration
    overwrite_configuration(stream_parsing_work_maximum_count=100_000_000)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    parts = []
    for pdf in sorted(p for p in (PDF_DIRS[key] / pmcid).iterdir() if p.suffix.lower() == ".pdf"):
        try: parts.append("\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages))
        except Exception: parts.append("")
    text = "\n".join(parts)
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
    return text


def evidence(rec, answers):
    """Evidence for one not-found mention."""
    key, pmcid, item = rec["set"], rec["pmcid"], rec["item"]
    text = squash_clean((RAW / "text" / key / f"{pmcid}.txt").read_text(errors="replace"))
    q = squash_clean(item).rstrip(TRAIL)
    ans = answers[(key, pmcid, rec["field"])]
    py = squash_clean(pypdf_text(key, pmcid))
    host = squash_clean(host_of(item)) if rec["kind"] not in ("geo", "sra", "pdb", "uniprot", "doi") else ""
    ids = [squash_clean(t) for t in identifier_tokens(item)]
    lp = longest_prefix(q, text)
    pos = text.find(q[:lp]) if lp else -1
    ev = {"found_first_run": rec["verbatim"], "found_lenient": rec["lenient"], "found_invisible_removed": rec["clean"],
          "found_pypdf": q in py, "host_in_text": bool(host) and host in text, "identifier_in_text": any(t in text or t in py for t in ids),
          "prefix_chars_found": lp, "item_chars": len(q),
          "paper_continues": text[pos + lp: pos + lp + 40] if pos >= 0 and lp < len(q) else "", "answer_continues": q[lp: lp + 40],
          "mentions_in_answer": ans.count(item), "answer_chars": len(ans)}
    if ev["found_invisible_removed"] or ev["found_pypdf"]: ev["rule_class"] = "check_artefact"
    elif ev["identifier_in_text"]: ev["rule_class"] = "built_from_identifier"
    elif ev["found_lenient"]: ev["rule_class"] = "generic_or_truncated"
    else: ev["rule_class"] = "fabricated"
    return ev


def main():
    rec = build_records()
    sets = {k: load_set(n) for k, n in (("222", "222_v2"), ("pos", "pos_v2"))}
    answers = {(r["set"], r["pmcid"], r["field"]): str(sets[r["set"]][r["pmcid"]][r["field"]]) for r in rec}
    miss = [r for r in rec if not r["verbatim"]]
    case_a = random.Random(SEED).sample(miss, min(N_SAMPLE, len(miss)))
    urls_json = RESULTS / "urls.json"
    if urls_json.exists():   # the sample must be the one stats/urls.py wrote
        first = json.loads(urls_json.read_text())["examples_not_found"]
        assert [(e["pmcid"], e["field"], e["item"]) for e in first] == [(r["pmcid"], r["field"], r["item"]) for r in case_a]
    # distinct (paper, link) pairs not found even with invisible characters removed
    groups = defaultdict(list)
    for r in rec: groups[(r["pmcid"], r["kind"], squash(r["item"]))].append(r)
    residual = sorted(k for k, v in groups.items() if not any(x["clean"] for x in v))
    case_b = [groups[k][0] for k in random.Random(SEED).sample(residual, min(N_SAMPLE, len(residual)))]

    rows = []
    for tag, cases in (("A", case_a), ("B", case_b)):
        for i, r in enumerate(cases, 1):
            ev = evidence(r, answers)
            rows.append({"case_id": f"{tag}{i:02d}", "set": r["set"], "pmcid": r["pmcid"], "field": r["field"], "kind": r["kind"], "item": r["item"], **ev})
    cases = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    if LABELS.exists():
        lab = pd.read_csv(LABELS, sep="\t", dtype=str, keep_default_na=False)
        assert set(lab.case_id) == set(cases.case_id) and lab.case_id.is_unique, "labels must cover every case once"
        assert set(lab["class"]) <= set(CLASSES), sorted(set(lab["class"]) - set(CLASSES))
        cases = cases.merge(lab.rename(columns={"class": "hand_class", "note": "hand_note"}), on="case_id", how="left")
    cases.to_csv(CASES, sep="\t", index=False)
    print(f"cases written to {CASES.name}: {len(cases)}")
    if not LABELS.exists():
        print("no labels file yet: read the cases, then write results/urls_handcheck_labels.tsv (case_id, class, note)"); return

    # ---- population numbers (exact counts)
    n_all = len(rec); n_found0 = sum(r["verbatim"] for r in rec); n_found1 = sum(r["clean"] for r in rec)
    n_u = len(groups); n_u1 = sum(any(x["clean"] for x in v) for v in groups.values())
    res_ment = [r for r in rec if not r["clean"]]
    by_paper = Counter(r["pmcid"] for r in res_ment)
    top_pmcid, top_n = by_paper.most_common(1)[0]
    top_answers = Counter((r["set"], r["pmcid"], r["field"]) for r in res_ment).most_common(3)
    pop = {"mentions": n_all, "found_first_run": n_found0, "found_invisible_removed": n_found1,
           "not_found_first_run": n_all - n_found0, "not_found_invisible_removed": n_all - n_found1,
           "distinct_pairs": n_u, "distinct_found_invisible_removed": n_u1, "distinct_not_found": n_u - n_u1,
           "papers_with_not_found": len(by_paper), "largest_residual_paper": top_pmcid, "largest_residual_paper_mentions": top_n,
           "largest_residual_answers": [{"pmcid": b, "field": c, "mentions": m, "answer_chars": len(answers[(a, b, c)])} for (a, b, c), m in top_answers]}

    # ---- classified counts and shares
    out = {"population": pop, "classes": CLASSES, "sets": {}}
    md = ["# Hand review of links and identifiers not found in the paper text", "",
          "What was checked: every URL, DOI and accession in the final system's answers (222 registry papers and 1,012 positives that pass the gate) against the paper text "
          "(`results/urls.md`). Two random samples of 30 not-found cases were read against the paper text and the pypdf text, and sorted by the reason. "
          "**Both shares below are estimates from 30 cases each. The interval is wide and should be quoted with the sample size.**", "",
          "## Counts that need no sampling", "",
          md_table(["Measure", "Value"], [
              ["Link and identifier mentions", f"{n_all:,}"],
              ["Found word for word, first run (pdftotext)", f"{n_found0:,} ({100*n_found0/n_all:.1f}%)"],
              ["Found word for word after removing invisible characters (zero-width spaces, soft hyphens)", f"{n_found1:,} ({100*n_found1/n_all:.1f}%)"],
              ["Still not found", f"{n_all-n_found1:,} ({100*(n_all-n_found1)/n_all:.1f}%) in {len(by_paper)} papers"],
              ["Distinct (paper, link) pairs", f"{n_u:,}"],
              ["Distinct pairs found after removing invisible characters", f"{n_u1:,} ({100*n_u1/n_u:.1f}%)"],
              ["Distinct pairs still not found", f"{n_u-n_u1:,} ({100*(n_u-n_u1)/n_u:.1f}%)"],
              [f"Largest single paper among the still-not-found mentions", f"{top_pmcid}: {top_n:,} of {n_all-n_found1:,}"]]), ""]
    for tag, name, unit, total_not_found, denom, denom_name in (
            ("A", "A: 30 random not-found mentions of the first run", "mentions", n_all - n_found0, n_all, "all 3,031 mentions"),
            ("B", "B: 30 random of the distinct (paper, link) pairs still not found", "distinct pairs", n_u - n_u1, n_u, f"all {n_u:,} distinct pairs")):
        d = cases[cases.case_id.str.startswith(tag)]
        cnt = Counter(d.hand_class); n = len(d)

        def share(k):
            lo, hi = wilson(k, n)
            return {"k": k, "share": k / n, "wilson95": [lo, hi],
                    "share_of_all": {"point": total_not_found * k / n / denom, "wilson95_scaled": [total_not_found * lo / denom, total_not_found * hi / denom], "denominator": denom_name}}
        un, fab = share(sum(cnt.get(c, 0) for c in UNSUPPORTED)), share(cnt.get("fabricated", 0))
        groups4 = {g: sum(cnt.get(c, 0) for c in cs) for g, cs in GROUPS.items()}
        rule_agree = int((d.hand_class == d.rule_class).sum())
        rule_agree_un = int((d.hand_class.isin(UNSUPPORTED) == (d.rule_class == "fabricated")).sum())
        papers = d.pmcid.nunique(); vc = d.pmcid.value_counts(); top = vc.iloc[0]; top2 = int(vc.iloc[:2].sum())
        out["sets"][tag] = {"name": name, "n_cases": n, "counts": {c: cnt.get(c, 0) for c in CLASSES}, "groups": groups4,
                            "unsupported": un, "fabricated_only": fab, "unit": unit, "not_found_population": total_not_found,
                            "papers_in_sample": papers, "largest_paper_cases": int(top), "two_largest_papers_cases": top2,
                            "rule_agrees_with_hand": rule_agree, "rule_agrees_on_unsupported": rule_agree_un}

        def line(label, sh):
            return (f"{label}: {sh['k']} of {n} = {100*sh['share']:.1f}% (Wilson 95% CI {100*sh['wilson95'][0]:.1f} to {100*sh['wilson95'][1]:.1f}%) of the {total_not_found:,} not-found {unit}; "
                    f"scaled to {denom_name}: {100*sh['share_of_all']['point']:.1f}% ({100*sh['share_of_all']['wilson95_scaled'][0]:.1f} to {100*sh['share_of_all']['wilson95_scaled'][1]:.1f}%).")
        md += [f"## Set {name}", "",
               md_table(["Class", "Cases", "Meaning"], [[c, cnt.get(c, 0), CLASSES[c]] for c in CLASSES]), "",
               md_table(["Group", "Cases"], [[g, v] for g, v in groups4.items()]), "",
               line("Unsupported addresses (address_added plus fabricated), the likely fabrication share", un), "",
               line("Fabricated only (the resource is not named in the paper)", fab), "",
               f"The {n} cases come from {papers} papers; the largest paper supplies {top} of them and the two largest {top2}. The simple rule agrees with the hand label in {rule_agree} of {n} cases, "
               f"and on whether the address is unsupported in {rule_agree_un} of {n}.", ""]
    md += ["## Reading the two sets", "",
           "Both shares rest on 30 cases per set and carry the intervals shown. Set A samples mentions, so a paper whose answer repeats one link hundreds of times, or lists many datasets, fills the sample "
           "(see the paper counts of set A above); set B counts each distinct link of a paper once and is the better basis for a statement about links. "
           "Unsupported addresses can still point to existing pages: whether they do was not tested.", "",
           "## All cases", "",
           md_table(["Case", "PMCID", "Field", "Item", "In text after cleaning", "pypdf", "Identifier in text", "Rule", "Hand", "Note"],
                    [[r.case_id, r.pmcid, r.field, "`" + r.item[:70] + "`", r.found_invisible_removed, r.found_pypdf, r.identifier_in_text, r.rule_class, r.hand_class, r.hand_note]
                     for r in cases.itertuples()]), ""]
    save("urls_handcheck", out, "\n".join(md))
    print(json.dumps({t: (v["counts"], v["unsupported"]["k"], v["unsupported"]["wilson95"]) for t, v in out["sets"].items()}))


if __name__ == "__main__":
    main()
