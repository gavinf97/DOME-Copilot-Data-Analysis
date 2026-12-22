"""Corpus ID check: do the Registry entries used as the human side carry the same identifiers as the 222-paper list?

Input
    Datasets_Metadata/DOME_Registry_222_Metadata.tsv: the 222 Registry papers (columns pmid, pmcid, doi).
    DOME_Registry_Human_Reviews_258_20260205.json: the 258 Registry entries. A paper's entry is found by
    publication.pmcid after trimming, the same lookup that judges/run.py (human_canonical) uses for the human side.
    Copilot_Processed_Datasets_JSON/Copilot_222_v2_Processed_2026-03-02 and the 222 PDF folder: checked for presence.
Test
    For each of the 222 papers: is there exactly one Registry entry with that PMCID, and are its PMCID, PMID and DOI
    equal to the metadata row? DOIs are compared after trimming, lowercasing and removing a leading https://doi.org/
    or doi:. PMIDs are compared as text after trimming. An exact column also reports DOIs equal without any change.
Output
    results/corpus_ids.md and results/corpus_ids.json
Run
    python stats/corpus_ids.py
"""
import csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, META_DIR, PDF_DIRS, RESULTS, SETS, md_table

META = META_DIR / "DOME_Registry_222_Metadata.tsv"
REVIEWS = DATA / "DOME_Registry_Human_Reviews_258_20260205.json"


def norm_doi(value) -> str:
    s = "" if value is None else str(value).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def norm_id(value) -> str:
    return "" if value is None or isinstance(value, bool) else str(value).strip()


def main():
    with META.open(newline="") as fh:
        meta = list(csv.DictReader(fh, delimiter="\t"))
    entries = json.loads(REVIEWS.read_text())
    by_pmcid = {}
    for e in entries:
        p = e["publication"].get("pmcid")
        if isinstance(p, str) and p.strip():
            by_pmcid.setdefault(p.strip(), []).append(e["publication"])

    rows, mismatches = [], []
    counts = {"papers": len(meta), "unique_pmcids": len({m["pmcid"].strip() for m in meta}),
              "entry_found": 0, "entry_duplicated": 0, "pmcid_equal": 0, "pmid_equal": 0,
              "doi_equal": 0, "doi_equal_exact": 0, "all_three_equal": 0,
              "v2_json_present": 0, "pdf_folder_present": 0,
              "registry_entries_total": len(entries), "registry_entries_without_pmcid": len(entries) - sum(len(v) for v in by_pmcid.values())}
    for m in meta:
        pmcid = m["pmcid"].strip()
        found = by_pmcid.get(pmcid, [])
        pub = found[-1] if found else {}
        r = {"pmcid": pmcid,
             "entry_found": bool(found),
             "pmcid_equal": bool(found) and norm_id(pub.get("pmcid")) == pmcid,
             "pmid_equal": bool(found) and norm_id(pub.get("pmid")) == norm_id(m["pmid"]),
             "doi_equal": bool(found) and norm_doi(pub.get("doi")) == norm_doi(m["doi"]),
             "doi_equal_exact": bool(found) and str(pub.get("doi", "")) == m["doi"],
             "v2_json_present": (SETS["222_v2"] / f"{pmcid}.json").exists(),
             "pdf_folder_present": (PDF_DIRS["222"] / pmcid).is_dir()}
        counts["entry_found"] += r["entry_found"]
        counts["entry_duplicated"] += len(found) > 1
        for k in ("pmcid_equal", "pmid_equal", "doi_equal", "doi_equal_exact", "v2_json_present", "pdf_folder_present"):
            counts[k] += r[k]
        r["all_three_equal"] = r["pmcid_equal"] and r["pmid_equal"] and r["doi_equal"]
        counts["all_three_equal"] += r["all_three_equal"]
        rows.append(r)
        if not r["all_three_equal"]:
            mismatches.append({"pmcid": pmcid,
                               "metadata_pmid": m["pmid"], "registry_pmid": norm_id(pub.get("pmid")),
                               "metadata_doi": m["doi"], "registry_doi": "" if not found else str(pub.get("doi", ""))})

    listed = {m["pmcid"].strip() for m in meta}
    counts["registry_pmcids_not_in_list"] = sorted(set(by_pmcid) - listed)
    doi_case_only = [r["pmcid"] for r in rows if r["doi_equal"] and not r["doi_equal_exact"]]
    (RESULTS / "corpus_ids.json").write_text(json.dumps(
        {"counts": counts, "mismatches": mismatches, "doi_equal_only_after_normalising": doi_case_only}, indent=2))

    n = counts["papers"]
    md = ["# Corpus ID check: Registry entries against the 222-paper list", "",
          "Script: `stats/corpus_ids.py`. Reference: `Datasets_Metadata/DOME_Registry_222_Metadata.tsv`. "
          "Human side: `DOME_Registry_Human_Reviews_258_20260205.json`, each paper's entry found by its PMCID, "
          "as the judges script does. DOIs are compared after trimming, lowercasing and removing a doi.org prefix.", "",
          md_table(["Check", "Papers", "Of"], [
              ["Distinct PMCIDs in the list", counts["unique_pmcids"], n],
              ["Registry entry found by PMCID", counts["entry_found"], n],
              ["More than one Registry entry for the PMCID", counts["entry_duplicated"], n],
              ["PMCID equal", counts["pmcid_equal"], n],
              ["PMID equal", counts["pmid_equal"], n],
              ["DOI equal", counts["doi_equal"], n],
              ["DOI equal with no change at all", counts["doi_equal_exact"], n],
              ["PMCID, PMID and DOI all equal", counts["all_three_equal"], n],
              ["Final system output file present", counts["v2_json_present"], n],
              ["PDF folder present", counts["pdf_folder_present"], n]]), "",
          f"The Registry file holds {counts['registry_entries_total']} entries; "
          f"{counts['registry_entries_without_pmcid']} of them have no PMCID and cannot be matched to a paper, and "
          f"{len(counts['registry_pmcids_not_in_list'])} have a PMCID outside the 222 "
          f"({', '.join(counts['registry_pmcids_not_in_list']) or 'none'}).", ""]
    if mismatches:
        md += ["## Mismatches", "",
               md_table(["PMCID", "PMID in list", "PMID in Registry", "DOI in list", "DOI in Registry"],
                        [[x["pmcid"], x["metadata_pmid"], x["registry_pmid"], x["metadata_doi"], x["registry_doi"]]
                         for x in mismatches]), ""]
    else:
        md += ["No mismatch: every one of the 222 papers has one Registry entry with the same PMCID, PMID and DOI.", ""]
    if doi_case_only:
        md += [f"DOIs equal only after normalising (case or prefix): {', '.join(doi_case_only)}.", ""]
    (RESULTS / "corpus_ids.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
