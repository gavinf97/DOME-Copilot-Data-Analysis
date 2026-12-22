"""Curation time for one curator, from the DOME Observatory count of AI/ML methods papers.

Input
    results/observatory_corpus_stats.json: an excerpt of the Observatory's corpus_stats answer, saved by hand on 21 Dec 2026
    (the MCP tool cannot be called from a script). "positive" is the number of papers classified as AI/ML methods papers.
Output
    results/observatory_count.md and results/observatory_count.json
Method
    Total hours = papers x hours per paper (1 and 3). One curator working alone, in two ways: 8-hour days on 220 working days a
    year (1,760 hours a year), and non-stop, 24 hours a day on 365 days a year (8,760 hours a year). Years = total hours / hours
    per year. A second line repeats the estimate for papers with a supervised learning paradigm, the case DOME was written for.
Backs in the paper
    The introduction's estimate of manual curation time and the size of the AI/ML literature (367,348 papers, 21 Dec 2026).
Run
    python stats/observatory_curation.py
"""
import json, sys
from datetime import date as Date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, md_table

HOURS_PER_YEAR = {"8-hour days, 220 working days a year": 8 * 220, "non-stop, 24 hours a day, 365 days a year": 24 * 365}
HOURS_PER_PAPER = (1, 3)


def main():
    stats = json.loads((RESULTS / "observatory_corpus_stats.json").read_text())
    n = stats["search_space"]["total"]
    assert n == stats["corpus"]["positive"]
    supervised = next(x["count"] for x in stats["facets"]["learningParadigm"] if x["value"] == "supervised")
    dome_registry = next(x["count"] for x in stats["facets"]["dataResources"] if x["value"] == "dome_registry")
    date = stats["generated"][:10]
    nice_date = Date.fromisoformat(date).strftime("%-d %b %Y")
    earlier = 367348   # figure used in the earlier plan, 6 Dec 2026

    def table(papers):
        return [{"hours_per_paper": h, "total_hours": papers * h,
                 **{f"years_{label}": papers * h / per_year for label, per_year in HOURS_PER_YEAR.items()}} for h in HOURS_PER_PAPER]

    est_all, est_sup = table(n), table(supervised)
    res = {"ai_ml_methods_papers": n, "date": date, "generated": stats["generated"], "schema_version": stats["schema_version"],
           "corpus_total": stats["corpus"]["total"], "last_classification": stats["last_classification"],
           "supervised_papers": supervised, "papers_linked_to_dome_registry": dome_registry,
           "hours_per_year": HOURS_PER_YEAR, "estimate_all_ai_ml_papers": est_all, "estimate_supervised_papers": est_sup,
           "earlier_figure": {"papers": earlier, "date": "2026-12-06"}}
    labels = list(HOURS_PER_YEAR)

    def rows(est): return [[e["hours_per_paper"], f"{e['total_hours']:,}"] + [f"{e['years_' + l]:,.1f}" for l in labels] for e in est]
    header = ["Hours per paper", "Total hours"] + [f"Years, {l}" for l in labels]
    md = ["# DOME Observatory count of AI/ML methods papers and the curation time it implies", "",
          "## Count", "",
          md_table(["Item", "Value"], [
              ["AI/ML methods papers in Europe PMC (classification positive)", f"**{n:,}**"],
              ["Date of the count", f"{nice_date} (answer generated {stats['generated']}, schema {stats['schema_version']})"],
              ["Earlier figure", f"{earlier:,} on 6 Dec 2026" + (", so the count has not changed since then" if n == earlier else f", so the count changed by {n - earlier:+,}")],
              ["Whole corpus", f"{stats['corpus']['total']:,} records: {stats['corpus']['positive']:,} positive, {stats['corpus']['negative']:,} negative, {stats['corpus']['undeterminable']:,} undeterminable"],
              ["Last classification run", f"{stats['last_classification']['timestamp'][:10]}; enrichment {stats['last_classification']['enriched_timestamp'][:10]}"],
              ["AI/ML methods papers with full text available / open access", f"{stats['search_space']['fulltextAvailable']:,} / {stats['search_space']['openAccess']:,}"],
              ["AI/ML methods papers with a supervised learning paradigm (a paper can carry more than one paradigm)", f"{supervised:,}"],
              ["Papers whose data resources include the DOME Registry", f"{dome_registry:,} ({100*dome_registry/n:.2f}% of {n:,})"]]), "",
          "The count is the Observatory's own language-model classification, checked against expert annotation as a method, with no record reviewed by hand. "
          "It covers papers classified up to the last classification run named above.", "",
          "## Curation time for one curator working alone", "",
          f"Assumptions: {HOURS_PER_PAPER[0]} hour or {HOURS_PER_PAPER[1]} hours per paper; one curator, no help. "
          f"Working time is either {list(HOURS_PER_YEAR)[0]} ({list(HOURS_PER_YEAR.values())[0]:,} hours a year) or {list(HOURS_PER_YEAR)[1]} ({list(HOURS_PER_YEAR.values())[1]:,} hours a year).", "",
          f"All {n:,} AI/ML methods papers:", "", md_table(header, rows(est_all)), "",
          f"Only the {supervised:,} papers with a supervised paradigm:", "", md_table(header, rows(est_sup)), "",
          "## Sentence for the paper", "",
          f"One curator working alone at one hour per paper would need about {est_all[0]['years_' + labels[0]]:,.0f} years of 8-hour working days "
          f"({est_all[0]['years_' + labels[1]]:,.0f} years without a break) to curate the {n:,} AI/ML methods papers that the DOME Observatory counted in Europe PMC on {nice_date}; "
          f"at three hours per paper the figures are about {est_all[1]['years_' + labels[0]]:,.0f} and {est_all[1]['years_' + labels[1]]:,.0f} years.", ""]
    (RESULTS / "observatory_count.md").write_text("\n".join(md))
    (RESULTS / "observatory_count.json").write_text(json.dumps(res, indent=2))
    print(est_all)


if __name__ == "__main__":
    main()
