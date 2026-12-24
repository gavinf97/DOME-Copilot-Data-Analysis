"""Combine the number tables into one: Revision_2026/numbers.tsv.

Input
    results/numbers_free.tsv          (stats/numbers_free.py: the free re-analyses)
    results/judges/numbers_judges.tsv (judges/analyse.py: the three LLM judges)
    results/rerun/numbers_rerun.tsv   (rerun/analyse_runs.py: the ten repeated runs on one paper)
    results/judges/numbers_rerun_judges.tsv (judges/rerun_scores.py: judge verdicts on the ten runs)
    results/gate_off/numbers_gate_off.tsv   (rerun/gate_off_compare.py: two control papers)
    results/numbers_urls_222.tsv (stats/urls_222.py), results/numbers_similarity.tsv (stats/similarity_summary.py)
Output
    numbers.tsv with the columns key, value, script, result_file. Paths are relative to Revision_2026/. Keys keep the
    names they have in their own table, so a key in numbers.tsv is the key the paper build reads. A key that appears in
    two tables stops the script.
Run
    python stats/numbers_all.py     (after any of the three tables changes, for example after judges/analyse.py)
"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT

SOURCES = [ROOT / "results" / "numbers_free.tsv",
           ROOT / "results" / "judges" / "numbers_judges.tsv",
           ROOT / "results" / "rerun" / "numbers_rerun.tsv",
           ROOT / "results" / "judges" / "numbers_rerun_judges.tsv",
           ROOT / "results" / "gate_off" / "numbers_gate_off.tsv",
           ROOT / "results" / "numbers_urls_222.tsv", ROOT / "results" / "numbers_similarity.tsv"]
OUT = ROOT / "numbers.tsv"


def rel(path: str, table: Path) -> str:
    """A path relative to Revision_2026/. A bare file name is taken to sit next to its table."""
    path = path.strip()
    if path.startswith("Revision_2026/"):
        return path[len("Revision_2026/"):]
    if path and "/" not in path:
        return str((table.parent / path).relative_to(ROOT))
    return path


def main():
    rows, seen = [], {}
    for table in SOURCES:
        with table.open(newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                key = r["key"].strip()
                if key in seen:
                    raise SystemExit(f"key {key} is in both {seen[key]} and {table.name}")
                seen[key] = table.name
                script = r["script"].strip()
                script = script[len("Revision_2026/"):] if script.startswith("Revision_2026/") else script
                rows.append({"key": key, "value": r["value"], "script": script,
                             "result_file": rel(r["result_file"], table)})
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "value", "script", "result_file"], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers from {len(SOURCES)} tables written to {OUT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
