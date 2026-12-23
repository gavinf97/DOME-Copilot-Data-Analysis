"""Rerun analyse.py, unchanged, with the cut-test verdicts swapped in, into results/judges/uncut_test/reanalysis/.

  orig     verdicts.csv as it is (must reproduce numbers_judges.tsv exactly)
  full     DeepSeek and GLM verdicts of the 52 cut papers replaced by the full-text ones
  control  the same calls replaced by the rerun with the same cut (rerun noise only)
GPT-5.6 Luna keeps its original verdicts in every version. Nothing in results/judges/ itself is written.

  python uncut_reanalyse.py
"""

import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spend  # noqa: E402

REAL = spend.RESULTS
OUT = REAL / "uncut_test" / "reanalysis"
COPY = ["flash_pilot_gate.json", "flash_stage1_gate.json", "failures.csv", "ledger.csv", "baseline.json",
        "skipped_gate_rejected.tsv"]


def rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def build(variant: str) -> Path:
    folder = OUT / variant
    folder.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        if (REAL / name).exists():
            shutil.copy(REAL / name, folder / name)
    base = rows(REAL / "verdicts.csv")
    fields = list(base[0])
    if variant != "orig":
        new = rows(REAL / "uncut_test" / variant / "verdicts.csv")
        swap = {(r["judge"], r["comparison"], r["pmcid"], r["order"]) for r in new}
        stage = {(r["judge"], r["comparison"], r["pmcid"], r["order"]): r["stage"] for r in base}
        base = [r for r in base if (r["judge"], r["comparison"], r["pmcid"], r["order"]) not in swap]
        for r in new:
            r["stage"] = stage[(r["judge"], r["comparison"], r["pmcid"], r["order"])]
        base += new
    with (folder / "verdicts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in base)
    return folder


def main() -> None:
    variant = sys.argv[1]
    folder = build(variant)
    spend.RESULTS = folder
    import run  # noqa: E402
    run.VERDICTS, run.FAILURES, run.RES = folder / "verdicts.csv", folder / "failures.csv", folder
    import analyse  # noqa: E402
    analyse.RES = folder
    analyse.write_readme = lambda *a, **k: None
    analyse.main()
    # renamed so that the paper build, which reads every results/**/numbers*.tsv, never picks up a side test
    (folder / "numbers_judges.tsv").replace(folder / "reanalysis_numbers_judges.tsv")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        import subprocess
        for v in ("orig", "full", "control"):
            subprocess.run([sys.executable, __file__, v], check=True, stdout=subprocess.DEVNULL)
    else:
        main()
