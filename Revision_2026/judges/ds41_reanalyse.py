"""Rerun analyse.py and the two judge figures, unchanged, with DeepSeek V4.1 Flash (low reasoning) in place of
DeepSeek V4 Flash (reasoning off). Everything is written to results/judges/ds41_test/reanalysis/ and figures/;
nothing in results/judges/ itself, the paper folder or figures/final is touched.

  orig   verdicts.csv as it is (must reproduce numbers_judges.tsv)
  ds41   every dsflash call replaced by the ds41low call of the same comparison, paper and order

  python ds41_reanalyse.py           # both, then the figures for ds41
"""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spend  # noqa: E402

REAL = spend.RESULTS
TEST = REAL / "ds41_test"
OUT = TEST / "reanalysis"
COPY = ["flash_pilot_gate.json", "flash_stage1_gate.json", "failures.csv", "ledger.csv", "baseline.json",
        "skipped_gate_rejected.tsv"]
NEW_LABEL = "DeepSeek V4.1 Flash"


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
    if variant == "ds41":
        stage = {(r["comparison"], r["pmcid"], r["order"]): r["stage"] for r in base if r["judge"] == "dsflash"}
        new = [r for r in rows(TEST / "verdicts.csv") if r["judge"] == "ds41low"]
        keys = {(r["comparison"], r["pmcid"], r["order"]) for r in new}
        missing = set(stage) - keys
        if missing:
            raise SystemExit(f"{len(missing)} DeepSeek calls have no V4.1 verdict yet, e.g. {sorted(missing)[:3]}")
        base = [r for r in base if r["judge"] != "dsflash"]
        for r in new:
            r["judge"] = "dsflash"
            r["stage"] = stage[(r["comparison"], r["pmcid"], r["order"])]
        base += new
    with (folder / "verdicts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in base)
    return folder


def analyse(variant: str) -> None:
    folder = build(variant)
    spend.RESULTS = folder
    import run  # noqa: E402
    run.VERDICTS, run.FAILURES, run.RES = folder / "verdicts.csv", folder / "failures.csv", folder
    import analyse as an  # noqa: E402
    an.RES = folder
    an.write_readme = lambda *a, **k: None
    if variant == "ds41":
        an.LABEL["dsflash"] = NEW_LABEL
    an.main()
    # renamed so that the paper build, which reads every results/**/numbers*.tsv, never picks up a side test
    (folder / "numbers_judges.tsv").replace(folder / "reanalysis_numbers_judges.tsv")


def figures() -> None:
    """Fig. 5 (script fig6_manual_review.py) and Supplementary Fig. 3 (fig7_judges_heldout.py), from the ds41
    tables, saved only to ds41_test/figures."""
    figs = HERE.parent / "figures"
    out = TEST / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(figs))
    import dome_style as S  # noqa: E402
    S.PAPER_FINAL = out
    S.REPO_COPY = out
    data = OUT / "ds41"
    for script in ("fig6_manual_review.py", "fig7_judges_heldout.py"):
        src = (figs / script).read_text()
        src = src.replace('RES / "judges/', f'Path(r"{data}") / "').replace("DeepSeek V4 Flash", NEW_LABEL)
        src = "from pathlib import Path\n" + src
        exec(compile(src, script, "exec"), {"__name__": "__main__", "__file__": str(figs / script)})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for v in ("orig", "ds41"):
            subprocess.run([sys.executable, __file__, v], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, __file__, "figures"], check=True)
    elif sys.argv[1] == "figures":
        figures()
    else:
        analyse(sys.argv[1])
