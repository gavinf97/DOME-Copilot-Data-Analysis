"""Adopt DeepSeek V4.1 Flash (low reasoning) as the DeepSeek judge (Gavin, 23 Dec 2026).

The DeepSeek V4 Flash verdicts (judge key dsflash, reasoning off) are superseded. This script moves them out of
results/judges/verdicts.csv into archive/superseded_dsflash_v4_2026-12-23/ (git-ignored), together with their raw
replies, and puts in the ds41low verdicts from results/judges/ds41_test/verdicts.csv. The ledger keeps every row.
It runs once; a second run finds no dsflash rows and stops.

  python adopt_ds41.py
"""

import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spend  # noqa: E402

RES = spend.RESULTS
ARCH = HERE.parent / "archive" / "superseded_dsflash_v4_2026-12-23"


def rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    base = rows(RES / "verdicts.csv")
    fields = list(base[0])
    old = [r for r in base if r["judge"] == "dsflash"]
    if not old:
        raise SystemExit("no dsflash rows left: already adopted")
    new = [r for r in rows(RES / "ds41_test" / "verdicts.csv") if r["judge"] == "ds41low"]
    want = {(r["comparison"], r["pmcid"], r["order"]) for r in old}
    have = {(r["comparison"], r["pmcid"], r["order"]) for r in new}
    if want != have:
        raise SystemExit(f"call sets differ: missing {sorted(want - have)[:5]}, extra {sorted(have - want)[:5]}")
    ARCH.mkdir(parents=True, exist_ok=True)
    shutil.copy(RES / "verdicts.csv", ARCH / "verdicts_before_swap.csv")
    with (ARCH / "verdicts_dsflash_v4.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        w.writerows(old)
    for stage_dir in (RES / "raw_replies").iterdir():
        d = stage_dir / "dsflash"
        if d.is_dir():
            (ARCH / "raw_replies" / stage_dir.name).mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(ARCH / "raw_replies" / stage_dir.name / "dsflash"))
    src = RES / "ds41_test" / "raw_replies"
    for stage_dir in src.iterdir():
        dst = RES / "raw_replies" / stage_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        if (stage_dir / "ds41low").is_dir() and not (dst / "ds41low").exists():
            shutil.copytree(stage_dir / "ds41low", dst / "ds41low")
    out = [r for r in base if r["judge"] != "dsflash"] + new
    with (RES / "verdicts.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in fields} for r in out)
    print(f"moved {len(old)} dsflash rows ({len(want)} calls) to {ARCH}; added {len(new)} ds41low rows")


if __name__ == "__main__":
    main()
