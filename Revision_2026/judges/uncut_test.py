"""Test: does the 200,000-character cut change the verdicts on the 52 papers it hit?

For DeepSeek V4 Flash and GLM 5.3 Flash, every call of the study that used a cut paper (the AlphaFold
repeated-run scoring left out) is made again twice, with the same prompt, pair and order:
  full     the whole text, main paper and every supplement
  control  the same 200,000-character cut as the study, to measure how much verdicts move on a rerun alone
Verdicts go to results/judges/uncut_test/, never to verdicts.csv, so no number in the paper changes.
Every attempt is a ledger row and passes every money check in spend.py.

  python uncut_test.py estimate
  python uncut_test.py full
  python uncut_test.py control
  python uncut_test.py analyse
"""

import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import run  # noqa: E402
import spend  # noqa: E402

JUDGES = ("dsflash", "glmflash")
OUT = spend.RESULTS / "uncut_test"
CHARS_PER_TOKEN = 3.6  # measured on earlier calls, used only for the expected cost
STAGE = {"full": "flash_uncut_full", "control": "flash_uncut_ctrl"}


SAMPLE = None  # set by "sample": 15 seeded papers, one call per paper per judge


def study_calls() -> list[tuple]:
    seen = {}
    with (spend.RESULTS / "verdicts.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["judge"] in JUDGES and r["paper_cut"] == "True" and r["stage"] != "flash_rerun":
                seen[(r["judge"], r["comparison"], r["pmcid"], r["order"])] = r["stage"]
    calls = sorted(seen)
    if SAMPLE:
        import random
        papers = random.Random(20261222).sample(sorted({c[2] for c in calls}), SAMPLE)
        first = {}
        for c in calls:
            if c[2] in papers and c[1] == "v2_vs_human":
                first.setdefault((c[0], c[2]), c)
        calls = sorted(first.values())
    return calls


def point(variant: str) -> None:
    folder = OUT / variant
    folder.mkdir(parents=True, exist_ok=True)
    run.VERDICTS = folder / "verdicts.csv"
    run.FAILURES = folder / "failures.csv"
    run.RAW = folder / "raw_replies"
    common.PAPER_CHARS = 10**9 if variant == "full" else 200_000


def estimate() -> None:
    calls = study_calls()
    out = {}
    for variant in ("full", "control"):
        point(variant)
        exp = worst = 0.0
        for judge, comparison, pmcid, order in calls:
            chars = run._chars(comparison, pmcid, order)
            exp += spend.estimate(judge, chars / CHARS_PER_TOKEN, 3000)
            worst += spend._reservation(judge, chars, spend.JUDGES[judge]["max_tokens"])
        out[variant] = {"calls": len(calls), "expected_usd_no_cache": round(exp, 4), "worst_usd": round(worst, 4)}
    t = spend.totals()
    out["ledger_total"] = round(t["all"], 4)
    out["left_under_hard_stop"] = round(spend.GLOBAL_CAP - t["all"], 4)
    out["papers"] = len({c[2] for c in calls})
    out["per_judge"] = dict(collections.Counter(c[0] for c in calls))
    print(json.dumps(out, indent=1))


def go(variant: str) -> None:
    point(variant)
    counts = run.run_calls(STAGE[variant], study_calls())
    print(json.dumps({"variant": variant, "counts": counts}))


def load(path: Path) -> dict:
    out = {}
    if path.exists():
        with path.open() as handle:
            for r in csv.DictReader(handle):
                out[(r["judge"], r["comparison"], r["pmcid"], r["order"], r["field"])] = r
    return out


def analyse() -> None:
    wanted = set(study_calls())
    orig = {k: v for k, v in load(spend.RESULTS / "verdicts.csv").items() if k[:4] in wanted}
    full, ctrl = load(OUT / "full/verdicts.csv"), load(OUT / "control/verdicts.csv")
    lines = ["# Effect of the 200,000-character cut on the 52 cut papers", ""]
    res = {}
    for judge in JUDGES + ("both",):
        keys = [k for k in orig if (judge == "both" or k[0] == judge) and k in full and k in ctrl]
        if not keys:
            continue

        def agree(a, b, col):
            return sum(a[k][col] == b[k][col] for k in keys) / len(keys)

        def share(d, col, val):
            return sum(d[k][col] == val for k in keys) / len(keys)

        row = {"fields": len(keys), "calls": len({k[:4] for k in keys}),
               "same_verdict_orig_vs_full": agree(orig, full, "verdict"),
               "same_verdict_orig_vs_control": agree(orig, ctrl, "verdict"),
               "same_verdict_control_vs_full": agree(ctrl, full, "verdict")}
        for name, d in (("orig", orig), ("control", ctrl), ("full", full)):
            row[f"copilot_better_{name}"] = share(d, "verdict", "COPILOT_BETTER")
            row[f"human_better_{name}"] = share(d, "verdict", "HUMAN_BETTER")
            row[f"tie_high_{name}"] = share(d, "verdict", "TIE_HIGH")
            row[f"tie_low_{name}"] = share(d, "verdict", "TIE_LOW")
            row[f"unsup_copilot_{name}"] = share(d, "unsupported_copilot", "True")
            row[f"unsup_human_{name}"] = share(d, "unsupported_human", "True")
        res[judge] = row
    # fields that move most from control to full, both judges
    moved = collections.Counter(k[4] for k in orig if k in full and k in ctrl and full[k]["verdict"] != ctrl[k]["verdict"])
    tot = collections.Counter(k[4] for k in orig if k in full and k in ctrl)
    res["field_change_control_to_full"] = {f: round(moved[f] / tot[f], 3) for f in sorted(tot, key=lambda f: -moved[f] / tot[f])}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "estimate"
    if "--sample" in sys.argv:
        SAMPLE = 15
    {"estimate": estimate, "full": lambda: go("full"), "control": lambda: go("control"), "analyse": analyse}[cmd]()
