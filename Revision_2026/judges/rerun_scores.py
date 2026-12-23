#!/usr/bin/env python3
"""
Judge verdicts on the ten repeated runs of the AlphaFold 2 paper (stage flash_rerun in results/judges/verdicts.csv).

Each run was rated by the three judges against the expert entry of the paper, 21 fields per run. This script reads
those verdicts, takes the majority of the three judges per run and field (at least two agree), and reports how much
the verdicts change from run to run. It makes no calls and costs nothing.

Writes results/judges/rerun_scores.md and results/judges/numbers_rerun_judges.tsv.
"""
import csv
from collections import Counter
from pathlib import Path
from statistics import median

RES = Path(__file__).resolve().parents[1] / "results" / "judges"
JUDGES = {"ds41low": "DeepSeek V4.1 Flash", "luna": "GPT-5.6 Luna", "glmflash": "GLM 5.3 Flash"}
SUFF = {"COPILOT_BETTER", "TIE_HIGH"}

rows = [r for r in csv.DictReader((RES / "verdicts.csv").open()) if r["stage"] in ("flash_rerun", "flash_ds41_af")]
runs = sorted({r["comparison"] for r in rows})
fields = sorted({r["field"] for r in rows})
assert len(runs) == 10 and len(fields) == 21, (len(runs), len(fields))
by = {}
for r in rows:
    by.setdefault((r["comparison"], r["field"]), {})[r["judge"]] = r["verdict"]
assert all(len(v) == 3 for v in by.values())


def majority(vs):
    v, k = Counter(vs).most_common(1)[0]
    return v if k >= 2 else None


maj = {key: majority(list(v.values())) for key, v in by.items()}
per_run = []
for run in runs:
    ms = [maj[(run, f)] for f in fields]
    per_run.append({"run": run, "copilot_better": sum(m == "COPILOT_BETTER" for m in ms),
                    "human_better": sum(m == "HUMAN_BETTER" for m in ms),
                    "sufficient": sum(m in SUFF for m in ms), "no_majority": sum(m is None for m in ms)})
stable = [f for f in fields if len({maj[(run, f)] for run in runs}) == 1]
mostly = [f for f in fields if Counter(maj[(run, f)] for run in runs).most_common(1)[0][1] >= 8]
judge_share = {j: [sum(by[(run, f)][j] == "COPILOT_BETTER" for f in fields) / len(fields) for run in runs] for j in JUDGES}

cb = [p["copilot_better"] for p in per_run]
su = [p["sufficient"] for p in per_run]
numbers = [
    ("rj.runs", len(runs), "runs rated"),
    ("rj.cb_min", min(cb), "fewest fields per run where the judge majority found DOME Copilot better than the expert entry"),
    ("rj.cb_max", max(cb), "most such fields per run"),
    ("rj.cb_median", f"{median(cb):g}", "median such fields per run"),
    ("rj.suff_min", min(su), "fewest sufficient fields per run (majority Copilot better or tie at high quality)"),
    ("rj.suff_max", max(su), "most sufficient fields per run"),
    ("rj.fields_same_all", len(stable), "fields with the same majority verdict in all ten runs"),
    ("rj.fields_same_8", len(mostly), "fields with the same majority verdict in at least eight of the ten runs"),
]
for j in JUDGES:
    numbers.append((f"rj.{j}.cb_min_pct", f"{100 * min(judge_share[j]):.0f}", f"{JUDGES[j]}: lowest share of fields Copilot better in one run"))
    numbers.append((f"rj.{j}.cb_max_pct", f"{100 * max(judge_share[j]):.0f}", f"{JUDGES[j]}: highest share"))

with (RES / "numbers_rerun_judges.tsv").open("w") as f:
    f.write("key\tvalue\tnote\tscript\tresult_file\n")
    for k, v, note in numbers:
        f.write(f"{k}\t{v}\t{note}\tRevision_2026/judges/rerun_scores.py\trerun_scores.md\n")

md = ["# Judge verdicts on the ten repeated runs", "",
      "The three judges rated each of the ten runs of the AlphaFold 2 paper (PMC8371605) against the expert entry of the "
      "paper, 21 fields per run, with the same prompt as the other comparisons. Majority: at least two of three judges agree.", "",
      "| Run | Majority Copilot better | Majority human better | Sufficient (Copilot better or tie at high quality) | No majority |",
      "|---|---|---|---|---|"]
for p in per_run:
    md.append(f"| {p['run'].replace('_vs_expert', '')} | {p['copilot_better']} | {p['human_better']} | {p['sufficient']} | {p['no_majority']} |")
md += ["", f"Fields with the same majority verdict in all ten runs: {len(stable)} of 21. In at least eight runs: {len(mostly)}.", "",
       "Share of fields rated Copilot better per run, by judge (lowest to highest over the ten runs): " +
       "; ".join(f"{JUDGES[j]} {100 * min(s):.0f}% to {100 * max(s):.0f}%" for j, s in judge_share.items()) + "."]
(RES / "rerun_scores.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
