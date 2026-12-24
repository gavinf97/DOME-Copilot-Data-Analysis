"""Judge calls, attempts and cost by stage, as in Supplementary Section C.1 and Supplementary Table 8.

Input
    results/judges/ledger.csv (every attempt), results/judges/verdicts.csv (the calls whose verdicts are used) and the
    PMCIDs of the 30 development papers in rerate/evaluation_results_30_corrected.tsv.
Rules
    The superseded DeepSeek V4 Flash judge (dsflash) and the side test on uncut papers are left out. The judges also
    rated the final system on the 30 development papers. These ratings are listed on their own row and are not in the
    totals, because those papers guided the refinement of the final system.
Output
    results/judges/calls_by_stage.md and results/judges/calls_by_stage.tsv
Run
    python stats/judge_calls.py
"""
import csv, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, ROOT, md_table

J = RESULTS / "judges"
JUDGES = ("ds41low", "luna", "glmflash")
SIDE = {"flash_uncut_full", "flash_uncut_ctrl"}
EXCLUDED = "Not counted: final system on the 30 development papers"
ORDER = ("Pilot, 3 papers, prototype against human entry", "30 development papers, prototype against human entry, both orders",
         "Held-out papers, final system, one random order", "Ten repeated runs of the AlphaFold 2 paper against the expert entry")


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


with open(ROOT / "rerate" / "evaluation_results_30_corrected.tsv", newline="") as fh:
    dev = {r["PMCID"] for r in csv.DictReader(fh, delimiter="\t")}
assert len(dev) == 30, len(dev)


def group(stage, comparison, paper):
    if stage == "flash_pilot": return ORDER[0]
    if stage in ("flash_rerun", "flash_ds41_af"): return ORDER[3]
    if comparison.startswith("v0"):
        assert paper in dev, (stage, comparison, paper)
        return ORDER[1]
    return EXCLUDED if paper in dev else ORDER[2]


attempts, cost, used = defaultdict(Counter), Counter(), Counter()
for r in rows(J / "ledger.csv"):
    if r["judge"] == "dsflash" or r["stage"] in SIDE: continue
    g = group(r["stage"], r["comparison"], r["paper"])
    attempts[g][r["judge"]] += 1
    cost[g] += float(r["cost_usd"] or 0)
for stage, _, comparison, paper, _ in {(r["stage"], r["judge"], r["comparison"], r["pmcid"], r["order"]) for r in rows(J / "verdicts.csv")}:
    used[group(stage, comparison, paper)] += 1

table = [[g, used[g]] + [attempts[g][j] for j in JUDGES] + [sum(attempts[g].values()), f"{cost[g]:.2f}"] for g in ORDER]
table.append(["All stages", sum(used[g] for g in ORDER)] + [sum(attempts[g][j] for g in ORDER) for j in JUDGES]
             + [sum(sum(attempts[g].values()) for g in ORDER), f"{sum(cost[g] for g in ORDER):.2f}"])
table.append([EXCLUDED, used[EXCLUDED]] + [attempts[EXCLUDED][j] for j in JUDGES] + [sum(attempts[EXCLUDED].values()), f"{cost[EXCLUDED]:.2f}"])
head = ["Stage", "Calls used", "Attempts, DeepSeek V4.1 Flash", "Attempts, GPT-5.6 Luna", "Attempts, GLM 5.3 Flash", "Attempts, all", "Cost, USD"]
with open(J / "calls_by_stage.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(head); w.writerows(table)
(J / "calls_by_stage.md").write_text("# Judge calls by stage\n\nAttempts include repeated calls. The last row is not in the totals, because the 30 development papers "
                                     "guided the refinement of the final system.\n\n" + md_table(head, table) + "\n")
print(md_table(head, table))
