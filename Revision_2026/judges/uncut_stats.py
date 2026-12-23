"""Significance of the cut test, paired by paper (python uncut_stats.py).

For each judge and pooled: per paper, the share of fields with each outcome (Copilot better, human better,
sufficient = Copilot better or TIE_HIGH, preference, unsupported Copilot, unsupported human) under the
original cut verdicts, the cut rerun (control) and the full text. Paired Wilcoxon signed-rank tests over the
52 papers: full vs control (the cut effect beyond rerun noise) and full vs original. Holm correction over the
tests. Also McNemar on fields: does the full text change a verdict from the original more often than a
rerun with the cut does? Writes results/judges/uncut_test/stats.md and stats.tsv.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spend  # noqa: E402
import uncut_test  # noqa: E402

OUT = spend.RESULTS / "uncut_test"
PREF = {"HUMAN_BETTER": -1, "TIE_LOW": 0, "TIE_HIGH": 0, "COPILOT_BETTER": 1}
MEASURES = {
    "copilot_better": lambda r: r["verdict"] == "COPILOT_BETTER",
    "human_better": lambda r: r["verdict"] == "HUMAN_BETTER",
    "sufficient": lambda r: r["verdict"] in ("COPILOT_BETTER", "TIE_HIGH"),
    "preference": lambda r: PREF[r["verdict"]],
    "unsupported_copilot": lambda r: r["unsupported_copilot"] == "True",
    "unsupported_human": lambda r: r["unsupported_human"] == "True",
}


def holm(ps):
    order = np.argsort(ps)
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def main() -> None:
    wanted = set(uncut_test.study_calls())
    orig = {k: v for k, v in uncut_test.load(spend.RESULTS / "verdicts.csv").items() if k[:4] in wanted}
    full = uncut_test.load(OUT / "full/verdicts.csv")
    ctrl = uncut_test.load(OUT / "control/verdicts.csv")
    keys = [k for k in orig if k in full and k in ctrl]
    rows = []
    for judge in ("dsflash", "glmflash", "both"):
        ks = [k for k in keys if judge == "both" or k[0] == judge]
        for name, f in MEASURES.items():
            per = defaultdict(lambda: {"o": [], "c": [], "f": []})
            for k in ks:
                per[k[2]]["o"].append(float(f(orig[k])))
                per[k[2]]["c"].append(float(f(ctrl[k])))
                per[k[2]]["f"].append(float(f(full[k])))
            o = np.array([np.mean(v["o"]) for v in per.values()])
            c = np.array([np.mean(v["c"]) for v in per.values()])
            fu = np.array([np.mean(v["f"]) for v in per.values()])

            def p(a, b):
                d = a - b
                return 1.0 if not np.any(d) else float(wilcoxon(a, b, zero_method="wilcox").pvalue)

            rows.append({"judge": judge, "measure": name, "papers": len(per), "fields": len(ks),
                         "orig": np.mean([x for v in per.values() for x in v["o"]]),
                         "control": np.mean([x for v in per.values() for x in v["c"]]),
                         "full": np.mean([x for v in per.values() for x in v["f"]]),
                         "p_full_vs_control": p(fu, c), "p_full_vs_orig": p(fu, o), "p_control_vs_orig": p(c, o)})
    for col in ("p_full_vs_control", "p_full_vs_orig"):
        adj = holm([r[col] for r in rows])
        for r, a in zip(rows, adj):
            r[col + "_holm"] = a
    # McNemar on fields: changed from original by the full text vs changed by the rerun with the cut
    mc = []
    for judge in ("dsflash", "glmflash", "both"):
        ks = [k for k in keys if judge == "both" or k[0] == judge]
        fd = [full[k]["verdict"] != orig[k]["verdict"] for k in ks]
        cd = [ctrl[k]["verdict"] != orig[k]["verdict"] for k in ks]
        b = sum(x and not y for x, y in zip(fd, cd))
        c = sum(y and not x for x, y in zip(fd, cd))
        mc.append({"judge": judge, "fields": len(ks), "changed_by_full": sum(fd) / len(ks), "changed_by_rerun": sum(cd) / len(ks),
                   "full_only": b, "rerun_only": c, "p_mcnemar": binomtest(b, b + c).pvalue if b + c else 1.0})
    with (OUT / "stats.tsv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    md = ["# Cut test: significance", "",
          f"{len({k[2] for k in keys})} papers, {len({k[:4] for k in keys})} calls, {len(keys)} fields. Shares over fields; tests paired by paper (Wilcoxon signed-rank), Holm over the {len(rows)} tests of each column.", "",
          "| Judge | Measure | Original | Rerun with cut | Full text | p full vs rerun (Holm) | p full vs original (Holm) | p rerun vs original |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['judge']} | {r['measure']} | {r['orig']:.3f} | {r['control']:.3f} | {r['full']:.3f} | "
                  f"{r['p_full_vs_control']:.3f} ({r['p_full_vs_control_holm']:.3f}) | {r['p_full_vs_orig']:.3f} ({r['p_full_vs_orig_holm']:.3f}) | {r['p_control_vs_orig']:.3f} |")
    md += ["", "Verdict changes against the original (McNemar on fields):", "",
           "| Judge | Fields | Changed by full text | Changed by rerun with cut | Full only | Rerun only | p |", "|---|---|---|---|---|---|---|"]
    for m in mc:
        md.append(f"| {m['judge']} | {m['fields']} | {m['changed_by_full']:.3f} | {m['changed_by_rerun']:.3f} | {m['full_only']} | {m['rerun_only']} | {m['p_mcnemar']:.3f} |")
    (OUT / "stats.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
