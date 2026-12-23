"""Test: does DeepSeek with reasoning judge differently from the study's DeepSeek with reasoning off?

The study's DeepSeek judge is DeepSeek V4 Flash with reasoning off. This test makes the 60 prototype-vs-human
calls of Gavin's 30 papers (both orders) again with DeepSeek V4.1 Flash 1214, reasoning effort low, same prompt,
pairs, orders and 200,000-character cut. Verdicts go to results/judges/ds41_test/, never to verdicts.csv.

Significant (set before the run): a Holm-adjusted p < 0.05 for any of the six per-paper measures (paired
Wilcoxon over the 30 papers, new vs old DeepSeek), or a 95% paper-cluster bootstrap interval of the change in
linear kappa against Gavin that excludes 0.

  python ds41_test.py run
  python ds41_test.py analyse
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import run  # noqa: E402
import spend  # noqa: E402

NEW, OLD = "ds41low", "dsflash"
STAGE = "flash_ds41_p30"
OUT = spend.RESULTS / "ds41_test"
PREF = {"HUMAN_BETTER": -1, "TIE_LOW": 0, "TIE_HIGH": 0, "COPILOT_BETTER": 1}
MEASURES = {
    "copilot_better": lambda r: r["verdict"] == "COPILOT_BETTER",
    "human_better": lambda r: r["verdict"] == "HUMAN_BETTER",
    "tie": lambda r: r["verdict"] in ("TIE_HIGH", "TIE_LOW"),
    "sufficient": lambda r: r["verdict"] in ("COPILOT_BETTER", "TIE_HIGH"),
    "unsupported_copilot": lambda r: r["unsupported_copilot"] == "True",
    "unsupported_human": lambda r: r["unsupported_human"] == "True",
}


def calls() -> list[tuple]:
    o = run.orders()
    flip = {"HA": "HB", "HB": "HA"}
    return [(NEW, "v0_vs_human", p, side) for p in run.thirty() for side in (o[p], flip[o[p]])]


def go() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run.VERDICTS, run.FAILURES, run.RAW = OUT / "verdicts.csv", OUT / "failures.csv", OUT / "raw_replies"
    print(json.dumps({"counts": run.run_calls(STAGE, calls())}))


def rest_calls() -> dict[str, list[tuple]]:
    """Every other DeepSeek call of the study, same comparison, paper and order, grouped by new stage."""
    old = {}
    with (spend.RESULTS / "verdicts.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["judge"] == OLD:
                old[(r["comparison"], r["pmcid"], r["order"])] = r["stage"]
    thirty = set(run.thirty())
    out = {"flash_ds41_ho": [], "flash_ds41_v2p30": [], "flash_ds41_af": []}
    for (comp, p, order), stage in sorted(old.items()):
        if comp == "v0_vs_human":
            continue
        if stage == "flash_rerun":
            out["flash_ds41_af"].append((NEW, comp, p, order))
        elif p in thirty:
            out["flash_ds41_v2p30"].append((NEW, comp, p, order))
        else:
            out["flash_ds41_ho"].append((NEW, comp, p, order))
    return out


def go_rest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run.VERDICTS, run.FAILURES, run.RAW = OUT / "verdicts.csv", OUT / "failures.csv", OUT / "raw_replies"
    run.WORKERS_PER_JUDGE = 32
    for stage, cs in rest_calls().items():
        print(json.dumps({"stage": stage, "calls": len(cs), "counts": run.run_calls(stage, cs)}), flush=True)


def holm(ps):
    order = np.argsort(ps)
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def analyse() -> None:
    import analyse as an  # noqa: E402
    v = an.verdicts()
    with (OUT / "verdicts.csv").open() as handle:
        for r in csv.DictReader(handle):
            v[(r["judge"], r["comparison"], r["pmcid"], r["order"])][r["field"]] = r
    g = an.gavin()
    papers = run.thirty()
    o = run.orders()
    flip = {"HA": "HB", "HB": "HA"}
    judges = (OLD, NEW, "luna", "glmflash")

    def rows_of(j, p):
        return [c[f] for side in (o[p], flip[o[p]]) for c in [v.get((j, "v0_vs_human", p, side), {})] for f in common.FIELDS if f in c]

    res = {"calls_new": sum(1 for p in papers for s in (o[p], flip[o[p]]) if (NEW, "v0_vs_human", p, s) in v)}
    shares = {}
    for j in judges:
        allr = [r for p in papers for r in rows_of(j, p)]
        shares[j] = {m: float(np.mean([f(r) for r in allr])) for m, f in MEASURES.items()}
    res["shares"] = shares
    tests = {}
    for m, f in MEASURES.items():
        a = np.array([np.mean([f(r) for r in rows_of(NEW, p)]) for p in papers])
        b = np.array([np.mean([f(r) for r in rows_of(OLD, p)]) for p in papers])
        tests[m] = 1.0 if not np.any(a - b) else float(wilcoxon(a, b).pvalue)
    adj = holm(list(tests.values()))
    res["wilcoxon_new_vs_old"] = {m: {"p": round(p, 4), "p_holm": round(a, 4)} for (m, p), a in zip(tests.items(), adj)}

    def pairs(j, ps):
        xs, ys = [], []
        for p in ps:
            for side in (o[p], flip[o[p]]):
                c = v.get((j, "v0_vs_human", p, side), {})
                for f in common.FIELDS:
                    if f in c and (p, f) in g:
                        xs.append(c[f]["verdict"])
                        ys.append(g[(p, f)])
        return xs, ys

    kap = {j: an.kappa(*pairs(j, papers), weights="linear") for j in judges}
    res["kappa_linear_vs_gavin"] = {j: round(k, 4) for j, k in kap.items()}
    rng = np.random.default_rng(20261223)
    diffs = []
    for _ in range(5000):
        s = list(rng.choice(papers, len(papers)))
        diffs.append(an.kappa(*pairs(NEW, s), weights="linear") - an.kappa(*pairs(OLD, s), weights="linear"))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    res["kappa_change_new_minus_old"] = {"estimate": round(kap[NEW] - kap[OLD], 4), "ci95": [round(lo, 4), round(hi, 4)]}
    # order consistency: same verdict (from the Copilot side) in both orders
    cons = {}
    for j in judges:
        same = tot = 0
        for p in papers:
            a, b = v.get((j, "v0_vs_human", p, "HA"), {}), v.get((j, "v0_vs_human", p, "HB"), {})
            for f in common.FIELDS:
                if f in a and f in b:
                    tot += 1
                    same += a[f]["verdict"] == b[f]["verdict"]
        cons[j] = round(same / tot, 4) if tot else None
    res["order_consistency"] = cons
    # Gavin's own shares on the same pairs, for reference
    gv = [g[(p, f)] for p in papers for f in common.FIELDS if (p, f) in g]
    res["gavin_shares"] = {c: round(gv.count(c) / len(gv), 4) for c in ("COPILOT_BETTER", "HUMAN_BETTER", "TIE_HIGH", "TIE_LOW")}
    sig = any(x["p_holm"] < 0.05 for x in res["wilcoxon_new_vs_old"].values()) or lo > 0 or hi < 0
    res["significant"] = bool(sig)
    led = [r for r in spend.ledger(tracked_only=True) if r["stage"] == STAGE]
    res["cost_usd"] = round(sum(float(r["cost_usd"] or 0) for r in led), 4)
    rt = sorted(int(r["reasoning_tokens"] or 0) for r in led if r["status"] == "ok")
    res["reasoning_tokens_median"] = rt[len(rt) // 2] if rt else None
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": go, "rest": go_rest, "analyse": analyse}[sys.argv[1]]()
