"""Agreement and preference statistics for the three-judge study. Free: no model calls.

  python analyse.py        # writes every table, numbers_judges.tsv and README.md in results/judges/

Ordinal coding of a verdict, from the Copilot side's point of view:
  HUMAN_BETTER = 0 < TIE_LOW = 1 < TIE_HIGH = 2 < COPILOT_BETTER = 3
Weighted kappa uses linear weights (quadratic weights are reported as well).
Win/tie/loss collapse: COPILOT_BETTER = win, TIE_HIGH and TIE_LOW = tie, HUMAN_BETTER = loss.
Preference: +1 Copilot better, 0 tie, -1 human better. Sufficiency: Copilot better or TIE_HIGH.
"Primary order" is the random A/B side of each paper (seed 20261221); stage 2 uses only that order.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import run  # noqa: E402
import spend  # noqa: E402

RES = spend.RESULTS
SCRIPT = "Revision_2026/judges/analyse.py"
CLASSES = ["HUMAN_BETTER", "TIE_LOW", "TIE_HIGH", "COPILOT_BETTER"]
ORD = {c: i for i, c in enumerate(CLASSES)}
PREF = {"HUMAN_BETTER": -1, "TIE_LOW": 0, "TIE_HIGH": 0, "COPILOT_BETTER": 1}
WTL = {"HUMAN_BETTER": "loss", "TIE_LOW": "tie", "TIE_HIGH": "tie", "COPILOT_BETTER": "win"}
JUDGES = run.JUDGE_NAMES
LABEL = {"ds41low": "DeepSeek V4.1 Flash", "dsflash": "DeepSeek V4 Flash (superseded)", "luna": "GPT-5.6 Luna", "glmflash": "GLM 5.3 Flash",
         "gavin": "Gavin (human rater)", "majority": "Judge majority"}
MISJOINED = ["PMC2752621", "PMC3967921"]  # TSV human side is another paper's text; prototype verdicts now use the registry entry
# Gavin re-rated the two papers above against their own Registry entries on 22 Dec 2026 (rerate/). His ratings are read
# from rerate/evaluation_results_30_corrected.tsv, so agreement with Gavin uses all 30 papers (_p30, primary); the 28
# papers without the two (_p28) are a sensitivity analysis. Without the corrected file the two papers are left out.
GAVIN_CORRECTED = Path(__file__).resolve().parent.parent / "rerate" / "evaluation_results_30_corrected.tsv"
GAVIN_EXCLUDE = () if GAVIN_CORRECTED.exists() else tuple(MISJOINED)
SETS = (("p30", ()), ("p28", tuple(MISJOINED)))
B = 10_000
SEED = 20261221
NUMBERS: list[dict] = []
ORDER_ROWS: list[dict] = []
PVF_ROWS: list[dict] = []


def note(key, value, text, result_file):
    NUMBERS.append({"key": key, "value": value, "note": text, "script": SCRIPT, "result_file": result_file})


# ---------------------------------------------------------------- data

def verdicts() -> dict:
    """{(judge, comparison, pmcid, order): {field: row}}"""
    out = defaultdict(dict)
    if run.VERDICTS.exists():
        with run.VERDICTS.open() as handle:
            for r in csv.DictReader(handle):
                out[(r["judge"], r["comparison"], r["pmcid"], r["order"])][r["field"]] = r
    return out


def gavin() -> dict:
    """Gavin's ratings, from the corrected 30-paper file when it exists (see GAVIN_EXCLUDE)."""
    if not GAVIN_CORRECTED.exists():
        return {(r["PMCID"], r["Field"]): run.GAVIN[r["Rank"]] for r in run.gavin_rows()}
    with GAVIN_CORRECTED.open() as handle:
        rows = [r for r in csv.DictReader(handle, delimiter="\t") if not r["Field"].startswith("publication/")]
    return {(r["PMCID"], r["Field"]): run.GAVIN[r["Rank"]] for r in rows if r["Rank"] in run.GAVIN}


def gate_rejected() -> set:
    bad = set()
    for p in run.papers222():
        a = common.answers(run.V2_DIR / f"{p}.json")
        if any("Not a relevant AI or machine learning publication" in v for v in a.values()):
            bad.add(p)
    return bad


# ---------------------------------------------------------------- statistics

def kappa(x: list[str], y: list[str], weights: str | None = None, classes=CLASSES) -> float:
    k = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    m = np.zeros((k, k))
    for a, b in zip(x, y):
        m[idx[a], idx[b]] += 1
    n = m.sum()
    if n == 0:
        return float("nan")
    i, j = np.indices((k, k))
    w = {None: (i != j).astype(float), "linear": np.abs(i - j) / (k - 1), "quadratic": ((i - j) / (k - 1)) ** 2}[weights]
    expected = np.outer(m.sum(1), m.sum(0)) / n
    denom = (w * expected).sum()
    return float(1 - (w * m).sum() / denom) if denom else float("nan")


def fleiss(items: list[list[str]], classes=CLASSES) -> float:
    counts = np.array([[sum(1 for v in it if v == c) for c in classes] for it in items], float)
    n = counts.sum(1)[0]
    p_j = counts.sum(0) / counts.sum()
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe))


def kripp_ordinal(units: list[list[int]], k: int = 4) -> float:
    """Krippendorff's alpha, ordinal metric. units: ratings per unit as integer codes 0..k-1."""
    o = np.zeros((k, k))
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[u[a], u[b]] += 1 / (m - 1)
    nc = o.sum(1)
    n = nc.sum()
    d = np.zeros((k, k))
    for c in range(k):
        for e in range(k):
            lo, hi = min(c, e), max(c, e)
            d[c, e] = (nc[lo:hi + 1].sum() - (nc[c] + nc[e]) / 2) ** 2
    do = (o * d).sum() / n
    de = (np.outer(nc, nc) * d).sum() / (n * (n - 1))
    return float(1 - do / de)


def cluster_ci(per_paper: dict[str, list[str]]) -> dict:
    """Rates with 95% cluster bootstrap CIs, resampling papers (10,000 resamples, seed 20261221)."""
    papers = sorted(per_paper)
    arr = np.array([[sum(v == "COPILOT_BETTER" for v in per_paper[p]), sum(v == "HUMAN_BETTER" for v in per_paper[p]),
                     sum(PREF[v] for v in per_paper[p]), sum(v in ("COPILOT_BETTER", "TIE_HIGH") for v in per_paper[p]),
                     len(per_paper[p])] for p in papers], float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(papers), size=(B, len(papers)))
    boot = arr[idx].sum(1)
    total = arr.sum(0)
    out = {}
    for i, name in enumerate(["copilot_win_rate", "human_win_rate", "mean_preference", "sufficiency_rate"]):
        est = total[i] / total[4]
        b = boot[:, i] / boot[:, 4]
        out[name] = (round(float(est), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4))
    out["n_pairs"] = int(total[4])
    out["n_papers"] = len(papers)
    return out


def bh(pvalues: list[float]) -> list[float]:
    p = np.array(pvalues)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out.tolist()


def majority(vs: list[str]) -> str:
    c = Counter(vs).most_common()
    return c[0][0] if c[0][1] >= 2 else "NO_MAJORITY"


def write_tsv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (RES / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- analyses

def judge_vs_gavin(v: dict, g: dict, order_mode: str, exclude=()) -> dict:
    """Per judge: verdict lists aligned with Gavin on the prototype pairs. order_mode: primary, other, both."""
    o = run.orders()
    flip = {"HA": "HB", "HB": "HA"}
    out = {}
    for j in JUDGES:
        xs, ys = [], []
        for p in run.thirty():
            if p in exclude:
                continue
            modes = {"primary": [o[p]], "other": [flip[o[p]]], "both": [o[p], flip[o[p]]]}[order_mode]
            for side in modes:
                call = v.get((j, "v0_vs_human", p, side))
                if not call:
                    continue
                for f in common.FIELDS:
                    if f in call and (p, f) in g:
                        xs.append(call[f]["verdict"])
                        ys.append(g[(p, f)])
        out[j] = (xs, ys)
    return out


def stage1_gate() -> dict:
    """Stage 2 starts only if, per judge, parse failures are at most 5% and the linear weighted kappa vs Gavin
    on the 28 valid papers (both orders) is at least 0.05. Between 0.05 and 0.15 is reported, not a stop."""
    v, g = verdicts(), gavin()
    calls = run.stage_calls("stage1")
    fails = Counter()
    if run.FAILURES.exists():
        with run.FAILURES.open() as handle:
            keys = set(calls)
            for r in csv.DictReader(handle):
                if (r["judge"], r["comparison"], r["pmcid"], r["order"]) in keys:
                    fails[r["judge"]] += 1
    out = {"kappa_linear_vs_gavin_both_orders_p28": {}, "kappa_linear_vs_gavin_both_orders_p30": {}, "n_pairs_p28": {},
           "parse_failures": {}, "parse_failure_rate": {}, "kappa_below_0.15": []}
    for suffix, excl in SETS:
        for j, (xs, ys) in judge_vs_gavin(v, g, "both", exclude=excl).items():
            out[f"kappa_linear_vs_gavin_both_orders_{suffix}"][j] = round(kappa(xs, ys, "linear"), 4)
            if suffix == "p28":
                out["n_pairs_p28"][j] = len(xs)
    for j in JUDGES:
        n = sum(1 for c in calls if c[0] == j)
        out["parse_failures"][j] = fails[j]
        out["parse_failure_rate"][j] = round(fails[j] / n, 4)
        if out["kappa_linear_vs_gavin_both_orders_p28"][j] < 0.15:
            out["kappa_below_0.15"].append(j)
    out["kappa_ok"] = all(k >= 0.05 for k in out["kappa_linear_vs_gavin_both_orders_p28"].values())
    out["parse_ok"] = all(r <= 0.05 for r in out["parse_failure_rate"].values())
    return out


def section_agreement(v: dict, g: dict) -> list[str]:
    md = ["## 1. Each judge against Gavin, prototype vs human", "",
          "Ordinal coding: Human better = 0 < Tie_Low = 1 < Tie_High = 2 < Copilot better = 3. Kappa weights: linear (quadratic in brackets). "
          "Both orders pools the two presentation orders; primary is the random order of each paper. "
          f"Gavin's ratings for {', '.join(MISJOINED)} were first made against human text that belongs to another paper; he "
          "re-rated both against their own Registry entries (rerate/evaluation_results_30_corrected.tsv), the same text the "
          "judges saw. Agreement with Gavin uses all 30 papers (_p30); _p28 leaves the two papers out as a sensitivity analysis.", ""]
    conf_rows = []
    for suffix, excl in SETS:
        excl = tuple(set(excl) | set(GAVIN_EXCLUDE))
        md += [f"### {suffix}", "", "| Judge | Orders | Pairs | Raw agreement | Weighted kappa linear (quadratic) | Unweighted kappa | Kappa win/tie/loss |",
               "|---|---|---|---|---|---|---|"]
        for mode in ("both", "primary", "other"):
            for j, (xs, ys) in judge_vs_gavin(v, g, mode, exclude=excl).items():
                if not xs:
                    continue
                raw = sum(a == b for a, b in zip(xs, ys)) / len(xs)
                kl, kq, ku = kappa(xs, ys, "linear"), kappa(xs, ys, "quadratic"), kappa(xs, ys)
                kw = kappa([WTL[a] for a in xs], [WTL[b] for b in ys], None, ["loss", "tie", "win"])
                md.append(f"| {LABEL[j]} | {mode} | {len(xs)} | {raw:.3f} | {kl:.3f} ({kq:.3f}) | {ku:.3f} | {kw:.3f} |")
                for key, val in (("raw_agreement", raw), ("kappa_linear", kl), ("kappa_quadratic", kq), ("kappa_unweighted", ku), ("kappa_wtl", kw)):
                    note(f"v0_vs_gavin.{j}.{mode}.{key}_{suffix}", round(val, 4),
                         f"{LABEL[j]} vs Gavin, prototype vs human, {mode} order(s), n={len(xs)} pairs", "agreement_vs_gavin.md")
                if mode == "both":
                    for gc in CLASSES:
                        row = {"set": suffix, "judge": j, "gavin": gc}
                        for jc in CLASSES:
                            row[jc] = sum(1 for a, b in zip(xs, ys) if a == jc and b == gc)
                        conf_rows.append(row)
        md.append("")
    write_tsv("confusion_vs_gavin.tsv", conf_rows)
    return md + ["Confusion matrices (rows Gavin, columns judge, both orders, per set) are in confusion_vs_gavin.tsv.", ""]


def primary_calls(v: dict, comparison: str, papers: list[str]) -> dict:
    """{judge: {pmcid: {field: verdict}}} in the primary order."""
    o = run.orders()
    out = {}
    for j in JUDGES:
        out[j] = {}
        for p in papers:
            call = v.get((j, comparison, p, o[p]))
            if call and len(call) == 21:
                out[j][p] = {f: call[f]["verdict"] for f in common.FIELDS}
    return out


def section_panel(v: dict, g: dict, papers30: list[str], suffix: str) -> tuple[list[str], list[dict]]:
    md = [f"## 2. The judges as a panel, prototype vs human, primary order ({suffix})", ""]
    pc = primary_calls(v, "v0_vs_human", papers30)
    papers = [p for p in papers30 if all(p in pc[j] for j in JUDGES)]
    if not papers:
        return md + ["No complete set of three judges yet.", ""], []
    items, units3, units4, maj, gav = [], [], [], [], []
    for p in papers:
        for f in common.FIELDS:
            vs = [pc[j][p][f] for j in JUDGES]
            items.append(vs)
            units3.append([ORD[x] for x in vs])
            m = majority(vs)
            if (p, f) in g and p not in GAVIN_EXCLUDE:
                units4.append([ORD[x] for x in vs] + [ORD[g[(p, f)]]])
                if m != "NO_MAJORITY":
                    maj.append(m)
                    gav.append(g[(p, f)])
    fk = fleiss(items)
    ka = kripp_ordinal(units4)
    ka3 = kripp_ordinal(units3)
    kmaj = kappa(maj, gav, "linear")
    nomaj = sum(1 for it in items if majority(it) == "NO_MAJORITY")
    md += [f"Papers with all three judges: {len(papers)}. Fleiss kappa among the 3 judges (4 classes): {fk:.3f}. "
           f"Krippendorff alpha, ordinal, 3 judges: {ka3:.3f}; with Gavin as a fourth rater: {ka:.3f}. "
           f"Judge majority vs Gavin, weighted kappa (linear): {kmaj:.3f} on {len(maj)} pairs with a majority; "
           f"{nomaj} of {len(items)} pairs had no majority.", ""]
    note(f"v0_panel.fleiss_kappa_3judges_{suffix}", round(fk, 4), "Fleiss kappa, 3 judges, prototype vs human, primary order", "agreement_vs_gavin.md")
    note(f"v0_panel.kripp_alpha_ordinal_3judges_{suffix}", round(ka3, 4), "Krippendorff alpha ordinal, 3 judges", "agreement_vs_gavin.md")
    note(f"v0_panel.kripp_alpha_ordinal_with_gavin_{suffix}", round(ka, 4), "Krippendorff alpha ordinal, 3 judges plus Gavin", "agreement_vs_gavin.md")
    note(f"v0_panel.majority_vs_gavin_kappa_linear_{suffix}", round(kmaj, 4), f"judge majority vs Gavin, n={len(maj)}", "agreement_vs_gavin.md")
    note(f"v0_panel.no_majority_pairs_{suffix}", nomaj, f"of {len(items)} pairs", "agreement_vs_gavin.md")
    # per rater rates with cluster bootstrap CIs
    md += [f"### Per rater, prototype vs human ({suffix}, primary order for judges)", "",
           "| Rater | Pairs | Copilot win rate | Human win rate | Mean preference | Sufficiency |", "|---|---|---|---|---|---|"]
    raters = {"gavin": {p: [g[(p, f)] for f in common.FIELDS if (p, f) in g] for p in papers if p not in GAVIN_EXCLUDE}}
    for j in JUDGES:
        raters[j] = {p: [pc[j][p][f] for f in common.FIELDS] for p in papers}
    raters["majority"] = {p: [m for m in (majority([pc[j][p][f] for j in JUDGES]) for f in common.FIELDS) if m != "NO_MAJORITY"] for p in papers}
    rows = []
    for r, data in raters.items():
        s = cluster_ci(data)
        rows.append({"comparison": f"v0_vs_human_{suffix}", "rater": r, **{k: s[k] for k in s}})
        md.append(f"| {LABEL[r]} | {s['n_pairs']} | " + " | ".join(f"{s[k][0]:.3f} ({s[k][1]:.3f} to {s[k][2]:.3f})" for k in
                  ("copilot_win_rate", "human_win_rate", "mean_preference", "sufficiency_rate")) + " |")
        for k in ("copilot_win_rate", "human_win_rate", "mean_preference", "sufficiency_rate"):
            note(f"v0_rates.{r}.{k}_{suffix}", s[k][0], f"95% cluster bootstrap CI {s[k][1]} to {s[k][2]}, n={s['n_pairs']} pairs, {s['n_papers']} papers", "rates.tsv")
    md.append("")
    return md, rows


def section_order(v: dict, papers30: list[str], suffix: str) -> list[str]:
    md = [f"## 3. Order-swap consistency and position bias ({suffix})", "",
          "| Judge | Comparison | Pairs in both orders | Same verdict after swap | Raw A_BETTER share | Raw B_BETTER share |", "|---|---|---|---|---|---|"]
    rows = []
    for j in JUDGES:
        for comp in ("v0_vs_human", "v2_vs_human"):
            same = n = 0
            raw = Counter()
            for p in papers30:
                a, b = v.get((j, comp, p, "HA")), v.get((j, comp, p, "HB"))
                for call in (a, b):
                    if call:
                        raw.update(r["verdict_raw"] for r in call.values())
                if a and b:
                    for f in common.FIELDS:
                        n += 1
                        same += a[f]["verdict"] == b[f]["verdict"]
            if n:
                tot = sum(raw.values())
                md.append(f"| {LABEL[j]} | {comp} | {n} | {same / n:.3f} | {raw['A_BETTER'] / tot:.3f} | {raw['B_BETTER'] / tot:.3f} |")
                rows.append({"set": suffix, "judge": j, "comparison": comp, "pairs": n, "consistency": round(same / n, 4),
                             "raw_a_better": round(raw["A_BETTER"] / tot, 4), "raw_b_better": round(raw["B_BETTER"] / tot, 4)})
                note(f"order_swap.{j}.{comp}.consistency_{suffix}", round(same / n, 4), f"same verdict in both orders, n={n}", "order_swap.tsv")
    ORDER_ROWS.extend(rows)
    return md + [""]


def section_unsupported(v: dict) -> list[str]:
    md = ["## 4. Unsupported-claim flags per field (primary order)", "",
          "Share of answers a judge flagged as containing a claim the paper does not support. Full table: unsupported.tsv.", "",
          "| Judge | Comparison | Papers | Copilot side | Human side |", "|---|---|---|---|---|"]
    o = run.orders()
    rows = []
    p28 = [p for p in run.thirty() if p not in MISJOINED]
    heldout = [p for p in run.papers222() if p not in set(run.thirty())]
    mean3 = defaultdict(list)
    for comp, papers, suffix in (("v0_vs_human", run.thirty(), "_p30"), ("v0_vs_human", p28, "_p28"),
                                 ("v2_vs_human", heldout, "_heldout"), ("v2_vs_human", run.papers222(), "")):
        for j in JUDGES:
            per_field = defaultdict(lambda: [0, 0, 0])
            for p in papers:
                call = v.get((j, comp, p, o[p]))
                if not call:
                    continue
                for f, r in call.items():
                    per_field[f][0] += 1
                    per_field[f][1] += r["unsupported_copilot"] == "True"
                    per_field[f][2] += r["unsupported_human"] == "True"
            if not per_field:
                continue
            n = sum(x[0] for x in per_field.values())
            uc = sum(x[1] for x in per_field.values()) / n
            uh = sum(x[2] for x in per_field.values()) / n
            md.append(f"| {LABEL[j]} | {comp}{suffix} | {n // 21} | {uc:.3f} | {uh:.3f} |")
            note(f"unsupported.{j}.{comp}.copilot{suffix}", round(uc, 4), f"share of Copilot answers flagged, n={n}", "unsupported.tsv")
            note(f"unsupported.{j}.{comp}.human{suffix}", round(uh, 4), f"share of human answers flagged, n={n}", "unsupported.tsv")
            mean3[(comp, suffix)].append((uc, uh))
            for f in common.FIELDS:
                if per_field[f][0]:
                    rows.append({"judge": j, "comparison": comp + suffix, "field": f, "n": per_field[f][0],
                                 "copilot_flagged": round(per_field[f][1] / per_field[f][0], 4),
                                 "human_flagged": round(per_field[f][2] / per_field[f][0], 4)})
    for (comp, suffix), vals in mean3.items():
        if len(vals) == len(JUDGES):
            mc, mh = float(np.mean([x[0] for x in vals])), float(np.mean([x[1] for x in vals]))
            md.append(f"| Mean of the three | {comp}{suffix} | | {mc:.3f} | {mh:.3f} |")
            note(f"unsupported.mean3.{comp}.copilot{suffix}", round(mc, 4), "mean over the three judges of the share of Copilot answers flagged", "unsupported.tsv")
            note(f"unsupported.mean3.{comp}.human{suffix}", round(mh, 4), "mean over the three judges of the share of human answers flagged", "unsupported.tsv")
    write_tsv("unsupported.tsv", rows)
    return md + [""]


def per_field(pc: dict, papers: list[str], label: str, key_prefix: str, filename: str) -> list[str]:
    """Per-field verdict counts per judge and for the majority, with exact sign tests (majority wins vs
    losses) adjusted by Benjamini-Hochberg over the 21 fields."""
    md = ["", f"### Per field, {label} (majority of the three judges)", "",
          "| Field | Copilot better | Tie high | Tie low | Human better | No majority | Sign test p (BH) |", "|---|---|---|---|---|---|---|"]
    field_rows, pvals = [], []
    for f in common.FIELDS:
        row = {"field": f}
        for j in JUDGES + ("majority",):
            vs = [pc[j][p][f] for p in papers] if j != "majority" else [majority([pc[x][p][f] for x in JUDGES]) for p in papers]
            c = Counter(vs)
            for cl in CLASSES + ["NO_MAJORITY"]:
                if j != "majority" and cl == "NO_MAJORITY":
                    continue
                row[f"{j}_{cl}"] = c.get(cl, 0)
            known = [PREF[x] for x in vs if x in PREF]
            row[f"{j}_mean_preference"] = round(float(np.mean(known)), 4) if known else ""
        wins, losses = row["majority_COPILOT_BETTER"], row["majority_HUMAN_BETTER"]
        row["sign_test_p"] = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
        pvals.append(row["sign_test_p"])
        field_rows.append(row)
    sig_c = sig_h = 0
    for row, adj in zip(field_rows, bh(pvals)):
        row["sign_test_p_bh"] = round(adj, 6)
        row["sign_test_p"] = round(row["sign_test_p"], 6)
        if adj < 0.05:
            if row["majority_COPILOT_BETTER"] > row["majority_HUMAN_BETTER"]:
                sig_c += 1
            elif row["majority_HUMAN_BETTER"] > row["majority_COPILOT_BETTER"]:
                sig_h += 1
        md.append(f"| {row['field']} | {row['majority_COPILOT_BETTER']} | {row['majority_TIE_HIGH']} | {row['majority_TIE_LOW']} | "
                  f"{row['majority_HUMAN_BETTER']} | {row['majority_NO_MAJORITY']} | {row['sign_test_p_bh']:.4g} |")
        note(f"{key_prefix}.{row['field']}.sign_test_p_bh", row["sign_test_p_bh"],
             f"majority wins {row['majority_COPILOT_BETTER']} vs losses {row['majority_HUMAN_BETTER']}, exact sign test, BH over 21 fields", filename)
    note(f"{key_prefix}.n_sig_copilot", sig_c, f"fields where the majority favours Copilot, BH below 0.05, {len(papers)} papers", filename)
    note(f"{key_prefix}.n_sig_human", sig_h, f"fields where the majority favours the human entry, BH below 0.05, {len(papers)} papers", filename)
    write_tsv(filename, field_rows)
    return md + ["", f"Fields with BH below 0.05: {sig_c} favour Copilot, {sig_h} favour the human entry. Per-judge counts: {filename}."]


def section_222(v: dict, rejected: set) -> tuple[list[str], list[dict]]:
    md = ["## 5. Final system vs human on the registry corpus (primary order)", ""]
    pc = primary_calls(v, "v2_vs_human", run.papers222())
    papers = [p for p in run.papers222() if all(p in pc[j] for j in JUDGES)]
    thirty_set = set(run.thirty())
    heldout = [p for p in papers if p not in thirty_set]
    md += [f"Papers with all three judges: {len(papers)} of 222. For the {len(rejected)} papers the relevance gate refused, the "
           "final-system draft was made with the same code and models and the gate switched off (results/gate_off/README.md). "
           f"Held out: {len(heldout)} papers outside Gavin's 30 development papers (primary set); "
           "judged: all of them, the 30 development papers included (sensitivity).", ""]
    note("judged.n_heldout", len(heldout), "held-out papers judged by all three judges, final system vs human", "per_field_heldout.tsv")
    note("judged.n_gate_off", len(rejected), "papers whose final-system draft was made with the relevance gate switched off", "results/gate_off/runs.csv")
    judged_any = set(heldout) | thirty_set
    cut = sum(1 for p in judged_any if common.paper_text(p, "registry")[1])
    note("judged.n_text_cut", cut, f"judged papers (Gavin's 30 and the held-out set, {len(judged_any)}) whose text was cut at 200,000 characters", "cost_estimate.md")
    if not papers:
        return md, []
    rate_rows = []
    md += ["| Rater | Set | Pairs | Copilot win rate | Human win rate | Mean preference | Sufficiency |", "|---|---|---|---|---|---|---|"]
    for subset, ps in (("heldout", heldout), ("judged", papers)):
        if not ps:
            continue
        raters = {j: {p: [pc[j][p][f] for f in common.FIELDS] for p in ps} for j in JUDGES}
        raters["majority"] = {p: [m for m in (majority([pc[j][p][f] for j in JUDGES]) for f in common.FIELDS) if m != "NO_MAJORITY"] for p in ps}
        for r, data in raters.items():
            s = cluster_ci(data)
            rate_rows.append({"comparison": f"v2_vs_human_{subset}", "rater": r, **s})
            md.append(f"| {LABEL[r]} | {subset} | {s['n_pairs']} | " + " | ".join(f"{s[k][0]:.3f} ({s[k][1]:.3f} to {s[k][2]:.3f})" for k in
                      ("copilot_win_rate", "human_win_rate", "mean_preference", "sufficiency_rate")) + " |")
            for k in ("copilot_win_rate", "human_win_rate", "mean_preference", "sufficiency_rate"):
                note(f"v2_rates.{subset}.{r}.{k}", s[k][0], f"95% cluster bootstrap CI {s[k][1]} to {s[k][2]}, n={s['n_pairs']} pairs, {s['n_papers']} papers", "rates.tsv")
        # sensitivity of the majority sufficiency to the fields with no majority, over all fields
        good = ("COPILOT_BETTER", "TIE_HIGH")
        all_fields = {p: ["TIE_HIGH" if majority([pc[j][p][f] for j in JUDGES]) in good else "TIE_LOW" for f in common.FIELDS] for p in ps}
        vote = {p: ["TIE_HIGH" if sum(pc[j][p][f] in good for j in JUDGES) >= 2 else "TIE_LOW" for f in common.FIELDS] for p in ps}
        for name, data, text in (("sufficiency_rate_all_fields", all_fields, "majority sufficiency over all fields, a field with no majority counted as not sufficient"),
                                 ("sufficiency_rate_vote", vote, "sufficient when at least two of the three judges rate the field sufficient, over all fields")):
            s = cluster_ci(data)["sufficiency_rate"]
            md.append(f"| Majority, sensitivity: {name} | {subset} | {len(ps) * len(common.FIELDS)} | | | | {s[0]:.3f} ({s[1]:.3f} to {s[2]:.3f}) |")
            note(f"v2_rates.{subset}.majority.{name}", s[0], f"{text}; 95% cluster bootstrap CI {s[1]} to {s[2]}, n={len(ps) * len(common.FIELDS)} pairs, {len(ps)} papers", "rates.tsv")
    # agreement among the three judges, one order per paper
    md += ["", "### Agreement among the three judges, final system vs human (one order per paper)", "",
           "| Set | Pairs | Fleiss kappa | Krippendorff alpha (ordinal) | Pairs with no majority |", "|---|---|---|---|---|"]
    for subset, ps in (("heldout", heldout), ("judged", papers)):
        if not ps:
            continue
        items = [[pc[j][p][f] for j in JUDGES] for p in ps for f in common.FIELDS]
        fk = fleiss(items)
        ka = kripp_ordinal([[ORD[x] for x in it] for it in items])
        nomaj = sum(1 for it in items if majority(it) == "NO_MAJORITY")
        md.append(f"| {subset} | {len(items)} | {fk:.3f} | {ka:.3f} | {nomaj} |")
        note(f"v2_panel.fleiss_kappa_3judges_{subset}", round(fk, 4), f"Fleiss kappa, 3 judges, final system vs human, n={len(items)} pairs", "agreement_vs_gavin.md")
        note(f"v2_panel.kripp_alpha_ordinal_3judges_{subset}", round(ka, 4), f"Krippendorff alpha ordinal, 3 judges, n={len(items)} pairs", "agreement_vs_gavin.md")
        note(f"v2_panel.no_majority_{subset}", nomaj, f"field verdicts with no majority, of {len(items)}", "agreement_vs_gavin.md")
    if heldout:
        md += per_field(pc, heldout, f"held-out papers ({len(heldout)})", "v2_field_heldout", "per_field_heldout.tsv")
    md += per_field(pc, papers, f"all judged papers ({len(papers)})", "v2_field", "per_field_222.tsv")
    return md, rate_rows


def section_proto_vs_final(v: dict, papers30: list[str], suffix: str) -> list[str]:
    md = [f"## 6. First development prototype vs final system on the same papers ({suffix}, judges, both orders pooled, gate refusals left out)", "",
          "| Judge | Copilot win rate, prototype | Copilot win rate, final | Mean preference, prototype | Mean preference, final | Difference in mean preference (95% CI) |",
          "|---|---|---|---|---|---|"]
    rows = []
    for j in JUDGES:
        per = {}
        for comp in ("v0_vs_human", "v2_vs_human"):
            per[comp] = {}
            for p in papers30:
                vs = []
                for side in ("HA", "HB"):
                    call = v.get((j, comp, p, side))
                    if call:
                        vs += [call[f]["verdict"] for f in common.FIELDS]
                if vs:
                    per[comp][p] = vs
        ps = sorted(set(per["v0_vs_human"]) & set(per["v2_vs_human"]))
        if not ps:
            continue
        a, b = cluster_ci({p: per["v0_vs_human"][p] for p in ps}), cluster_ci({p: per["v2_vs_human"][p] for p in ps})
        pref0 = np.array([sum(PREF[x] for x in per["v0_vs_human"][p]) for p in ps], float)
        pref2 = np.array([sum(PREF[x] for x in per["v2_vs_human"][p]) for p in ps], float)
        n0 = np.array([len(per["v0_vs_human"][p]) for p in ps], float)
        n2 = np.array([len(per["v2_vs_human"][p]) for p in ps], float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(ps), size=(B, len(ps)))
        diff = pref2[idx].sum(1) / n2[idx].sum(1) - pref0[idx].sum(1) / n0[idx].sum(1)
        d = pref2.sum() / n2.sum() - pref0.sum() / n0.sum()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        md.append(f"| {LABEL[j]} | {a['copilot_win_rate'][0]:.3f} | {b['copilot_win_rate'][0]:.3f} | {a['mean_preference'][0]:.3f} | "
                  f"{b['mean_preference'][0]:.3f} | {d:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
        rows.append({"set": suffix, "judge": j, "papers": len(ps), "win_v0": a["copilot_win_rate"][0], "win_v2": b["copilot_win_rate"][0],
                     "pref_v0": a["mean_preference"][0], "pref_v2": b["mean_preference"][0], "pref_diff": round(d, 4),
                     "pref_diff_lo": round(lo, 4), "pref_diff_hi": round(hi, 4),
                     "suff_v0": a["sufficiency_rate"][0], "suff_v2": b["sufficiency_rate"][0]})
        note(f"proto_vs_final.{j}.pref_diff_{suffix}", round(d, 4), f"final minus prototype mean preference, 95% CI {lo:.4f} to {hi:.4f}, {len(ps)} papers", "proto_vs_final.tsv")
    PVF_ROWS.extend(rows)
    return md + [""]


def section_spend() -> list[str]:
    # The tracked ledger holds the flash-tier stages that made these results; the stopped earlier run is archived.
    # Not in the paper: the superseded DeepSeek V4 Flash judge (dsflash) and the cut test on the 52 cut papers.
    led = [r for r in spend.ledger(tracked_only=True) if r["stage"].startswith("flash_")
           and r["judge"] != "dsflash" and r["stage"] not in ("flash_uncut_full", "flash_uncut_ctrl")]
    t = spend.totals(led)
    md = ["## Spend", "", "| Stage | Judge | Calls (attempts) | Route(s) | Provider(s) | USD |", "|---|---|---|---|---|---|"]
    for stage in sorted({r["stage"] for r in led}):
        for j in sorted({r["judge"] for r in led}):
            rs = [r for r in led if r["stage"] == stage and r["judge"] == j]
            if rs:
                usd = sum(float(r["cost_usd"] or 0) for r in rs)
                md.append(f"| {stage} | {LABEL.get(j, j)} | {len(rs)} | {', '.join(sorted({r['route'] for r in rs}))} | "
                          f"{', '.join(sorted({r['provider'] for r in rs if r['provider']}))} | {usd:.4f} |")
                note(f"spend.{stage}.{j}", round(usd, 4), f"{len(rs)} attempts", "ledger.csv")
    flash = t["all"]
    md += ["", f"Total {t['all']:.4f} USD: OpenRouter {t['openrouter']:.4f}, DeepSeek direct {t['deepseek_direct']:.4f}.", ""]
    note("spend.total", round(t["all"], 4), "all stages in the ledger", "ledger.csv")
    note("spend.flash_total", round(flash, 4), "flash-tier stages of this study", "ledger.csv")
    statuses = Counter(r["status"] for r in led)
    md.append(f"Attempt statuses: {dict(statuses)}.")
    if run.FAILURES.exists():
        with run.FAILURES.open() as handle:
            fails = list(csv.DictReader(handle))
        md.append(f"Calls that failed for good: {len(fails)} ({dict(Counter(r['status'] for r in fails))}).")
        note("parse.failed_calls", len(fails), "calls without a valid reply after the retries", "failures.csv")
    return md + [""]



def section_gate_off_sensitivity(v: dict, rejected: set) -> list[str]:
    """Held-out verdict shares per judge with and without the papers whose draft was made with the gate off."""
    pc = primary_calls(v, "v2_vs_human", run.papers222())
    thirty_set = set(run.thirty())
    md = ["## 5b. Held-out set with and without the gate-off papers", "",
          "| Judge | Set | Papers | Copilot better | Tie high | Human better | Tie low |", "|---|---|---|---|---|---|---|"]
    for j in JUDGES:
        for name, keep in (("all", lambda p: True), ("without gate-off", lambda p: p not in rejected)):
            ps = [p for p in pc[j] if p not in thirty_set and keep(p)]
            vs = [pc[j][p][f] for p in ps for f in common.FIELDS]
            n = len(vs) or 1
            share = {k: sum(1 for x in vs if x == k) / n for k in ("COPILOT_BETTER", "TIE_HIGH", "HUMAN_BETTER", "TIE_LOW")}
            md.append(f"| {LABEL[j]} | {name} | {len(ps)} | {share['COPILOT_BETTER']:.3f} | {share['TIE_HIGH']:.3f} | "
                      f"{share['HUMAN_BETTER']:.3f} | {share['TIE_LOW']:.3f} |")
            tag = "all" if name == "all" else "nogateoff"
            note(f"gateoff_sens.{j}.{tag}.copilot_better", round(share["COPILOT_BETTER"], 3),
                 f"{LABEL[j]}: share of held-out field verdicts Copilot better ({name})", "analysis.md")
    return md + [""]

def main() -> None:
    v, g = verdicts(), gavin()
    rejected = set(run.gate_rejected())
    md = ["# Three LLM judges: agreement with Gavin and preference results", "",
          "Generated by Revision_2026/judges/analyse.py from verdicts.csv. " + __doc__.split("\n\n", 2)[2].strip().replace("\n", " "), "",
          "Judges: " + ", ".join(LABEL[j] for j in JUDGES) + ".", ""]
    md += section_agreement(v, g)
    rate_rows = []
    sets = [(suffix, [p for p in run.thirty() if p not in excl]) for suffix, excl in SETS]
    for suffix, papers30 in sets:
        panel, rows = section_panel(v, g, papers30, suffix)
        md += panel
        rate_rows += rows
    for suffix, papers30 in sets:
        md += section_order(v, papers30, suffix)
    write_tsv("order_swap.tsv", ORDER_ROWS)
    md += section_unsupported(v)
    s222, rows222 = section_222(v, rejected)
    md += s222 + [""]
    md += section_gate_off_sensitivity(v, rejected)
    for suffix, papers30 in sets:
        md += section_proto_vs_final(v, papers30, suffix)
    write_tsv("proto_vs_final.tsv", PVF_ROWS)
    spend_md = section_spend()
    md += spend_md
    write_tsv("rates.tsv", [{k: (json.dumps(x) if isinstance(x, tuple) else x) for k, x in r.items()} for r in rate_rows + rows222])
    (RES / "agreement_vs_gavin.md").write_text("\n".join(md) + "\n")
    write_tsv("numbers_judges.tsv", NUMBERS)
    write_readme(spend_md)
    print("\n".join(md))


def write_readme(spend_md: list[str]) -> None:
    base = json.loads(spend.BASELINE.read_text()) if spend.BASELINE.exists() else {}
    judges = []
    for key in JUDGES:
        j = spend.JUDGES[key]
        p = j["price"]
        settings = ", ".join(f"{k} {v}" for k, v in j["extra"].items())
        judges.append(f"- {LABEL[key]} (`{key}`): OpenRouter model `{j['model']}`, pinned to the endpoint {j['endpoint']} "
                      f"({j['quant']}) with allow_fallbacks false and require_parameters true; {settings}; JSON output; "
                      f"max_tokens {j['max_tokens']}. List price per million tokens: {p['in'] * 1e6:g} input, "
                      f"{p['hit'] * 1e6:g} cached input, {p['out'] * 1e6:g} output.")
    pilot_path = RES / "flash_pilot_gate.json"
    pilot = []
    if pilot_path.exists():
        g = json.loads(pilot_path.read_text())
        pilot = ["Pilot (3 papers, prototype vs human, one order): " + "; ".join(
            f"{LABEL[k]} {x['measured_usd']} USD, {x['mean_prompt_tokens']} prompt and {x['mean_completion_tokens']} completion "
            f"tokens per call, provider {', '.join(x['providers'])}" for k, x in g["judges"].items())
            + f". All replies parsed: {g['all_parsed']}. Gate passed: {g['passed']}.", ""]
    lines = ["# Three LLM judges", "",
             "Three judges from three model families, none from Mistral (the system under test runs on Mistral), rate the "
             "same human vs Copilot pairs that Gavin rated, blind, then the final system against the human entries of the "
             "registry corpus. All three are small and fast model tiers. Code: Revision_2026/judges (run.py, spend.py, "
             "prompts.py, analyse.py).", "",
             "## Judges and settings", ""] + judges + [""] + pilot + [
             f"Gate refusals: the relevance gate refused {len(run.gate_rejected())} of the 222 registry papers in March 2026. A refusal "
             "is not a draft, so these papers were judged on drafts made with the same code and models and the gate switched off "
             "(results/gate_off/README.md, stage flash_gateoff). The gate itself is evaluated separately. Section 5b repeats the "
             "held-out result without these papers.", "",
             "Gates: pilot (every reply parses, cost per call within 1.3 times the estimate in cost_estimate_flash.md); stage 2 only "
             "if, per judge, parse failures are at most 5%, the linear weighted kappa vs Gavin on the 28 valid papers is at least 0.05, "
             "and stage 1 cost is at most 1.3 times its projection.", "",
             "Prompt: paper text first (pdftotext of main paper and supplements, cut at 200,000 characters), then the rules, then the "
             "21 fields with their DOME questions and answers A and B stripped of Markdown. Sides are random per paper (seed 20261221); "
             "the source of each answer is never named and Gavin's comments are never shown. Four verdicts as in Table 2 "
             "(A_BETTER, B_BETTER, TIE_HIGH, TIE_LOW) plus unsupported_A and unsupported_B per field. Up to four attempts on a "
             "reply that fails validation or on an HTTP 429 rate limit.", "",
             "Human side: for the prototype comparison, the exact values in Gavin's rating TSV for the 28 valid papers. For "
             "PMC2752621 and PMC3967921 the TSV human side is another paper's text, so their prototype comparison uses their own "
             "registry entry (the same source as the final-system comparison). For the final system, the published registry entry "
             "(DOME_Registry_Human_Reviews_258_20260205.json, matched by PMCID). Judge-based prototype results therefore cover all "
             "30 papers (_p30). Gavin's ratings for those two papers were first made against the old human text; he re-rated both "
             "against their own registry entries on 22 Dec 2026 (Revision_2026/rerate), so agreement with Gavin also covers all 30 "
             "papers (_p30), and _p28 leaves the two papers out as a sensitivity analysis.", "",
             f"Baseline before the first call of the study ({base.get('time', '')}): OpenRouter key usage {base.get('openrouter_usage', '')} USD, "
             f"DeepSeek balance {base.get('deepseek_balance', '')} USD.", "",
             f"Money checks (spend.py, before every call): STOP file, hard stop {spend.GLOBAL_CAP:.2f} USD on the ledger total, stage caps "
             f"{', '.join(f'{k} {v:.2f}' for k, v in spend.STAGE_CAP.items())} USD, judge caps "
              f"{', '.join(f'{k} {v:.2f}' for k, v in spend.JUDGE_CAP.items())} USD, call cap per stage (expected plus failed attempts already spent, plus 5%), and a check of "
             "the true OpenRouter key usage against the ledger every 25 calls (abort above 15%).", "",
             "## Keys", "",
             "spend.py reads the OpenRouter key from the file named by OPENROUTER_API_KEY_FILE (default ~/.config/dome/openrouter-bench.key) "
             "and the DeepSeek key, used only to report the account balance, from the file named by DEEPSEEK_API_KEY_FILE "
             "(default ~/.config/dome/deepseek.key). Keys are never printed or written to any output.", "",
             "  OPENROUTER_API_KEY_FILE=/path/to/openrouter.key DEEPSEEK_API_KEY_FILE=/path/to/deepseek.key python3 run.py pilot", ""]
    lines += spend_md
    lines += ["## Files", "", "- ledger.csv: one row per attempt, with tokens, cost and its source.",
              "- verdicts.csv: one row per field per finished call, verdicts mapped to the human and Copilot sides.",
              "- failures.csv: calls without a valid reply.",
              "- cost_estimate_flash.md: the estimate. flash_pilot_gate.json, flash_stage1_gate.json: gates.",
              "- agreement_vs_gavin.md and the .tsv tables: analysis. numbers_judges.tsv: every quotable number.",
              "- raw_replies/: raw model replies (not committed)."]
    (RES / "README.md").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
