"""Change in answer style from the first development prototype (v0) to the final system (v2).

Input
    Processed JSON of the 222 registry papers and the 1,012 positives in both versions
    (Copilot_Processed_Datasets_JSON/*_v0_* and *_v2_*), the same papers in both versions, 21 DOME fields (publication/*
    excluded). All 222 registry papers are used: for the 24 that the v2 relevance gate refused, the v2 draft is the one
    made with the gate off (results/gate_off/<PMCID>.json). Of the 1,012 positives, only papers that pass the gate.
Output
    results/v0v2.md and results/v0v2.json
Measures per answer
    Length in characters; the words "not applicable"; the standard sentence "Not enough information is available"
    (anywhere in the answer, and as the whole answer); URLs; a URL on its own line; labelled sub-answers ("- Label: ...").
    Paired Wilcoxon signed-rank tests on per-paper mean length (overall) and on length per field.
Backs in the paper
    The objective prototype-to-final changes: median answer 1,504 to 277 characters (222), "Not applicable" 3.1% to 0.0%,
    labelled sub-answers 0.8% to 91.6%, standard missing-information text 9.9% to 53.9%, and the table by field
    (Supplementary Section E.3 and Supplementary Table 17).
Run
    python stats/v0v2.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, dome_fields, is_rejected, load_set, md_table, save

URL = re.compile(r"(?:https?://|www\.)[^\s<>\)\]]+", re.I)
NEI = re.compile(r"not enough information is available", re.I)
NA = re.compile(r"not applicable", re.I)
BULLET = re.compile(r"^\s*(?:[*\-\u2022]|\d+[.)])\s+")
LABEL = re.compile(r"^\s*(?:[*\-\u2022]|\d+[.)])\s+\**[A-Za-z][^:\n]{0,80}:\**")

def own_line_url(text):
    """True if some line is a bare URL or 'Label: URL' with the URL ending the line (after bullet and bold marks)."""
    for line in text.split("\n"):
        s = BULLET.sub("", line).replace("**", "").strip()
        m = URL.search(s)
        if not m: continue
        before = s[:m.start()].strip()
        after = s[m.end():].strip(" .,;)")
        if after == "" and (before == "" or (before.endswith(":") and len(before) <= 40)): return True
    return False

def feats(t):
    return {"len": len(t), "na": bool(NA.search(t)), "nei": bool(NEI.search(t)),
            "nei_only": bool(re.fullmatch(r"\W*not enough information is available\W*", t, re.I)),
            "urls": len(URL.findall(t)), "url_own_line": own_line_url(t),
            "labelled": any(LABEL.match(l) for l in t.split("\n")),
            "labelled2": sum(bool(LABEL.match(l)) for l in t.split("\n")) >= 2}

def summarise(rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    L = a("len"); u = a("urls"); has = u > 0
    return {"n_answers": len(rows), "len_median": float(np.median(L)), "len_q1": float(np.percentile(L, 25)), "len_q3": float(np.percentile(L, 75)),
            "pct_not_applicable": 100 * a("na").mean(), "pct_nei_text": 100 * a("nei").mean(), "pct_nei_only": 100 * a("nei_only").mean(),
            "urls_per_answer": float(u.mean()), "pct_with_url": 100 * has.mean(),
            "pct_url_own_line_of_all": 100 * a("url_own_line").mean(),
            "pct_url_own_line_of_with_url": float(100 * a("url_own_line")[has].mean()) if has.any() else None,
            "pct_labelled": 100 * a("labelled").mean(), "pct_labelled_2plus": 100 * a("labelled2").mean()}

FIELD_COLUMNS = (("pct_not_applicable", "{:.1f}"), ("pct_nei_text", "{:.1f}"), ("urls_per_answer", "{:.2f}"), ("pct_with_url", "{:.1f}"),
                 ("pct_url_own_line_of_all", "{:.1f}"), ("pct_labelled", "{:.1f}"))

def field_row(name, by_version, p):
    """One row of the per-field table: length, then each measure for v0 and v2, then the Wilcoxon p on length."""
    iqr = lambda s: f"{s['len_median']:.0f} [{s['len_q1']:.0f}, {s['len_q3']:.0f}]"
    row = [name, iqr(by_version["v0"]), iqr(by_version["v2"])]
    for key, fmt in FIELD_COLUMNS:
        row += [fmt.format(by_version["v0"][key]), fmt.format(by_version["v2"][key])]
    return row + [f"{p:.2e}"]

results, md = {}, ["# Prompt v0 vs v2 answer style", "",
    "Papers: all 222 registry papers, with the gate-off v2 drafts (results/gate_off) for the 24 that the v2 relevance gate refused; "
    "of the 1,012 positives, those that pass the gate. The same papers in v0 and v2; publication/* excluded. "
    "Length is characters. 'Not applicable' and the standard text 'Not enough information is available' are matched case-insensitively "
    "anywhere in an answer ('NEI only' = the answer is just that sentence). URL on own line = a line holding only a URL, or a short 'Label: URL' ending the line. "
    "Labelled = a bulleted line starting 'Label:' ; 2+ = at least two such lines.", ""]
for name, (s0, s2) in {"222": ("222_v0", "222_v2"), "1012_positive": ("pos_v0", "pos_v2")}.items():
    d0, d2 = load_set(s0), load_set(s2)
    n_gate_off = 0
    if name == "222":
        for p in [p for p in d2 if is_rejected(d2[p])]:
            d2[p] = json.loads((RESULTS / "gate_off" / f"{p}.json").read_text()); n_gate_off += 1
        assert n_gate_off == 24 and len(d2) == 222, (n_gate_off, len(d2))
    keep = [p for p in d2 if not is_rejected(d2[p]) and p in d0]
    fields = dome_fields(d2[keep[0]])
    F = {v: {f: [feats(str(d[p][f])) for p in keep] for f in fields} for v, d in (("v0", d0), ("v2", d2))}
    overall = {v: summarise([r for f in fields for r in F[v][f]]) for v in F}
    per_field = {f: {v: summarise(F[v][f]) for v in F} for f in fields}
    # paired Wilcoxon on per-paper mean length (all fields) and per-field
    pm = {v: np.array([np.mean([F[v][f][i]["len"] for f in fields]) for i in range(len(keep))]) for v in F}
    w = stats.wilcoxon(pm["v0"], pm["v2"])
    pf = {}
    for f in fields:
        x0 = [r["len"] for r in F["v0"][f]]; x2 = [r["len"] for r in F["v2"][f]]
        pf[f] = float(stats.wilcoxon(x0, x2).pvalue)
    results[name] = {"n_papers": len(keep), "n_rejected_v2_excluded": len(d2) - len(keep), "n_gate_off_drafts": n_gate_off, "overall": overall, "per_field": per_field,
                     "wilcoxon_paper_mean_length": {"W": float(w.statistic), "p": float(w.pvalue),
                         "median_paper_mean_v0": float(np.median(pm["v0"])), "median_paper_mean_v2": float(np.median(pm["v2"]))},
                     "wilcoxon_per_field_p": pf}
    md += [f"## {name} ({len(keep)} papers, {len(d2)-len(keep)} gate-rejected excluded, {n_gate_off} gate-off drafts used)", "",
           md_table(["Measure", "v0", "v2"], [
               ["Answers", overall["v0"]["n_answers"], overall["v2"]["n_answers"]],
               ["Length, median [IQR]"] + [f"{overall[v]['len_median']:.0f} [{overall[v]['len_q1']:.0f}, {overall[v]['len_q3']:.0f}]" for v in ("v0", "v2")],
               ["Contains 'not applicable' (%)"] + [f"{overall[v]['pct_not_applicable']:.1f}" for v in ("v0", "v2")],
               ["Contains standard 'Not enough information' (%)"] + [f"{overall[v]['pct_nei_text']:.1f}" for v in ("v0", "v2")],
               ["Is only the 'Not enough information' sentence (%)"] + [f"{overall[v]['pct_nei_only']:.1f}" for v in ("v0", "v2")],
               ["URLs per answer (mean)"] + [f"{overall[v]['urls_per_answer']:.2f}" for v in ("v0", "v2")],
               ["Answers with at least one URL (%)"] + [f"{overall[v]['pct_with_url']:.1f}" for v in ("v0", "v2")],
               ["URL on own line or bullet, of all answers (%)"] + [f"{overall[v]['pct_url_own_line_of_all']:.1f}" for v in ("v0", "v2")],
               ["URL on own line or bullet, of answers with a URL (%)"] + [f"{overall[v]['pct_url_own_line_of_with_url'] or 0:.1f}" for v in ("v0", "v2")],
               ["Labelled sub-answers, 1+ (%)"] + [f"{overall[v]['pct_labelled']:.1f}" for v in ("v0", "v2")],
               ["Labelled sub-answers, 2+ (%)"] + [f"{overall[v]['pct_labelled_2plus']:.1f}" for v in ("v0", "v2")]]), "",
           f"Paired Wilcoxon signed-rank on per-paper mean answer length (n = {len(keep)}): W = {w.statistic:.1f}, p = {w.pvalue:.3g}; "
           f"median of per-paper means v0 {np.median(pm['v0']):.0f}, v2 {np.median(pm['v2']):.0f}.", "",
           "Per field (v0 / v2):", "",
           md_table(["Field", "Length median [IQR] v0", "v2", "N/A % v0", "v2", "NEI % v0", "v2", "URLs/ans v0", "v2", "With URL % v0", "v2", "URL own line % v0", "v2", "Labelled % v0", "v2", "Wilcoxon p (length)"],
                    [field_row(f, per_field[f], pf[f]) for f in fields]), ""]
save("v0v2", results, "\n".join(md))
for k, v in results.items(): print(k, v["overall"]["v0"]["len_median"], v["overall"]["v2"]["len_median"], v["wilcoxon_paper_mean_length"])
