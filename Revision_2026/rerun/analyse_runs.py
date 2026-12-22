#!/usr/bin/env python3
"""Run-to-run reproducibility of the official Registry Copilot on one paper (AlphaFold 2, PMC8371605).

Input   Revision_2026/results/rerun/run_XX.json   flat keys "section/field" (one file per successful run)
        Revision_2026/results/rerun/run_log.json  times, attempts and outcome of every run
        the final-system output already on disk for the same paper (used for the comparison with run 1)
Output  Revision_2026/results/rerun/per_field.csv        one row per DOME field (21 rows)
        Revision_2026/results/rerun/pairwise.csv         every pair of runs for every field
        Revision_2026/results/rerun/run1_vs_existing.csv run 1 against the final-system output on disk
        Revision_2026/results/rerun/numbers_rerun.tsv    every number a paper might quote
        Revision_2026/results/rerun/summary.md           plain prose and tables

Measures (all over the 21 DOME fields, never the 8 publication fields)
  edit distance   Levenshtein distance between two answer texts divided by the length of the longer
                  text (rapidfuzz, characters). 0 means identical, 1 means nothing in common.
  ROUGE-L F1      F1 of the longest common subsequence of word tokens, tokens as produced by the
                  rouge_score package (lower case, letters and digits only, no stemming). The script
                  computes the subsequence length with rapidfuzz and checks the result against
                  rouge_score on a sample of pairs.
  abstention      the text contains the standard phrase "not enough information".
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Indel, Levenshtein
from rouge_score import rouge_scorer, tokenizers

HERE = Path(__file__).resolve().parent
REV = HERE.parent
REPO = REV.parent
RES_DIR = REV / "results" / "rerun"
EXISTING = (REPO / "Copilot_Processed_Datasets_JSON" / "Copilot_222_v2_Processed_2026-03-02" / "PMC8371605.json")
EXISTING_ALT = (REPO / "AlphaFold2_Copilot_v2_vs_Human_Evaluation"
                / "30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs" / "PMC8371605" / "PMC8371605_copilot.json")
SCRIPT = "Revision_2026/rerun/analyse_runs.py"
OUT_REL = "Revision_2026/results/rerun"
SECTIONS = ["dataset", "optimization", "model", "evaluation"]

ABSTAIN = re.compile(r"not enough information", re.I)
BULLET = re.compile(r"^\s*(?:[*\-\u2022]\s+|\d+[.)]\s+)")
LABEL = re.compile(r"^([^:]{1,70}?)\s*:\s*(.*)$")
URL_RE = re.compile(r"https?://[^\s<>\"'`\]\)]+", re.I)
NUM_RE = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(?!\w|\.\d)")
UNIT_WORDS = (
    "GB|MB|KB|TB|GiB|MiB|kDa|Da|min|mins|minute|minutes|h|hr|hrs|hour|hours|s|sec|secs|second|seconds|ms|"
    "day|days|week|weeks|month|months|year|years|Å|nm|mm|cm|"
    "residues|residue|aa|amino acids|GPUs|GPU|TPUs|TPU|TPUv3|cores|core|epochs|epoch|steps|step|samples|sample|"
    "sequences|sequence|structures|structure|proteins|protein|chains|chain|domains|domain|parameters|layers|blocks|"
    "heads|features|MSAs|MSA|targets|target|iterations|cycles|recycles|bits"
)
NUM_UNIT_RE = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(?!\.\d)\s?(%|(?:" + UNIT_WORDS + r")(?!\w))")
UNIT_CANON = {
    "mins": "min", "minute": "min", "minutes": "min", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "sec": "s", "secs": "s", "second": "s", "seconds": "s", "day": "d", "days": "d", "week": "wk", "weeks": "wk",
    "month": "mo", "months": "mo", "year": "y", "years": "y", "residue": "residues", "gpu": "gpus", "tpu": "tpus",
    "core": "cores", "epoch": "epochs", "step": "steps", "sample": "samples", "sequence": "sequences",
    "structure": "structures", "protein": "proteins", "chain": "chains", "domain": "domains", "target": "targets",
    "msa": "msas",
}

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def norm_text(text: str) -> str:
    """Text without markdown marks and layout, for the check 'identical apart from format'."""
    t = text.replace("**", "")
    t = re.sub(r"^\s*(?:[*\-\u2022]\s+|\d+[.)]\s+)", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip().lower()


def has_abstain(text: str) -> bool:
    return bool(ABSTAIN.search(text))


def abstain_whole(text: str) -> bool:
    """Every content line carries the standard phrase (lines that only name a heading are ignored)."""
    lines = [BULLET.sub("", ln, count=1).replace("**", "").strip() for ln in text.splitlines() if ln.strip()]
    content = [ln for ln in lines if ln and not ln.endswith(":")]
    return bool(content) and all(ABSTAIN.search(ln) for ln in content)


def parse_units(text: str) -> dict[str, str]:
    """Labelled sub-answers. A label is a short phrase before a colon, with or without bold marks.
    The key is the path of labels (nested bullets give a longer path); the value is the answer text."""
    units: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    last = None
    for raw in text.splitlines():
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        clean = BULLET.sub("", raw, count=1).replace("**", "").strip()
        if not clean:
            continue
        m = LABEL.match(clean)
        is_label = False
        if m:
            label, rest = m.group(1).strip(), m.group(2).strip()
            if len(label.split()) <= 9 and not rest.startswith("//") and not re.search(r"https?$", label, re.I):
                is_label = True
        if is_label:
            key_label = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
            while stack and stack[-1][0] >= indent:
                stack.pop()
            path = " > ".join([s[1] for s in stack] + [key_label])
            base, n = path, 1
            while path in units:
                n += 1
                path = f"{base} #{n}"
            units[path] = rest
            stack.append((indent, key_label))
            last = path
        else:
            if last is None:
                last = "_lead"
                units.setdefault(last, "")
            units[last] = (units[last] + " " + clean).strip()
    return {k: v for k, v in units.items() if v.strip()}


def urls_of(text: str) -> set[str]:
    out = set()
    for u in URL_RE.findall(text):
        u = u.rstrip(".,;:)]}*>")
        u = u.rstrip("/")
        if u:
            out.add(u)
    return out


def numbers_of(text: str) -> dict[str, set[str]]:
    """Numbers outside URLs: all numeric tokens, integers, decimals and numbers with a unit."""
    body = URL_RE.sub(" ", text)
    toks = [m.group(1).replace(",", "") for m in NUM_RE.finditer(body)]
    units = set()
    for m in NUM_UNIT_RE.finditer(body):
        unit = m.group(2)
        unit = UNIT_CANON.get(unit.lower(), unit if unit == "%" else unit.lower())
        units.add(f"{m.group(1).replace(',', '')} {unit}")
    return {
        "numbers": set(toks),
        "integers": {t for t in toks if "." not in t},
        "decimals": {t for t in toks if "." in t},
        "numbers_with_units": units,
    }


def structure(text: str) -> dict:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {
        "chars": len(text),
        "words": len(text.split()),
        "lines": len(lines),
        "starts_with_bullet": bool(BULLET.match(text)),
        "has_bullets": any(BULLET.match(ln) for ln in lines),
        "has_bold": "**" in text,
        "bold_labels": len(re.findall(r"\*\*[^*\n]+\*\*\s*:", text)),
        "labelled_sub_answers": len(parse_units(text)),
        "abstain_phrases": len(ABSTAIN.findall(text)),
        "abstain_any": has_abstain(text),
        "urls": len(urls_of(text)),
        "nested_bullets": any(re.match(r"^\s{2,}[*\-]", ln) for ln in lines),
    }


# ---------------------------------------------------------------------------
# Similarity measures
# ---------------------------------------------------------------------------

_tok = tokenizers.DefaultTokenizer(use_stemmer=False)
_tok_cache: dict[str, list[str]] = {}


def tokens(text: str) -> list[str]:
    if text not in _tok_cache:
        _tok_cache[text] = _tok.tokenize(text)
    return _tok_cache[text]


def lev(a: str, b: str) -> float:
    """Normalised Levenshtein distance, characters."""
    if not a and not b:
        return 0.0
    return Levenshtein.normalized_distance(a, b)


def rouge_l_f1(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return Indel.normalized_similarity(ta, tb)  # 2 * LCS / (len a + len b), the F1 of ROUGE-L


def rouge_1_f1(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    return 2 * overlap / (len(ta) + len(tb))


def rouge_check(pairs: list[tuple[str, str]], n: int = 25) -> float:
    """Largest absolute difference between the fast ROUGE-L F1 and the rouge_score package on sample pairs."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rnd = random.Random(1)
    sample = rnd.sample(pairs, min(n, len(pairs)))
    worst = 0.0
    for a, b in sample:
        ref = scorer.score(a, b)["rougeL"].fmeasure if tokens(a) and tokens(b) else (1.0 if not tokens(a) and not tokens(b) else 0.0)
        worst = max(worst, abs(ref - rouge_l_f1(a, b)))
    return worst


def fleiss_kappa(abstain_counts: list[int], n: int) -> float:
    """Fleiss kappa for a two-category rating (abstains or answers) by n runs on each item."""
    if not abstain_counts or n < 2:
        return float("nan")
    p_i = [(k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1)) for k in abstain_counts]
    p_bar = sum(p_i) / len(p_i)
    p1 = sum(abstain_counts) / (len(abstain_counts) * n)
    p_e = p1 ** 2 + (1 - p1) ** 2
    if p_e == 1:
        return float("nan")
    return (p_bar - p_e) / (1 - p_e)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    xs = list(xs)
    return st.stdev(xs) if len(xs) > 1 else float("nan")


def stability(sets: list[set]) -> dict:
    n = len(sets)
    counts = Counter(x for s in sets for x in s)
    union = len(counts)
    in_all = sum(1 for c in counts.values() if c == n)
    in_one = sum(1 for c in counts.values() if c == 1) if n > 1 else 0
    return {"union": union, "in_all": in_all, "partial": union - in_all, "in_one": in_one}


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

BANNED = ["\u2014", "\u2013", "robust", "seamless", "crucially", "notably", "delve"]


def style_check(text: str, name: str) -> None:
    low = text.lower()
    bad = [w for w in BANNED if w in low]
    if bad:
        raise SystemExit(f"Style check failed for {name}: {bad}")


def fmt(x, digits=3):
    if isinstance(x, float):
        if math.isnan(x):
            return "n/a"
        return f"{x:.{digits}f}"
    return str(x)


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(c) for c in r) + " |")
    return "\n".join(out)


class Numbers:
    def __init__(self):
        self.rows: list[tuple[str, str, str, str, str]] = []

    def add(self, key: str, value, note: str, result_file: str):
        if isinstance(value, float):
            value = "nan" if math.isnan(value) else f"{value:.4f}"
        self.rows.append((key, str(value), note.replace("\t", " ").replace("\n", " "), SCRIPT, result_file))

    def write(self, path: Path):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(["key", "value", "note", "script", "result_file"])
            w.writerows(self.rows)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def load_runs(res_dir: Path):
    log = json.loads((res_dir / "run_log.json").read_text(encoding="utf-8"))
    ok = sorted(r["run"] for r in log["runs"] if r.get("success"))
    runs = {n: json.loads((res_dir / f"run_{n:02d}.json").read_text(encoding="utf-8")) for n in ok}
    return log, runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RES_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the results directory")
    ap.add_argument("--planned", type=int, default=10, help="runs that were planned")
    args = ap.parse_args()
    res_dir = args.results_dir
    out_dir = args.out_dir or res_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log, runs = load_runs(res_dir)
    run_ids = sorted(runs)
    n = len(run_ids)
    if n < 2:
        raise SystemExit("Need at least 2 successful runs.")
    first_key = run_ids[0]
    all_keys = list(runs[first_key].keys())
    dome = [k for k in all_keys if not k.startswith("publication/")]
    pub = [k for k in all_keys if k.startswith("publication/")]
    assert len(dome) == 21, len(dome)
    texts = {k: [runs[r][k].strip() for r in run_ids] for k in all_keys}
    nums = Numbers()
    rf = f"{OUT_REL}/per_field.csv"

    # ---- run log: outcome, time, failures, retries -----------------------------------------
    recs = {r["run"]: r for r in log["runs"]}
    attempts_all = [a for r in log["runs"] for a in r["attempts"] if "skipped" not in a]
    failed_attempts = [a for a in attempts_all if not a.get("success")]
    secs = [recs[r]["seconds"] for r in run_ids]
    runs_failed_final = [r["run"] for r in log["runs"] if not r.get("success")]
    runs_with_retry = [r["run"] for r in log["runs"] if r.get("retries", 0) > 0]
    t_start = min(a["start"] for a in attempts_all)
    t_end = max(a["end"] for a in attempts_all)
    import datetime as dt
    batch_min = (dt.datetime.fromisoformat(t_end) - dt.datetime.fromisoformat(t_start)).total_seconds() / 60
    # The service seems to work through the runs one after the other, so the call time of a run that waited for
    # another one includes that wait. Estimated service time: from the later of its own start and the previous
    # reply to its own reply (valid when no failed call sits in between).
    order = sorted(run_ids, key=lambda r: recs[r]["end"])
    service, prev_end = {}, None
    for r in order:
        s0 = dt.datetime.fromisoformat(recs[r]["start"])
        e0 = dt.datetime.fromisoformat(recs[r]["end"])
        begin = s0 if prev_end is None else max(s0, prev_end)
        service[r] = (e0 - begin).total_seconds()
        prev_end = e0
    svc = list(service.values())
    n_wait = sum(1 for r in run_ids if recs[r]["seconds"] - service[r] > 30)
    lg = f"{OUT_REL}/run_log.json"
    nums.add("runs_planned", args.planned, "runs asked for", lg)
    nums.add("runs_recorded", len(log["runs"]), "runs with a record in the log", lg)
    nums.add("runs_successful", n, "runs that returned a full reply with filled DOME fields", lg)
    nums.add("runs_failed_final", len(runs_failed_final), "runs still failed after the one retry", lg)
    nums.add("attempts_total", len(attempts_all), "calls made to the service, retries included", lg)
    nums.add("attempts_failed", len(failed_attempts), "calls that failed", lg)
    nums.add("runs_with_retry", len(runs_with_retry), "runs that needed their one retry", lg)
    nums.add("max_parallel_runs", log.get("max_parallel_runs", 2), "runs in flight at the same time at most", lg)
    nums.add("seconds_mean", mean(secs), "mean seconds of the successful call, per run", lg)
    nums.add("seconds_sd", sd(secs), "sample standard deviation of seconds", lg)
    nums.add("seconds_median", st.median(secs), "median seconds", lg)
    nums.add("seconds_min", min(secs), "shortest run in seconds", lg)
    nums.add("seconds_max", max(secs), "longest run in seconds", lg)
    nums.add("minutes_mean", mean(secs) / 60, "mean minutes per run", lg)
    nums.add("batch_minutes", batch_min, "first call start to last call end, all runs, two at a time", lg)
    nums.add("service_seconds_mean", mean(svc), "estimated time the service spent on one run, from the later of the run's start and the previous reply to its own reply", lg)
    nums.add("service_seconds_sd", sd(svc), "sample standard deviation of the estimated service time", lg)
    nums.add("service_seconds_median", st.median(svc), "median estimated service time", lg)
    nums.add("service_seconds_min", min(svc), "shortest estimated service time", lg)
    nums.add("service_seconds_max", max(svc), "longest estimated service time", lg)
    nums.add("service_minutes_mean", mean(svc) / 60, "mean estimated service minutes per run", lg)
    nums.add("runs_that_waited_over_30s", n_wait, "runs whose call time exceeded the estimated service time by more than 30 seconds, meaning they waited for the other run", lg)
    nums.add("throughput_runs_per_hour", 3600 / mean(svc), "runs the service finished per hour at two in flight, from the estimated service time", lg)

    # ---- pairwise similarity ---------------------------------------------------------------
    pair_rows = []
    per_field = {}
    sample_pairs = []
    for k in dome:
        ts = dict(zip(run_ids, texts[k]))
        ls, r_l, r_1 = [], [], []
        for a, b in itertools.combinations(run_ids, 2):
            d, rl, r1 = lev(ts[a], ts[b]), rouge_l_f1(ts[a], ts[b]), rouge_1_f1(ts[a], ts[b])
            pair_rows.append({"field": k, "run_a": a, "run_b": b, "edit_distance": d, "rouge_l_f1": rl, "rouge_1_f1": r1})
            ls.append(d)
            r_l.append(rl)
            r_1.append(r1)
            sample_pairs.append((ts[a], ts[b]))
        norm = [norm_text(t) for t in texts[k]]
        per_field[k] = {
            "field": k,
            "section": k.split("/")[0],
            "n_runs": n,
            "distinct_texts": len(set(texts[k])),
            "identical_all_runs": len(set(texts[k])) == 1,
            "identical_after_normalising": len(set(norm)) == 1,
            "mean_chars": mean(len(t) for t in texts[k]),
            "sd_chars": sd(len(t) for t in texts[k]),
            "edit_distance_mean": mean(ls),
            "edit_distance_sd": sd(ls),
            "edit_distance_max": max(ls),
            "rouge_l_f1_mean": mean(r_l),
            "rouge_l_f1_min": min(r_l),
            "rouge_1_f1_mean": mean(r_1),
        }
    rouge_diff = rouge_check(sample_pairs)

    n_ident = sum(per_field[k]["identical_all_runs"] for k in dome)
    n_ident_norm = sum(per_field[k]["identical_after_normalising"] for k in dome)
    ed_all = [per_field[k]["edit_distance_mean"] for k in dome]
    rl_all = [per_field[k]["rouge_l_f1_mean"] for k in dome]
    r1_all = [per_field[k]["rouge_1_f1_mean"] for k in dome]
    ed_pairs = [p["edit_distance"] for p in pair_rows]
    rl_pairs = [p["rouge_l_f1"] for p in pair_rows]
    pf = f"{OUT_REL}/per_field.csv"
    pw = f"{OUT_REL}/pairwise.csv"
    nums.add("fields_analysed", len(dome), "DOME fields, the 8 publication fields are left out", pf)
    nums.add("run_pairs", n * (n - 1) // 2, "pairs of successful runs", pw)
    ident_names = ", ".join(k for k in dome if per_field[k]["identical_all_runs"]) or "none"
    nums.add("fields_identical_all_runs", n_ident, "fields with exactly the same text in every successful run: " + ident_names, pf)
    nums.add("fields_identical_all_runs_share", n_ident / len(dome), "same, as a share of the 21 fields", pf)
    nums.add("fields_identical_after_normalising", n_ident_norm, "identical in every run after removing markdown marks, layout and case", pf)
    nums.add("distinct_texts_per_field_mean", mean(per_field[k]["distinct_texts"] for k in dome), "mean number of different texts per field among the successful runs", pf)
    nums.add("edit_distance_mean", mean(ed_all), "mean over fields of the mean pairwise normalised Levenshtein distance (characters)", pf)
    nums.add("edit_distance_sd_over_fields", sd(ed_all), "sample SD over the 21 fields of the per-field mean", pf)
    nums.add("edit_distance_min_field", min(ed_all), "lowest per-field mean edit distance: " + min(dome, key=lambda k: per_field[k]["edit_distance_mean"]), pf)
    nums.add("edit_distance_max_field", max(ed_all), "highest per-field mean edit distance: " + max(dome, key=lambda k: per_field[k]["edit_distance_mean"]), pf)
    nums.add("edit_distance_pairs_median", st.median(ed_pairs), "median over all field and run pair combinations", pw)
    nums.add("char_similarity_mean", 1 - mean(ed_all), "one minus the mean edit distance", pf)
    nums.add("rouge_l_f1_mean", mean(rl_all), "mean over fields of the mean pairwise ROUGE-L F1", pf)
    nums.add("rouge_l_f1_sd_over_fields", sd(rl_all), "sample SD over the 21 fields", pf)
    nums.add("rouge_l_f1_min_field", min(rl_all), "lowest per-field mean ROUGE-L F1: " + min(dome, key=lambda k: per_field[k]["rouge_l_f1_mean"]), pf)
    nums.add("rouge_l_f1_max_field", max(rl_all), "highest per-field mean ROUGE-L F1: " + max(dome, key=lambda k: per_field[k]["rouge_l_f1_mean"]), pf)
    nums.add("rouge_l_f1_pairs_median", st.median(rl_pairs), "median over all field and run pair combinations", pw)
    nums.add("rouge_1_f1_mean", mean(r1_all), "mean over fields of the mean pairwise ROUGE-1 F1 (word overlap, order ignored)", pf)
    nums.add("rouge_check_max_abs_diff", rouge_diff, "largest difference between the fast ROUGE-L F1 used here and the rouge_score package on 25 sample pairs", pw)
    sec_ed, sec_rl = {}, {}
    for s in SECTIONS:
        ks = [k for k in dome if k.startswith(s + "/")]
        sec_ed[s] = mean(per_field[k]["edit_distance_mean"] for k in ks)
        sec_rl[s] = mean(per_field[k]["rouge_l_f1_mean"] for k in ks)
        nums.add(f"edit_distance_mean_{s}", sec_ed[s], f"mean over the {len(ks)} {s} fields", pf)
        nums.add(f"rouge_l_f1_mean_{s}", sec_rl[s], f"mean over the {len(ks)} {s} fields", pf)
    len_all = [per_field[k]["mean_chars"] for k in dome]
    nums.add("chars_per_field_mean", mean(len_all), "mean characters per field over fields and runs", pf)
    cv = [per_field[k]["sd_chars"] / per_field[k]["mean_chars"] for k in dome if per_field[k]["mean_chars"]]
    nums.add("chars_cv_mean", mean(cv), "mean over fields of SD of length across runs divided by mean length", pf)

    # publication fields (reported apart, they are mostly looked up from the DOI)
    pub_ident = [k for k in pub if len(set(texts[k])) == 1]
    nums.add("publication_fields_identical_all_runs", len(pub_ident), f"of {len(pub)} publication fields: " + ", ".join(k.split("/")[1] for k in pub_ident), pf)

    # ---- abstention -------------------------------------------------------------------------
    unit_runs = {k: [parse_units(t) for t in texts[k]] for k in dome}
    abst_counts_units: list[int] = []
    unit_unan_abs = unit_unan_ans = unit_split = 0
    unit_union = unit_common = 0
    for k in dome:
        flags_any = [has_abstain(t) for t in texts[k]]
        flags_whole = [abstain_whole(t) for t in texts[k]]
        per_field[k]["abstain_any_runs"] = sum(flags_any)
        per_field[k]["abstain_any_share"] = sum(flags_any) / n
        per_field[k]["abstain_any_status"] = "all" if all(flags_any) else ("none" if not any(flags_any) else "split")
        per_field[k]["abstain_whole_runs"] = sum(flags_whole)
        per_field[k]["abstain_whole_status"] = "all" if all(flags_whole) else ("none" if not any(flags_whole) else "split")
        lines_ct = [len(ABSTAIN.findall(t)) for t in texts[k]]
        per_field[k]["abstain_phrases_mean"] = mean(lines_ct)
        per_field[k]["abstain_phrases_sd"] = sd(lines_ct)
        keysets = [set(u) for u in unit_runs[k]]
        union = set().union(*keysets)
        common = set.intersection(*keysets)
        unit_union += len(union)
        unit_common += len(common)
        per_field[k]["sub_answers_union"] = len(union)
        per_field[k]["sub_answers_in_all_runs"] = len(common)
        for key in common:
            c = sum(has_abstain(u[key]) for u in unit_runs[k])
            abst_counts_units.append(c)
            if c == n:
                unit_unan_abs += 1
            elif c == 0:
                unit_unan_ans += 1
            else:
                unit_split += 1
        per_field[k]["sub_answers_split_abstention"] = sum(1 for key in common if 0 < sum(has_abstain(u[key]) for u in unit_runs[k]) < n)
    st_any = Counter(per_field[k]["abstain_any_status"] for k in dome)
    st_whole = Counter(per_field[k]["abstain_whole_status"] for k in dome)
    kappa = fleiss_kappa(abst_counts_units, n)
    unit_total = unit_unan_abs + unit_unan_ans + unit_split
    nums.add("abstain_any_fields_all_runs", st_any["all"], "fields where every run contains the phrase 'not enough information'", pf)
    nums.add("abstain_any_fields_no_run", st_any["none"], "fields where no run contains the phrase", pf)
    nums.add("abstain_any_fields_split", st_any["split"], "fields where some runs contain the phrase and others do not", pf)
    nums.add("abstain_whole_fields_all_runs", st_whole["all"], "fields where every run answers only with the phrase (heading lines ignored)", pf)
    nums.add("abstain_whole_fields_no_run", st_whole["none"], "fields where no run answers only with the phrase", pf)
    nums.add("abstain_whole_fields_split", st_whole["split"], "fields where only some runs answer only with the phrase", pf)
    nums.add("abstain_phrases_per_field_mean", mean(per_field[k]["abstain_phrases_mean"] for k in dome), "mean count of the phrase per field and run", pf)
    nums.add("sub_answers_union", unit_union, "labelled sub-answers seen in any run (summed over fields)", pf)
    nums.add("sub_answers_in_all_runs", unit_common, "labelled sub-answers with the same label path in every run", pf)
    nums.add("sub_answers_in_all_runs_share", unit_common / unit_union if unit_union else float("nan"), "same, as a share of all sub-answers seen", pf)
    nums.add("sub_answers_unanimous_abstain", unit_unan_abs, "sub-answers present in every run where every run says not enough information", pf)
    nums.add("sub_answers_unanimous_answer", unit_unan_ans, "sub-answers present in every run where no run says not enough information", pf)
    nums.add("sub_answers_split", unit_split, "sub-answers present in every run where the runs disagree on abstaining", pf)
    nums.add("sub_answers_unanimous_share", (unit_unan_abs + unit_unan_ans) / unit_total if unit_total else float("nan"), "share of matched sub-answers with the same abstention status in every run", pf)
    nums.add("abstention_fleiss_kappa", kappa, "Fleiss kappa, abstains or answers, runs as raters, matched sub-answers as items", pf)

    # ---- URLs and numbers -------------------------------------------------------------------
    classes = ["urls", "numbers", "integers", "decimals", "numbers_with_units"]
    pooled = {c: {"union": 0, "in_all": 0, "partial": 0, "in_one": 0} for c in classes}
    jacc = {c: [] for c in classes}
    for k in dome:
        per_run = [numbers_of(t) for t in texts[k]]
        sets = {"urls": [urls_of(t) for t in texts[k]]}
        for c in classes[1:]:
            sets[c] = [pr[c] for pr in per_run]
        for c in classes:
            s = stability(sets[c])
            for key, v in s.items():
                pooled[c][key] += v
                per_field[k][f"{c}_{key}"] = v
            per_field[k][f"{c}_share_in_all"] = (s["in_all"] / s["union"]) if s["union"] else float("nan")
            if s["union"]:
                jacc[c].append(mean(len(a & b) / len(a | b) for a, b in itertools.combinations(sets[c], 2) if (a | b)))
    for c in classes:
        p = pooled[c]
        share = p["in_all"] / p["union"] if p["union"] else float("nan")
        pooled[c]["share"] = share
        nums.add(f"{c}_distinct_union", p["union"], f"distinct {c.replace('_', ' ')} found in at least one run (counted per field, summed)", pf)
        nums.add(f"{c}_in_every_run", p["in_all"], f"of those, found in every successful run", pf)
        nums.add(f"{c}_in_some_runs", p["partial"], "found in only some runs", pf)
        nums.add(f"{c}_in_one_run_only", p["in_one"], "found in exactly one run", pf)
        nums.add(f"{c}_share_in_every_run", share, "in every run as a share of all distinct items", pf)
        nums.add(f"{c}_mean_pairwise_jaccard", mean(jacc[c]), "mean over fields with any item of the mean pairwise Jaccard overlap between two runs", pf)

    # ---- per_field.csv ----------------------------------------------------------------------
    cols = list(per_field[dome[0]].keys())
    with open(out_dir / "per_field.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for k in dome:
            row = {c: (round(v, 4) if isinstance(v, float) else v) for c, v in per_field[k].items()}
            w.writerow(row)
    with open(out_dir / "pairwise.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["field", "run_a", "run_b", "edit_distance", "rouge_l_f1", "rouge_1_f1"], lineterminator="\n")
        w.writeheader()
        for p in pair_rows:
            w.writerow({**p, "edit_distance": round(p["edit_distance"], 4), "rouge_l_f1": round(p["rouge_l_f1"], 4), "rouge_1_f1": round(p["rouge_1_f1"], 4)})

    # ---- run 1 against the final-system output on disk --------------------------------------
    existing = {k: v.strip() if isinstance(v, str) else str(v) for k, v in json.loads(EXISTING.read_text(encoding="utf-8")).items()}
    existing_alt = {k: v.strip() if isinstance(v, str) else str(v) for k, v in json.loads(EXISTING_ALT.read_text(encoding="utf-8")).items()}
    alt_same = sum(existing[k] == existing_alt[k] for k in dome)
    r1 = run_ids[0]
    cmp_rows = []
    inside = 0
    for k in dome:
        a, b = runs[r1][k].strip(), existing[k]
        ev = {r: lev(existing[k], runs[r][k].strip()) for r in run_ids}
        # distance of each run to the other runs, to see whether the existing output sits inside the cloud of the runs
        own = [mean(lev(runs[r][k].strip(), runs[s][k].strip()) for s in run_ids if s != r) for r in run_ids]
        e_mean = mean(ev.values())
        in_cloud = e_mean <= max(own)
        inside += in_cloud
        # rank of the earlier output among all texts of the field (the runs and itself): 1 is closest to the others
        pool = [runs[r][k].strip() for r in run_ids] + [existing[k]]
        pool_mean = [mean(lev(pool[i], pool[j]) for j in range(len(pool)) if j != i) for i in range(len(pool))]
        rank_ex = 1 + sum(1 for v in pool_mean[:-1] if v < pool_mean[-1])
        ua, ub = set(parse_units(a)), set(parse_units(b))
        sa, sb = structure(a), structure(b)
        cmp_rows.append({
            "field": k,
            "identical": a == b,
            "edit_distance_run1_vs_existing": round(lev(a, b), 4),
            "rouge_l_f1_run1_vs_existing": round(rouge_l_f1(a, b), 4),
            "rouge_1_f1_run1_vs_existing": round(rouge_1_f1(a, b), 4),
            "chars_run1": sa["chars"],
            "chars_existing": sb["chars"],
            "label_overlap_jaccard": round(len(ua & ub) / len(ua | ub), 4) if (ua | ub) else 1.0,
            "abstain_phrases_run1": sa["abstain_phrases"],
            "abstain_phrases_existing": sb["abstain_phrases"],
            "starts_with_bullet_run1": sa["starts_with_bullet"],
            "starts_with_bullet_existing": sb["starts_with_bullet"],
            "has_bold_run1": sa["has_bold"],
            "has_bold_existing": sb["has_bold"],
            "mean_edit_distance_existing_vs_all_runs": round(e_mean, 4),
            "mean_edit_distance_run_vs_run": round(per_field[k]["edit_distance_mean"], 4),
            "existing_inside_cloud_of_runs": in_cloud,
            "existing_rank_among_texts": rank_ex,
        })
    with open(out_dir / "run1_vs_existing.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cmp_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(cmp_rows)
    cf = f"{OUT_REL}/run1_vs_existing.csv"
    c_ed = [r["edit_distance_run1_vs_existing"] for r in cmp_rows]
    c_rl = [r["rouge_l_f1_run1_vs_existing"] for r in cmp_rows]
    c_r1 = [r["rouge_1_f1_run1_vs_existing"] for r in cmp_rows]
    e_all = [r["mean_edit_distance_existing_vs_all_runs"] for r in cmp_rows]
    nums.add("existing_run_compared", r1, "run number compared with the final-system output on disk", cf)
    nums.add("existing_alt_copy_identical_fields", alt_same, "DOME fields identical between the two copies of the final-system output on disk (all 21 expected)", cf)
    nums.add("run1_vs_existing_fields_identical", sum(r["identical"] for r in cmp_rows), "DOME fields with exactly the same text", cf)
    nums.add("run1_vs_existing_edit_distance_mean", mean(c_ed), "mean over the 21 fields of the normalised Levenshtein distance", cf)
    nums.add("run1_vs_existing_rouge_l_f1_mean", mean(c_rl), "mean over the 21 fields of ROUGE-L F1", cf)
    nums.add("run1_vs_existing_rouge_1_f1_mean", mean(c_r1), "mean over the 21 fields of ROUGE-1 F1", cf)
    nums.add("existing_vs_all_runs_edit_distance_mean", mean(e_all), "mean over fields of the mean edit distance between the existing output and each run", cf)
    nums.add("run_vs_run_edit_distance_mean", mean(ed_all), "same measure between runs, for reference", pf)
    nums.add("existing_inside_cloud_fields", inside, "fields where the existing output is no farther from the runs (mean edit distance) than the most unusual run is from the other runs", cf)
    nums.add("run1_vs_existing_label_overlap_mean", mean(r["label_overlap_jaccard"] for r in cmp_rows), "mean Jaccard overlap of the labelled sub-answer paths", cf)
    ranks = [r["existing_rank_among_texts"] for r in cmp_rows]
    n_texts = n + 1
    nums.add("existing_rank_mean", mean(ranks), f"mean over fields of the rank of the earlier output among {n_texts} texts (the {n} runs and itself) by mean edit distance to the others, 1 is closest", cf)
    nums.add("existing_rank_expected", (n_texts + 1) / 2, "mean rank expected if the earlier output were one more draw from the same system", cf)
    nums.add("existing_rank_farthest_fields", sum(1 for x in ranks if x == n_texts), "fields where the earlier output is the farthest of all texts from the others", cf)
    nums.add("existing_rank_closest_half_fields", sum(1 for x in ranks if x <= (n_texts + 1) / 2), "fields where the earlier output is in the closer half", cf)

    st_run1 = [structure(runs[r1][k].strip()) for k in dome]
    st_ex = [structure(existing[k]) for k in dome]
    st_runs = [[structure(runs[r][k].strip()) for k in dome] for r in run_ids]

    def share(rows, key):
        return mean(1.0 if r[key] else 0.0 for r in rows)

    def avg(rows, key):
        return mean(r[key] for r in rows)

    feat = [
        ("fields starting with a bullet", "starts_with_bullet", True),
        ("fields with bold marks", "has_bold", True),
        ("fields with the phrase not enough information", "abstain_any", True),
        ("fields with nested bullets", "nested_bullets", True),
        ("mean characters per field", "chars", False),
        ("mean labelled sub-answers per field", "labelled_sub_answers", False),
        ("mean phrase count per field", "abstain_phrases", False),
        ("mean links per field", "urls", False),
    ]
    feat_rows = []
    for label, key, is_share in feat:
        f = share if is_share else avg
        r_vals = [f(rows, key) for rows in st_runs]
        if is_share:
            cells = [f"{v * 100:.0f} percent" for v in (f(st_run1, key), f(st_ex, key), mean(r_vals), min(r_vals), max(r_vals))]
        else:
            digits = 0 if key == "chars" else 1
            cells = [f"{v:.{digits}f}" for v in (f(st_run1, key), f(st_ex, key), mean(r_vals), min(r_vals), max(r_vals))]
        feat_rows.append([label] + cells)
        nums.add(f"format_{key}_run1", f(st_run1, key), f"run 1, {label}", cf)
        nums.add(f"format_{key}_existing", f(st_ex, key), f"final-system output on disk, {label}", cf)
        nums.add(f"format_{key}_runs_mean", mean(r_vals), f"mean of the {n} successful runs, {label}", cf)

    # ---- optional check against the raw replies (not committed, present on the machine that made the runs)
    raw_dir = REV / "raw" / "rerun"
    raw_files = [raw_dir / f"raw_{r:02d}.json" for r in run_ids]
    if all(p.exists() for p in raw_files):
        eq = tot = 0
        changed = set()
        for r, p in zip(run_ids, raw_files):
            raw = json.loads(p.read_text(encoding="utf-8"))
            dj = raw.get("download_json") or {}
            for k, o in zip(all_keys, raw["outputs"]):
                tot += 1
                eq += dj.get(k) == o
                if runs[r][k] != (o or "").strip():
                    changed.add(k)
        qc = "Revision_2026/raw/rerun (not committed)"
        nums.add("qc_json_file_equals_returned_texts", f"{eq} of {tot}", "texts in the JSON file offered by the service that equal the 29 returned texts, over all successful runs", qc)
        nums.add("qc_fields_changed_by_registry_mapping", ", ".join(sorted(changed)) or "none", "fields where the Registry mapping changes the returned text (tags become a comma list)", qc)

    # ---- summary.md -------------------------------------------------------------------------
    sections_text = []
    sections_text.append("# Run-to-run reproducibility of the official Registry Copilot, one paper\n")
    sections_text.append(
        "This note reports how much the Copilot built into the official DOME Registry changes its answers when the same "
        "input is sent again. The input is the AlphaFold 2 paper (PMC8371605, DOI 10.1038/s41586-021-03819-2), the article "
        "PDF first and then the two supplementary PDFs, together with the DOI, which is what a Registry user uploads. "
        "Every run goes through the same hookup the official Registry uses: a Gradio client logs in to the Copilot "
        "service named in the Registry's production settings, calls the endpoint /generate_dome and maps the 29 returned "
        "texts onto the DOME fields in the fixed order of the Registry code. The analysis uses the 21 DOME fields "
        "(dataset 4, optimization 8, model 4, evaluation 5). The 8 publication fields are not analysed. "
        "Nothing here was judged by a language model. The runs use the deployed final system. "
        "The public code of the Copilot (IFCA dome-copilot) is set to Mistral Small 3.1 24B Instruct for the answers and Qwen3-Embedding-4B for retrieval, "
        "both served by AI4EOSC; the settings of the deployed service itself were not inspected.\n"
    )
    sections_text.append("## In short\n")
    sections_text.append(
        f"- {n} of {args.planned} runs succeeded; {len(failed_attempts)} of {len(attempts_all)} calls failed; a call took {fmt(mean(secs) / 60, 1)} minutes on average (SD {fmt(sd(secs) / 60, 1)}), of which the service itself needed about {fmt(mean(svc) / 60, 1)} minutes per run.\n"
        f"- {n_ident} of 21 fields have identical text in all {n} runs. Mean pairwise edit distance {fmt(mean(ed_all))}, mean pairwise ROUGE-L F1 {fmt(mean(rl_all))}.\n"
        f"- The phrase not enough information is in all runs for {st_any['all']} fields, in no run for {st_any['none']} and in some runs for {st_any['split']}. "
        f"Of {unit_total} matched sub-answers, {fmt((unit_unan_abs + unit_unan_ans) / unit_total * 100 if unit_total else float('nan'), 1)} percent have the same abstention status in every run.\n"
        f"- {fmt(pooled['urls']['share'] * 100, 1)} percent of the distinct links and {fmt(pooled['numbers']['share'] * 100, 1)} percent of the distinct numbers appear in every run.\n"
        f"- Run {r1} against the earlier final-system output: mean edit distance {fmt(mean(c_ed))}, mean ROUGE-L F1 {fmt(mean(c_rl))}; "
        f"the runs differ from each other by {fmt(mean(ed_all))} and {fmt(mean(rl_all))}.\n"
    )
    sections_text.append("## Outcome of the runs\n")
    out_rows = []
    for r in log["runs"]:
        ats = [a for a in r["attempts"] if "skipped" not in a]
        out_rows.append([r["run"], len(ats), "ok" if r.get("success") else "failed",
                         f"{r['seconds']:.0f}" if r.get("seconds") is not None else "n/a",
                         f"{service[r['run']]:.0f}" if r["run"] in service else "n/a", r.get("filled_dome21", "n/a")])
    sections_text.append(md_table(["Run", "Calls made", "Outcome", "Call time (s)", "Estimated service time (s)", "DOME fields filled (of 21)"], out_rows))
    sections_text.append(
        f"\n{n} of {args.planned} planned runs succeeded. Calls that failed: {len(failed_attempts)} of {len(attempts_all)}. "
        f"Runs that used their one retry: {len(runs_with_retry)}. Runs that still failed after the retry: {len(runs_failed_final)}. "
        f"A successful run took {fmt(mean(secs) / 60, 1)} minutes on average ({fmt(mean(secs), 0)} seconds, sample SD {fmt(sd(secs), 0)} seconds, "
        f"range {fmt(min(secs), 0)} to {fmt(max(secs), 0)} seconds). Two runs were active at most at any time, and the whole batch took "
        f"{fmt(batch_min, 1)} minutes from the first call to the last reply. The service seems to work through the runs one after the other: "
        f"in {n_wait} of {n} runs the call took more than 30 seconds longer than the time the service spent on the run, which fits a wait behind the other run in flight. "
        f"Estimated from the times of the replies, the service spent {fmt(mean(svc) / 60, 1)} minutes per run on average ({fmt(mean(svc), 0)} seconds, "
        f"sample SD {fmt(sd(svc), 0)} seconds), which is {fmt(3600 / mean(svc), 1)} runs an hour.\n"
    )
    sections_text.append("## How alike are the runs\n")
    sections_text.append(
        f"Of the 21 DOME fields, {n_ident} have exactly the same text in all {n} runs" + (f" ({ident_names})" if n_ident else "") + ". "
        f"After removing markdown marks, line layout and case, "
        f"{n_ident_norm} are the same. On average a field has {fmt(mean(per_field[k]['distinct_texts'] for k in dome), 1)} different texts among the {n} runs. "
        f"Of the 8 publication fields, {len(pub_ident)} are identical in all runs ({', '.join(k.split('/')[1] for k in pub_ident) or 'none'}).\n\n"
        f"Two measures are used for each pair of runs and each field. The normalised edit distance is the Levenshtein distance between the two texts "
        f"divided by the length of the longer text, so 0 means identical and 1 means nothing in common. ROUGE-L F1 is the F1 of the longest common "
        f"subsequence of word tokens, with the tokens of the rouge_score package (lower case, letters and digits only, no stemming). "
        f"There are {n * (n - 1) // 2} pairs of runs, so {n * (n - 1) // 2 * len(dome)} comparisons in all. "
        f"Averaged over the 21 fields, the mean pairwise edit distance is {fmt(mean(ed_all))} (SD over fields {fmt(sd(ed_all))}) "
        f"and the mean pairwise ROUGE-L F1 is {fmt(mean(rl_all))} (SD over fields {fmt(sd(rl_all))}). "
        f"Word overlap with the order ignored (ROUGE-1 F1) is {fmt(mean(r1_all))}.\n"
    )
    sec_rows = [[s, sum(1 for k in dome if k.startswith(s + '/')), sec_ed[s], sec_rl[s],
                 sum(per_field[k]["identical_all_runs"] for k in dome if k.startswith(s + "/"))] for s in SECTIONS]
    sections_text.append(md_table(["Section", "Fields", "Mean edit distance", "Mean ROUGE-L F1", "Fields identical in all runs"], sec_rows))
    sections_text.append("")
    hi = max(dome, key=lambda k: per_field[k]["edit_distance_mean"])
    lo = min(dome, key=lambda k: per_field[k]["edit_distance_mean"])
    sections_text.append(
        f"\nThe most stable field is {lo} (edit distance {fmt(per_field[lo]['edit_distance_mean'])}, ROUGE-L F1 {fmt(per_field[lo]['rouge_l_f1_mean'])}). "
        f"The least stable is {hi} (edit distance {fmt(per_field[hi]['edit_distance_mean'])}, ROUGE-L F1 {fmt(per_field[hi]['rouge_l_f1_mean'])}). "
        f"The size of the answers is steady: the mean length of a field is {fmt(mean(len_all), 0)} characters and the SD of the length across runs "
        f"is {fmt(mean(cv) * 100, 1)} percent of the mean on average.\n"
    )
    sections_text.append("### Every field\n")
    pf_rows = []
    for k in dome:
        d = per_field[k]
        pf_rows.append([k, "yes" if d["identical_all_runs"] else "no", d["distinct_texts"], d["edit_distance_mean"], d["rouge_l_f1_mean"],
                        f"{d['abstain_any_runs']} of {n}", d["abstain_any_status"]])
    sections_text.append(md_table(["Field", "Identical in all runs", "Different texts", "Edit distance", "ROUGE-L F1",
                                   "Runs with the phrase", "Phrase in all, none or split"], pf_rows))
    sections_text.append("")
    sections_text.append("\n## Agreement on not enough information\n")
    sections_text.append(
        f"The final system is told to write the sentence \"Not enough information is available\" where the paper does not give the answer. "
        f"Counting a field as abstaining when it contains that phrase anywhere, the phrase appears in all {n} runs for {st_any['all']} fields, in no run "
        f"for {st_any['none']} fields and in only some runs for {st_any['split']} fields. Counting a field as fully abstaining only when every content line carries the phrase, "
        f"the numbers are {st_whole['all']} fields in all runs, {st_whole['none']} in no run and {st_whole['split']} split. "
        f"Fields hold several labelled sub-answers, so a finer view is useful. Of {unit_union} labelled sub-answers seen in any run, {unit_common} "
        f"({fmt(unit_common / unit_union * 100 if unit_union else float('nan'), 1)} percent) carry the same label path in every run. "
        f"Among those {unit_total}, {unit_unan_abs} say not enough information in every run, {unit_unan_ans} do so in no run and {unit_split} split. "
        f"The share with the same abstention status in all runs is {fmt((unit_unan_abs + unit_unan_ans) / unit_total * 100 if unit_total else float('nan'), 1)} percent, "
        f"and Fleiss kappa, with the runs as raters, is {fmt(kappa)}.\n"
    )
    sections_text.append("## Links and numbers\n")
    cls_names = {"urls": "Links (URLs)", "numbers": "Numbers, all", "integers": "Integers", "decimals": "Decimals", "numbers_with_units": "Numbers with a unit"}
    un_rows = [[cls_names[c], pooled[c]["union"], pooled[c]["in_all"], pooled[c]["partial"], pooled[c]["in_one"],
                f"{fmt(pooled[c]['share'] * 100, 1)} percent" if pooled[c]["union"] else "n/a", mean(jacc[c])] for c in classes]
    sections_text.append(md_table(["Item", "Distinct in any run", "In every run", "In only some runs", "In one run only", "Share in every run", "Mean pairwise Jaccard"], un_rows))
    sections_text.append(
        f"\nItems are counted per field and then added up, so the same number in two fields counts twice. Numbers are the numeric tokens outside links; "
        f"numbers with a unit are a number followed by a percent sign or a unit word from a fixed list (for example min, h, GB, residues, TPU cores).\n"
    )
    sections_text.append("## Run 1 against the final-system output already on disk\n")
    sections_text.append(
        f"The comparison file is the final-system output for the same paper from the 222 paper run of March 2026 "
        f"(Copilot_222_v2_Processed_2026-03-02/PMC8371605.json). A second copy made for the 30 paper evaluation has the same text in {alt_same} of the 21 DOME fields, "
        f"so both copies come from one earlier run. Run {r1} has the same text as it in {sum(r['identical'] for r in cmp_rows)} of 21 fields. "
        f"Averaged over fields, the edit distance is {fmt(mean(c_ed))}, ROUGE-L F1 is {fmt(mean(c_rl))} and ROUGE-1 F1 is {fmt(mean(c_r1))}. "
        f"For reference, the runs differ from each other by an edit distance of {fmt(mean(ed_all))} and the earlier output differs from the {n} new runs by "
        f"{fmt(mean(e_all))} on average. In {inside} of 21 fields the earlier output is no farther from the new runs than the most unusual new run is from the other new runs.\n\n"
        f"A second check treats the earlier output as one more draw. For each field the {n_texts} texts (the {n} new runs and the earlier output) are ranked by their mean edit distance "
        f"to the others, 1 for the text closest to the rest. If the earlier output came from the same system, its mean rank over the 21 fields would be near {fmt((n_texts + 1) / 2, 1)}. "
        f"It is {fmt(mean(ranks), 1)}, and it is the farthest text in {sum(1 for x in ranks if x == n_texts)} of 21 fields.\n"
    )
    cmp_tbl = [[r["field"], r["edit_distance_run1_vs_existing"], r["rouge_l_f1_run1_vs_existing"], r["label_overlap_jaccard"],
                f"{r['chars_run1']} / {r['chars_existing']}", f"{r['abstain_phrases_run1']} / {r['abstain_phrases_existing']}",
                "yes" if r["existing_inside_cloud_of_runs"] else "no", f"{r['existing_rank_among_texts']} of {n_texts}"] for r in cmp_rows]
    sections_text.append(md_table(["Field", "Edit distance", "ROUGE-L F1", "Label overlap", "Characters run 1 / earlier", "Phrase count run 1 / earlier", "Earlier output within the spread of the runs", "Rank of the earlier output (1 is closest to the rest)"], cmp_tbl))
    sections_text.append("\n### Format\n")
    sections_text.append(md_table(["Feature", f"Run {r1}", "Earlier output", f"Mean of {n} runs", "Lowest run", "Highest run"], feat_rows))
    sections_text.append("")
    sections_text.append("\n## Limitations\n")
    for line in [
        "One paper only (AlphaFold 2, a long Nature paper with two supplements). Other papers can be more or less stable.",
        "The deployed system generates with a temperature of 0.1, so some variation between runs is built in and the numbers apply to that setting.",
        "The service runs on shared public GPUs through AI4EOSC, so load and model updates on the host can change answers and times between days.",
        "At most 2 runs were active at once because the service fails above that. It appeared to work on one run at a time, so the call time of the second run of a pair includes a wait, and the run times describe a quiet service with 2 runs in flight at most.",
        "The results describe the deployed final system reached through the official Registry hookup. They say nothing about other models or about the first development prototype.",
        "Edit distance and ROUGE-L measure text overlap. They do not say whether a changed answer is more or less correct. That needs the judged comparison with the human entry.",
        "The abstention measure looks for the standard phrase. A model that says the same thing in other words would not be counted.",
        "Labelled sub-answers are matched by their label path, so a renamed label counts as a different sub-answer.",
    ]:
        sections_text.append(f"- {line}")
    sections_text.append("\n## Files\n")
    for line in [
        f"`{OUT_REL}/run_XX.json` the parsed fields of each successful run (flat keys such as dataset/provenance, 8 publication keys included)",
        f"`{OUT_REL}/run_log.json` times, calls and outcome of every run",
        f"`{OUT_REL}/per_field.csv` one row per DOME field",
        f"`{OUT_REL}/pairwise.csv` every pair of runs for every field",
        f"`{OUT_REL}/run1_vs_existing.csv` run 1 against the earlier output",
        f"`{OUT_REL}/numbers_rerun.tsv` every number above with its source",
        f"`{SCRIPT}` makes all of these; `Revision_2026/rerun/official_copilot_runs.py` makes the runs",
    ]:
        sections_text.append(f"- {line}")
    summary = "\n".join(sections_text) + "\n"
    style_check(summary, "summary.md")
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    nums.write(out_dir / "numbers_rerun.tsv")
    style_check((out_dir / "numbers_rerun.tsv").read_text(encoding="utf-8"), "numbers_rerun.tsv")
    print(f"Wrote summary.md, per_field.csv, pairwise.csv, run1_vs_existing.csv and numbers_rerun.tsv in {out_dir}")
    print(f"runs={n} identical_fields={n_ident} edit_distance_mean={mean(ed_all):.3f} rouge_l_mean={mean(rl_all):.3f}")


if __name__ == "__main__":
    main()
