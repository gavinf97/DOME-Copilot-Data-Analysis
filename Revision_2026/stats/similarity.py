"""Text similarity between the final system's drafts and the human DOME Registry entries (Supplementary Section D).

Input
    The final-system draft of each of the 222 Registry papers (Copilot_222_v2_Processed_2026-03-02, and results/gate_off
    for the 24 papers drafted on 22 December 2026) and the human entries in DOME_Registry_Human_Reviews_258_20260205.json.
    Each draft is compared with the human entry of the SAME paper, matched by PMCID.
Metrics
    BLEU (corpus BLEU of one pair, 13a tokenizer, no smoothing), ROUGE-L F1 (rouge_score, no stemmer), METEOR (NLTK, alpha 0.9,
    beta 3, gamma 0.5) and BERTScore F1 (bert_score, microsoft/deberta-v3-base, no baseline
    rescaling, texts cut at 2,048 tokens, which only three drafts exceed), the same settings as in
    Benchmarking_V2. A pair counts when both sides have text; the strings pandas reads as missing (None, NA, N/A, nan) count as empty.
Output
    results/similarity/lexical.csv, results/similarity/bertscore.csv (one row per paper and field)
Run
    python stats/similarity.py lexical      (needs nltk with wordnet and punkt, rouge_score)
    python stats/similarity.py bertscore    (needs torch, transformers, bert_score; resumes where it stopped)
    python stats/similarity_summary.py      (means, table, numbers)
"""
import csv, json, math, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RESULTS, dome_fields, final_drafts

OUT = RESULTS / "similarity"
MISSING = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
           "n/a", "nan", "null"}


def pairs():
    """(pmcid, field, draft, human entry) for every pair with text on both sides."""
    human = {}
    for e in json.loads((DATA / "DOME_Registry_Human_Reviews_258_20260205.json").read_text()):
        p = str(e["publication"].get("pmcid") or "").strip()
        if p.startswith("PMC"): human[p] = e
    out = []
    for pmcid, draft in final_drafts().items():
        for f in dome_fields(draft):
            a, b = f.split("/")
            h, d = str((human[pmcid].get(a) or {}).get(b) or ""), str(draft.get(f) or "")
            if h in MISSING or not h.strip() or not d.strip(): continue
            out.append((pmcid, f, d.strip(), h.strip()))
    return out


def tok13a(s):
    s = s.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    for a, b in (("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")): s = s.replace(a, b)
    s = f" {s} "
    for a, b in ((r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 "), (r"([^0-9])([\.,])", r"\1 \2 "), (r"([\.,])([^0-9])", r" \1 \2"), (r"([0-9])(-)", r"\1 \2 ")):
        s = re.sub(a, b, s)
    return s.split()


def bleu(pred, ref):
    p, r = tok13a(pred), tok13a(ref)
    prec = []
    for n in range(1, 5):
        a = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1)); b = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        total = max(len(p) - n + 1, 0)
        prec.append(sum((a & b).values()) / total if total else 0.0)
    if not p or not r or min(prec) <= 0: return 0.0
    ratio = len(p) / len(r)
    return math.exp(sum(math.log(x) for x in prec) / 4) * (1.0 if ratio > 1 else math.exp(1 - 1 / ratio))


def lexical():
    from nltk import word_tokenize
    from nltk.translate.meteor_score import single_meteor_score
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    with (OUT / "lexical.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(["pmcid", "field", "bleu", "rougeL", "meteor"])
        for p, f, d, h in pairs():
            w.writerow([p, f, f"{bleu(d, h):.6f}", f"{scorer.score(h, d)['rougeL'].fmeasure:.6f}", f"{single_meteor_score(word_tokenize(h), word_tokenize(d)):.6f}"])


def bertscore():
    from bert_score import BERTScorer
    path = OUT / "bertscore.csv"
    done = set()
    if path.exists():
        with path.open(newline="") as fh: done = {(r["pmcid"], r["field"]) for r in csv.DictReader(fh)}
    todo = sorted((x for x in pairs() if (x[0], x[1]) not in done), key=lambda x: len(x[2]) + len(x[3]))
    scorer = BERTScorer(model_type="microsoft/deberta-v3-base", lang="en", rescale_with_baseline=False, batch_size=4)
    scorer._tokenizer.model_max_length = 2048  # cuts only three drafts with very long repeated text (29,803 to 45,406 characters); all others fit
    with path.open("a", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if not done: w.writerow(["pmcid", "field", "bertscore"])
        for i in range(0, len(todo), 8):
            part = todo[i:i + 8]
            size = 4 if len(part[-1][2]) + len(part[-1][3]) < 2000 else 1  # long texts one at a time, to keep memory low
            f1 = scorer.score([x[2] for x in part], [x[3] for x in part], batch_size=size)[2].tolist()
            w.writerows([x[0], x[1], f"{v:.6f}"] for x, v in zip(part, f1)); fh.flush()
            print(f"{i + len(part)} of {len(todo)}", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"lexical": lexical, "bertscore": bertscore}[sys.argv[1]]()
