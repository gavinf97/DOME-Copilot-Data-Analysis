"""Repeated final-system runs on the 30 manually reviewed papers, to measure run-to-run variability.

Each run uses the same IFCA code, models and inputs as gate_off_runs.py: commit e157c7b on AI4EOSC,
all PDFs of the paper (main first), no DOI, no post-processing. The relevance gate is still asked,
and its answer is recorded, but the run goes on to answer every field whatever the gate said, so a
refusal never leaves a run without a draft. That gives a second result for free: how often the
gate refuses the same paper across runs.

The work runs in rounds: round r runs each of the 30 papers once, so the data are balanced
whenever the job stops. Jobs are queued round by round, and the next round starts while the last
papers of the round before are still running.

    raw/venv-ifca/bin/python -I rerun/repeat_runs.py --rounds 10 --workers 4
    raw/venv-ifca/bin/python -I rerun/repeat_runs.py --rounds 1 --papers PMC5821114   # smoke test

Live controls, read before each job starts:
  raw/repeat/WORKERS   a number, the most runs in flight (overrides --workers, up to 8)
  raw/repeat/STOP      if present, no new job starts; jobs in flight finish

Outputs: results/repeat/<PMCID>/run_XX.json (flat "section/field": text) and results/repeat/runs.csv.
Runs already on disk are skipped, so the same command resumes. Needs ~/.config/dome/ai4eosc.key.
"""

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_off_runs as g  # noqa: E402  (load_inference, pdfs_of, IFCA_COMMIT)

REV = g.REV
REPO = g.REPO
PAPERS_DIR = REPO / "Human_30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs"
OUT = REV / "results" / "repeat"
RAW = REV / "raw" / "repeat"
MAX_LIMIT = 8
MAX_FAILS_IN_A_ROW = 3
RETRY_WAITS = (60, 180, 600)  # AI4EOSC breaks off streams in bursts of a few minutes; a run gets up to 4 attempts

_local = threading.local()


def thirty_papers():
    return sorted(p.name for p in PAPERS_DIR.iterdir() if p.is_dir() and p.name.startswith("PMC"))


def patch_gate(inference):
    """Record the gate's answer and pass "True" on, so every field is answered."""
    from llama_index.core.query_engine import RetrieverQueryEngine

    gate_text = inference.conf.pre_prompt.render()
    original = RetrieverQueryEngine.query

    def query(self, q, *a, **k):
        text = q if isinstance(q, str) else getattr(q, "query_str", None)
        if text == gate_text:
            answer = str(original(self, q, *a, **k)).strip()
            _local.gate = answer
            return "True"
        return original(self, q, *a, **k)

    RetrieverQueryEngine.query = query


def run_one(inference, pmcid):
    _local.gate = None
    files = g.pdfs_of(pmcid)
    t0 = time.time()
    result = {}
    for key, gen in inference.main(filepaths=files, doi="", use_docling=False, use_pre=True):
        result[key] = "".join(gen)
    return result, time.time() - t0, len(files), _local.gate


def read_limit(default):
    f = RAW / "WORKERS"
    try:
        return max(1, min(MAX_LIMIT, int(f.read_text().strip())))
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--papers", default="thirty", help="'thirty' or a comma list of PMCIDs")
    args = ap.parse_args()
    papers = thirty_papers() if args.papers == "thirty" else args.papers.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    jobs = [(r, p) for r in range(1, args.rounds + 1) for p in papers
            if not (OUT / p / f"run_{r:02d}.json").exists()]
    print(f"{len(papers)} papers x {args.rounds} rounds, {len(jobs)} runs to do", flush=True)
    if not jobs:
        return

    print(f"pypdf caps raised: {len(g.raise_pypdf_caps())}", flush=True)
    import nltk.redos  # NLTK stops a regex after 5 s; under parallel load sentence splitting of a long paper can pass that
    nltk.redos.DEFAULT_TIMEOUT = 120.0
    inference = g.load_inference()
    patch_gate(inference)
    from llama_index.core.utils import globals_helper
    print(f"NLTK stopwords ready: {len(globals_helper.stopwords)}", flush=True)  # fails here, not inside a run

    log = OUT / "runs.csv"
    new = not log.exists()
    fh = open(log, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["pmcid", "run", "ifca_commit", "doi_given", "n_pdfs", "attempts", "seconds",
                    "gate_answer", "status", "error", "workers_limit", "started", "finished"])
        fh.flush()

    cond = threading.Condition()
    state = {"active": 0, "fails_in_a_row": 0, "halt": False}
    lock = threading.Lock()

    def job(r, p):
        with cond:
            while True:
                if state["halt"] or (RAW / "STOP").exists():
                    return
                limit = read_limit(args.workers)
                if state["active"] < limit:
                    state["active"] += 1
                    break
                cond.wait(timeout=15)
        started = time.strftime("%Y-%m-%dT%H:%M:%S")
        res, secs, n, gate, err, att = None, 0.0, 0, None, "", 0
        try:
            for att in range(1, len(RETRY_WAITS) + 2):
                try:
                    res, secs, n, gate = run_one(inference, p)
                    err = ""
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    (RAW / f"{p}_run_{r:02d}.error.txt").write_text(err)
                    if att <= len(RETRY_WAITS):
                        time.sleep(RETRY_WAITS[att - 1])
        finally:
            with cond:
                state["active"] -= 1
                cond.notify_all()
        if res is not None:
            d = OUT / p
            d.mkdir(exist_ok=True)
            tmp = d / f"run_{r:02d}.json.tmp"
            tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2))
            tmp.replace(d / f"run_{r:02d}.json")
        with lock:
            w.writerow([p, r, g.IFCA_COMMIT[:7], False, n, att, round(secs), gate,
                        "ok" if res is not None else "failed", err, read_limit(args.workers),
                        started, time.strftime("%Y-%m-%dT%H:%M:%S")])
            fh.flush()
            state["fails_in_a_row"] = 0 if res is not None else state["fails_in_a_row"] + 1
            if state["fails_in_a_row"] >= MAX_FAILS_IN_A_ROW:
                state["halt"] = True
                print("STOPPING: 3 runs failed in a row", flush=True)
        print(f"round {r} {p}: {'ok' if res is not None else 'FAILED'} in {secs:.0f} s, gate={gate!r}", flush=True)

    with ThreadPoolExecutor(MAX_LIMIT) as ex:
        futs = [ex.submit(job, r, p) for r, p in jobs]
        for f in futs:
            f.result()
    fh.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
