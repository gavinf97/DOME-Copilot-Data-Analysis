#!/usr/bin/env python3
"""Run the official DOME Registry hookup to the Copilot several times on one paper.

The official Registry (BioComputingUP/dome-registry, file
dome-registry-ws/src/dome-copilot/dome-copilot.service.ts) connects to a Gradio
service with a user name and password, sends the article PDF first and any
supplementary PDFs after it together with the DOI, calls the endpoint
/generate_dome and maps the returned strings, in a fixed order, onto the DOME
fields. This script does the same calls with the Python Gradio client and copies
the field mapping of that file (the positional mapping, the bullet conversion of
the tags and the looser fallback search for JSON in the output).

Settings (url, username, password) are read from ~/.config/dome/gradio-official.json
(mode 600, outside every repository). They are never printed or written anywhere.

Layout of the output
  Revision_2026/raw/rerun/raw_XX.json      raw reply of the service (git-ignored)
  Revision_2026/results/rerun/run_XX.json  flat keys "section/field": text (committed)
  Revision_2026/results/rerun/run_log.json one record per run: times, attempts, success

Rules built in
  at most 2 runs in flight (the service fails above 2),
  run 1 alone first as a smoke test, then the rest two at a time,
  one retry per failed run,
  stop when more than 3 attempts fail in a row.

Usage
  python official_copilot_runs.py            # 10 runs
  python official_copilot_runs.py --n 3      # fewer runs
  python official_copilot_runs.py --only 4   # one run number (for a repeat)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from gradio_client import Client, handle_file

HERE = Path(__file__).resolve().parent
REV = HERE.parent
REPO = REV.parent
RAW_DIR = REV / "raw" / "rerun"
RES_DIR = REV / "results" / "rerun"
CONFIG = Path.home() / ".config" / "dome" / "gradio-official.json"

PAPER_DIR = (
    REPO
    / "AlphaFold2_Copilot_v2_vs_Human_Evaluation"
    / "30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs"
    / "PMC8371605"
)
MAIN_PDF = "PMC8371605_main.pdf"
DOI = "10.1038/s41586-021-03819-2"

MAX_WORKERS = 2          # the service crashes when more than 2 runs are active
MAX_FAILS_IN_A_ROW = 3   # stop and report rather than hammer a service that is down
ATTEMPT_TIMEOUT_S = 1500

# Copied from dome-copilot.service.ts (COPILOT_OUTPUT_ORDER and DOME_FIELDS)
COPILOT_OUTPUT_ORDER = [
    ("publication", "title"), ("publication", "authors"), ("publication", "journal"), ("publication", "year"),
    ("publication", "pmid"), ("publication", "pmcid"), ("publication", "doi"), ("publication", "tags"),
    ("dataset", "provenance"), ("dataset", "splits"), ("dataset", "redundancy"), ("dataset", "availability"),
    ("optimization", "algorithm"), ("optimization", "meta"), ("optimization", "encoding"), ("optimization", "parameters"),
    ("optimization", "features"), ("optimization", "fitting"), ("optimization", "regularization"), ("optimization", "config"),
    ("model", "interpretability"), ("model", "output"), ("model", "duration"), ("model", "availability"),
    ("evaluation", "method"), ("evaluation", "measure"), ("evaluation", "comparison"), ("evaluation", "confidence"),
    ("evaluation", "availability"),
]
DOME_FIELDS = {
    "publication": ["title", "authors", "journal", "year", "doi", "pmid", "pmcid", "tags"],
    "dataset": ["provenance", "splits", "redundancy", "availability"],
    "optimization": ["algorithm", "meta", "encoding", "parameters", "features", "fitting", "regularization", "config"],
    "model": ["interpretability", "output", "duration", "availability"],
    "evaluation": ["method", "measure", "comparison", "confidence", "availability"],
}
N_OUTPUTS = len(COPILOT_OUTPUT_ORDER)  # 29 strings; the service adds a JSON file as number 30


# ---------------------------------------------------------------------------
# Field mapping, a line by line copy of toDomeDraft in dome-copilot.service.ts
# ---------------------------------------------------------------------------

def to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return ", ".join(t for t in (to_text(v) for v in value) if t)
    if isinstance(value, dict):
        for key in ("value", "answer", "text", "content"):
            if key in value:
                return to_text(value[key])
        return json.dumps(value)
    return ""


def bullets_to_list(text: str) -> str:
    parts = re.split(r"\r?\n|,", text)
    cleaned = []
    for line in parts:
        line = re.sub(r"^\s*[-*\u2022]\s*", "", line)
        line = line.replace("**", "").strip()
        if line:
            cleaned.append(line)
    return ", ".join(cleaned)


def parse_json(text: str):
    trimmed = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    trimmed = re.sub(r"\s*```$", "", trimmed)
    if not re.match(r"^[\[{]", trimmed):
        return None
    try:
        return json.loads(trimmed)
    except Exception:
        return None


def candidates(value, depth: int = 0):
    if depth > 4 or value is None:
        return
    if isinstance(value, str):
        parsed = parse_json(value)
        if parsed is not None:
            yield from candidates(parsed, depth + 1)
        return
    if isinstance(value, list):
        for item in value:
            yield from candidates(item, depth + 1)
        return
    if isinstance(value, dict):
        yield value
        for key in ("value", "data", "dome", "result", "output", "annotation"):
            if key in value:
                yield from candidates(value[key], depth + 1)


def index_keys(obj: dict) -> dict:
    return {re.sub(r"\s+", "_", str(k).strip().lower()): v for k, v in obj.items()}


def first_present(*values):
    """JavaScript nullish chain: first value that is not None."""
    for v in values:
        if v is not None:
            return v
    return None


def to_dome_draft(raw, doi: str):
    review = {s: {f: "" for f in fields} for s, fields in DOME_FIELDS.items()}
    filled = 0

    outputs = list(raw) if isinstance(raw, (list, tuple)) else []
    if len(outputs) >= N_OUTPUTS and all(v is None or isinstance(v, str) for v in outputs[:N_OUTPUTS]):
        for i, (section, field) in enumerate(COPILOT_OUTPUT_ORDER):
            text = to_text(outputs[i])
            if field == "tags":
                text = bullets_to_list(text)
            if text:
                review[section][field] = text
                filled += 1

    for candidate in candidates(raw):
        index = index_keys(candidate)
        for section, fields in DOME_FIELDS.items():
            nested = index.get(section)
            nested_index = index_keys(nested) if isinstance(nested, dict) else None
            for field in fields:
                if review[section][field]:
                    continue
                value = first_present(
                    nested_index.get(field) if nested_index is not None else None,
                    index.get(f"{section}.{field}"),
                    index.get(f"{section}/{field}"),
                    index.get(f"{section}_{field}"),
                    index.get(f"{section}:{field}"),
                )
                text = to_text(value)
                if text:
                    review[section][field] = text
                    filled += 1

    if not review["publication"]["doi"] and doi:
        review["publication"]["doi"] = doi
    return review, filled


def flat_fields(review) -> dict:
    """Flat keys 'section/field' in the order of the Copilot output, as in the existing Copilot JSON files."""
    return {f"{s}/{f}": review[s][f] for s, f in COPILOT_OUTPUT_ORDER}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def load_settings() -> dict:
    if not CONFIG.exists():
        sys.exit(f"Settings file missing: {CONFIG}")
    mode = CONFIG.stat().st_mode & 0o777
    if mode & 0o077:
        sys.exit(f"Settings file {CONFIG} must be mode 600, found {oct(mode)}")
    cfg = json.loads(CONFIG.read_text())
    for key in ("url", "username", "password"):
        if not cfg.get(key):
            sys.exit(f"Settings file lacks '{key}'")
    return cfg


class Redactor:
    def __init__(self, cfg: dict):
        host = httpx.URL(cfg["url"]).host
        self.secrets = [cfg["username"], cfg["password"], cfg["url"].rstrip("/"), host]

    def __call__(self, text: str) -> str:
        for s in self.secrets:
            if s:
                text = text.replace(s, "<hidden>")
        return text


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def input_files(paper_dir: Path) -> list[Path]:
    """What a Registry user uploads: the article PDF first, then the supplementary PDFs."""
    main = paper_dir / MAIN_PDF
    if not main.exists():
        sys.exit(f"Main PDF missing: {main}")
    supplements = sorted(p for p in paper_dir.glob("*.pdf") if p.name != MAIN_PDF)
    return [main] + supplements


class State:
    def __init__(self, cfg, redact, files, doi, timeout):
        self.cfg = cfg
        self.redact = redact
        self.files = files
        self.doi = doi
        self.timeout = timeout
        self.lock = threading.Lock()
        self.fails_in_a_row = 0
        self.abort = threading.Event()
        self.log_path = RES_DIR / "run_log.json"
        self.log = {}
        if self.log_path.exists():
            for rec in json.loads(self.log_path.read_text()).get("runs", []):
                self.log[rec["run"]] = rec

    def save_log(self):
        with self.lock:
            runs = [self.log[k] for k in sorted(self.log)]
            atomic_write_json(self.log_path, {
                "paper": "PMC8371605",
                "doi": self.doi,
                "input_files": [p.name for p in self.files],
                "max_parallel_runs": MAX_WORKERS,
                "runs": runs,
            })

    def note_attempt(self, ok: bool) -> bool:
        """Count consecutive failed attempts; return True when the run should stop."""
        with self.lock:
            if ok:
                self.fails_in_a_row = 0
            else:
                self.fails_in_a_row += 1
                if self.fails_in_a_row > MAX_FAILS_IN_A_ROW:
                    self.abort.set()
            return self.abort.is_set()


def one_attempt(state: State, run: int, attempt: int) -> dict:
    """One call to /generate_dome. Returns a record; never raises."""
    rec = {"attempt": attempt, "start": None, "end": None, "seconds": None, "success": False, "error": None}
    started_wall = dt.datetime.now(dt.timezone.utc)
    t0 = time.monotonic()
    rec["start"] = started_wall.isoformat(timespec="seconds")
    client = None
    job = None
    dl_dir = RAW_DIR / f"downloads_{run:02d}_{attempt}"
    try:
        dl_dir.mkdir(parents=True, exist_ok=True)
        client = Client(
            state.cfg["url"],
            auth=(state.cfg["username"], state.cfg["password"]),
            verbose=False,
            download_files=str(dl_dir),
            httpx_kwargs={"timeout": httpx.Timeout(connect=30.0, read=None, write=600.0, pool=None)},
        )
        files = [handle_file(str(p)) for p in state.files]
        job = client.submit(files, state.doi, api_name="/generate_dome")
        result = job.result(timeout=state.timeout)
        outputs = list(result) if isinstance(result, (list, tuple)) else [result]
        t1 = time.monotonic()
        rec["end"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        rec["seconds"] = round(t1 - t0, 1)

        # The 30th output is the JSON file the service also offers for download
        download_json = None
        if len(outputs) > N_OUTPUTS:
            extra = outputs[N_OUTPUTS]
            path = extra if isinstance(extra, str) else (extra or {}).get("path") if isinstance(extra, dict) else None
            if path and os.path.exists(path):
                try:
                    download_json = json.loads(Path(path).read_text(encoding="utf-8"))
                except Exception:
                    download_json = Path(path).read_text(encoding="utf-8", errors="replace")
        strings = outputs[:N_OUTPUTS]
        review, filled = to_dome_draft(outputs, state.doi)
        dome_filled = sum(1 for s, f in COPILOT_OUTPUT_ORDER if s != "publication" and review[s][f])
        rec.update({
            "n_outputs": len(outputs),
            "filled_all": filled,
            "filled_dome21": dome_filled,
        })
        rec["success"] = len(outputs) >= N_OUTPUTS and dome_filled > 0
        if not rec["success"]:
            rec["error"] = f"reply had {len(outputs)} outputs and {dome_filled} filled DOME fields"
        rec["_payload"] = {
            "outputs": strings,
            "download_json": download_json,
            "flat": flat_fields(review),
        }
    except Exception as exc:  # noqa: BLE001
        rec["end"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        rec["seconds"] = round(time.monotonic() - t0, 1)
        rec["error"] = state.redact(f"{type(exc).__name__}: {exc}")[:400]
        if job is not None:
            try:
                job.cancel()
            except Exception:
                pass
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        # remove the downloaded copy of the JSON file, its content is kept in the raw file
        try:
            for f in dl_dir.rglob("*"):
                if f.is_file():
                    f.unlink()
            for d in sorted([p for p in dl_dir.rglob("*") if p.is_dir()], reverse=True):
                d.rmdir()
            dl_dir.rmdir()
        except Exception:
            pass
    return rec


def do_run(state: State, run: int) -> dict:
    """One run with one retry. Writes raw, result and log files."""
    run_rec = {"run": run, "attempts": [], "success": False}
    wall0 = dt.datetime.now(dt.timezone.utc)
    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        if state.abort.is_set():
            run_rec["attempts"].append({"attempt": attempt, "skipped": "stopped after repeated failures"})
            break
        print(f"[run {run:02d}] attempt {attempt} started {dt.datetime.now().strftime('%H:%M:%S')}", flush=True)
        rec = one_attempt(state, run, attempt)
        payload = rec.pop("_payload", None)
        run_rec["attempts"].append(rec)
        stop = state.note_attempt(rec["success"])
        if rec["success"]:
            run_rec["success"] = True
            run_rec["start"] = rec["start"]
            run_rec["end"] = rec["end"]
            run_rec["seconds"] = rec["seconds"]
            run_rec["n_outputs"] = rec["n_outputs"]
            run_rec["filled_dome21"] = rec["filled_dome21"]
            raw_doc = {
                "run": run,
                "attempt": attempt,
                "start": rec["start"],
                "end": rec["end"],
                "seconds": rec["seconds"],
                "doi_sent": state.doi,
                "files_sent": [p.name for p in state.files],
                "outputs": payload["outputs"],
                "download_json": payload["download_json"],
            }
            atomic_write_json(RAW_DIR / f"raw_{run:02d}.json", raw_doc)
            atomic_write_json(RES_DIR / f"run_{run:02d}.json", payload["flat"])
            print(f"[run {run:02d}] attempt {attempt} ok in {rec['seconds']} s, "
                  f"{rec['filled_dome21']} of 21 DOME fields filled", flush=True)
            break
        print(f"[run {run:02d}] attempt {attempt} FAILED after {rec['seconds']} s: {rec['error']}", flush=True)
        if stop:
            break
        if attempt < max_attempts:
            time.sleep(20)
    run_rec["retries"] = max(0, len([a for a in run_rec["attempts"] if "skipped" not in a]) - 1)
    run_rec["wall_seconds"] = round((dt.datetime.now(dt.timezone.utc) - wall0).total_seconds(), 1)
    with state.lock:
        state.log[run] = run_rec
    state.save_log()
    return run_rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="number of runs (default 10)")
    ap.add_argument("--only", type=int, nargs="*", help="run only these run numbers")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"parallel runs, capped at {MAX_WORKERS}")
    ap.add_argument("--timeout", type=int, default=ATTEMPT_TIMEOUT_S, help="seconds allowed for one attempt")
    ap.add_argument("--force", action="store_true", help="repeat runs that already succeeded")
    ap.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    ap.add_argument("--doi", default=DOI)
    args = ap.parse_args()

    workers = max(1, min(args.workers, MAX_WORKERS))
    cfg = load_settings()
    files = input_files(args.paper_dir)
    print("Input files, in the order sent:", ", ".join(p.name for p in files), flush=True)
    print(f"DOI sent: {args.doi}; at most {workers} runs at once", flush=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    state = State(cfg, Redactor(cfg), files, args.doi, args.timeout)

    wanted = args.only if args.only else list(range(1, args.n + 1))
    todo = [r for r in wanted if args.force or not state.log.get(r, {}).get("success")]
    if not todo:
        print("Nothing to do: all requested runs already succeeded.")
        return 0

    t_all = time.monotonic()
    results = []
    rest = todo
    # The first run goes alone as a smoke test, unless an earlier run has already succeeded
    if not any(r.get("success") for r in state.log.values()):
        results.append(do_run(state, todo[0]))
        if not results[0]["success"]:
            print("Smoke test failed after its retry. Stopping so the service is not hammered.", flush=True)
            return 2
        rest = todo[1:]
    if rest:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(do_run, state, r) for r in rest]
            for fut in futures:
                results.append(fut.result())

    ok = sum(1 for r in results if r["success"])
    print(f"Done: {ok} of {len(results)} runs succeeded in {round((time.monotonic() - t_all) / 60, 1)} minutes.", flush=True)
    if state.abort.is_set():
        print("Stopped early: more than 3 attempts failed in a row.", flush=True)
        return 3
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
