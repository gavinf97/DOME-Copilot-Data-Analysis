"""Final-system drafts for the Registry papers that the relevance gate refused.

The final-system outputs of 2 March 2026 (Copilot_222_v2_Processed_2026-03-02) were made by the
IFCA bulk script: it sent each paper's PDFs, with no DOI, to the IFCA Copilot, which ran
inference.main with its defaults (use_pre=True, use_docling=False, no post-processing).
For 24 of the 222 Registry papers the relevance gate replied "False", so every field holds
"Not a relevant AI or machine learning publication". These papers are all machine learning
papers in the DOME Registry, so they need real drafts.

This script runs the same IFCA code (commit e157c7b, whose prompts and logic equal b81681d, the commit in use on 2 March 2026; it only names the models in full, as AI4EOSC no longer serves the old aliases)
with the same models on AI4EOSC and the same inputs (PDFs only, no DOI). The only change is
use_pre=False, the code's own switch for the relevance gate. Gradio progress bars and the unused
Docling imports are replaced by stand-ins; they do not take part in the computation.

    raw/venv-ifca/bin/python rerun/gate_off_runs.py --papers refused      # the 24
    raw/venv-ifca/bin/python rerun/gate_off_runs.py --papers PMC1,PMC2    # chosen papers

pypdf caps are raised tenfold (raise_pypdf_caps), because pypdf 6.21 otherwise skips some main PDFs.
Needs ~/.config/dome/ai4eosc.key. Outputs: results/gate_off/<PMCID>.json and runs.csv.
Raw logs stay in raw/gate_off/ (git-ignored). Papers already done are skipped.
"""

import argparse
import csv
import json
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REV = HERE.parent
REPO = REV.parent
IFCA = REV / "raw" / "vendor" / "dome-copilot"
IFCA_COMMIT = "e157c7b56b2ef326dd9b3523b270591ba65a3542"  # HEAD; etc/ prompts identical to b81681d (2 Mar); only model names made configurable, since the old aliases are gone
V2_DIR = REPO / "Copilot_Processed_Datasets_JSON" / "Copilot_222_v2_Processed_2026-03-02"
PDF_ROOT = Path.home() / "PhD_Code/dome-copilot-bench/data/DOME_Registry_222_PMCID_PDFs_PMC_Full_Text_and_Supplementary"
OUT = REV / "results" / "gate_off"
RAW = REV / "raw" / "gate_off"
REFUSAL = "Not a relevant AI or machine learning publication"
MAX_WORKERS = 2  # AI4EOSC fails with more than 2 runs at once


def raise_pypdf_caps(factor=10):
    """pypdf 6.21 caps parsing and decompression work per stream. Several main PDFs of the corpus go over
    the parsing cap (2,000,000 tokens per stream), and llama-index then skips the whole file, so the run
    has no main text. The caps guard against hostile files; these are PMC PDFs. Raise them tenfold.
    The March outputs of these papers show the main text was read, so this keeps the runs faithful."""
    import dataclasses
    import importlib
    from pypdf import _configuration as c

    base = c.get_configuration()
    names = [f.name for f in dataclasses.fields(base) if f.name.endswith(
        ("_output_length", "_work_maximum_count", "_work_maximum_length", "_recovery_input_length"))]
    cfg = dataclasses.replace(base, **{n: getattr(base, n) * factor for n in names})
    for m in ["pypdf._configuration", "pypdf.xmp", "pypdf.filters", "pypdf._doc_common", "pypdf._page",
              "pypdf.generic._data_structures", "pypdf.generic._image_xobject"]:
        mod = importlib.import_module(m)
        if hasattr(mod, "get_configuration"):
            mod.get_configuration = lambda: cfg  # noqa: E731
    return names


def install_stand_ins():
    """Gradio UI helpers and Docling imports, which inference.main does not use here."""
    gr = types.ModuleType("gradio")

    class Progress:
        def __call__(self, *a, **k):
            return None

    class Error(Exception):
        pass

    gr.Progress, gr.Error = Progress, Error
    gr.__getattr__ = lambda attr: mock.MagicMock(name=attr)  # the package __init__ also builds the UI
    sys.modules["gradio"] = gr
    for name in [
        "docling", "docling.datamodel", "docling.datamodel.base_models",
        "docling.datamodel.pipeline_options", "docling.document_converter",
        "llama_index.readers.docling", "llama_index.node_parser",
        "llama_index.node_parser.docling",
    ]:
        try:
            __import__(name)
            continue
        except ImportError:
            pass
        m = types.ModuleType(name)
        m.__getattr__ = lambda attr: mock.MagicMock(name=attr)  # noqa: E731
        sys.modules[name] = m


def load_inference():
    os.environ["OPENAI_API_KEY"] = (Path.home() / ".config/dome/ai4eosc.key").read_text().strip()
    os.environ.setdefault("GRADIO_PASSWORD", "unused")
    install_stand_ins()
    sys.path.insert(0, str(IFCA))
    from dome_copilot import inference  # noqa: E402
    return inference


def refused_papers():
    out = []
    for p in sorted(V2_DIR.glob("PMC*.json")):
        d = json.loads(p.read_text())
        if all(v == REFUSAL for v in d.values()):
            out.append(p.stem)
    return out


def pdfs_of(pmcid):
    folder = PDF_ROOT / pmcid
    main = sorted(folder.glob("*_main.pdf"))
    rest = sorted(p for p in folder.glob("*.pdf") if p not in main)
    return [str(p) for p in main + rest]


def run_one(inference, pmcid):
    files = pdfs_of(pmcid)
    t0 = time.time()
    result = {}
    for key, gen in inference.main(filepaths=files, doi="", use_docling=False, use_pre=False):
        result[key] = "".join(gen)
    secs = time.time() - t0
    return result, secs, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", required=True, help="'refused' or a comma list of PMCIDs")
    args = ap.parse_args()
    papers = refused_papers() if args.papers == "refused" else args.papers.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [p for p in papers if not (OUT / f"{p}.json").exists()]
    print(f"{len(papers)} papers, {len(todo)} to run", flush=True)
    print(f"pypdf caps raised: {len(raise_pypdf_caps())}", flush=True)
    inference = load_inference()
    log = OUT / "runs.csv"
    new = not log.exists()

    def task(p):
        for attempt in (1, 2):
            try:
                res, secs, n = run_one(inference, p)
                return p, attempt, res, secs, n, ""
            except Exception as e:  # one retry, then record the failure
                err = f"{type(e).__name__}: {str(e)[:200]}"
                (RAW / f"{p}.error.txt").write_text(err)
                if attempt == 2:
                    return p, attempt, None, 0.0, 0, err
                time.sleep(30)

    with open(log, "a", newline="") as fh, ThreadPoolExecutor(MAX_WORKERS) as ex:
        w = csv.writer(fh)
        if new:
            w.writerow(["pmcid", "ifca_commit", "use_pre", "doi_given", "n_pdfs", "attempts", "seconds", "status", "error", "finished"])
        for fut in as_completed([ex.submit(task, p) for p in todo]):
            p, att, res, secs, n, err = fut.result()
            if res is not None:
                (OUT / f"{p}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
            w.writerow([p, IFCA_COMMIT[:7], False, False, n, att, round(secs), "ok" if res else "failed", err,
                        time.strftime("%Y-%m-%dT%H:%M:%S")])
            fh.flush()
            print(f"{p}: {'ok' if res else 'FAILED'} in {secs:.0f} s", flush=True)


if __name__ == "__main__":
    main()
