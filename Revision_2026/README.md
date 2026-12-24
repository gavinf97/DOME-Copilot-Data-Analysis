# Revision 2026

Scripts and results for the 2026 revision of the DOME Copilot manuscript. Everything here runs from this folder
(`Revision_2026/`). Results are committed in `results/`. The folders `raw/`, `cache/` and `archive/` stay on the local
machine and are never committed.

## Names used in the files

The files and folders use short version labels. The paper uses plain names.

| In the files | In the paper |
|---|---|
| v0 | first development prototype |
| v2 | final system |

The human comparison of 30 papers used the first development prototype (`results/human_copilot_version.md`). The
judges compare both versions with the human Registry entries.

## Related code and data

- The official DOME Registry: https://registry.dome-ml.org, code at https://github.com/BioComputingUP/dome-registry
- The DOME Copilot code by IFCA: https://github.com/IFCA-Advanced-Computing/dome-copilot

## What each part needs

| Part | Folder | Key file | Paid |
|---|---|---|---|
| Free re-analyses | `stats/` | none | no |
| Ten repeated runs on one paper | `rerun/official_copilot_runs.py` | `~/.config/dome/gradio-official.json` | no |
| Drafts of 22 December 2026 (24 papers) | `rerun/gate_off_runs.py` | `~/.config/dome/ai4eosc.key` | no |
| Three LLM judges | `judges/` | `~/.config/dome/openrouter-bench.key`, `~/.config/dome/deepseek.key` | yes |
| Figures | `figures/` | none | no |

Key files sit outside every repository and are read by path. `judges/spend.py` also takes the paths from the
variables `OPENROUTER_API_KEY_FILE` and `DEEPSEEK_API_KEY_FILE`. No script prints a key or writes one to any output.

Python 3 with numpy, scipy, pandas and statsmodels runs the analyses. `stats/human30.py` also needs Rscript with the
ordinal package (installed in `raw/Rlib`), and the text cache needs the `pdftotext` command.

## How to rerun

### Free re-analyses (`stats/`)

Run in this order. Each script names its input and output at the top.

    python3 stats/textcache.py              # pdftotext cache in raw/text (slow, once)
    python3 stats/textcache_summary.py
    python3 stats/human30.py                # all 30 papers as originally rated
    python3 stats/human30.py --exclude PMC2752621,PMC3967921 --tag human28
    python3 rerate/merge_rerate.py          # corrected 30-paper file (after the re-rating, see below)
    python3 stats/human30.py --source corrected --tag human30_corrected   # main manual-review analysis
    python3 stats/check_human_side.py
    python3 stats/human_copilot_version.py
    python3 stats/corpus_ids.py
    python3 stats/v0v2.py                   # all 222 papers (Supplementary Section E.3 and Table 17)
    python3 stats/urls.py
    python3 stats/urls_handcheck.py
    python3 stats/urls_222.py               # links of the 222 papers and of the 192 held-out papers (Section E.4)
    python3 stats/similarity.py lexical     # then: stats/similarity.py bertscore, stats/similarity_summary.py (Section D)
    python3 stats/judge_calls.py            # judge calls and cost by stage (Section C.1 and Table 8)
    python3 stats/extraction.py             # Europe PMC XML, cached in raw/epmc after the first run
    python3 stats/supplements.py
    python3 stats/observatory_curation.py
    python3 stats/numbers_free.py           # results/numbers_free.tsv

`results/free_analyses_check.md` compares these results with the first run of the same analyses.

### Repeated runs on one paper (`rerun/`)

    python3 rerun/official_copilot_runs.py  # 10 runs on the AlphaFold 2 paper through the official Registry hookup
    python3 rerun/analyse_runs.py           # results/rerun/summary.md and numbers_rerun.tsv

### Drafts of 22 December 2026 (`rerun/gate_off_runs.py`)

The final drafts of the 222 Registry papers are 198 drafts of 2 March 2026 and 24 of 22 December 2026, made with the same
IFCA code and the same models (`use_pre=False`). `stats/common.py` `final_drafts()` puts them together, and
`results/gate_off/README.md` gives the commit and the settings.

### Text similarity (`stats/similarity.py`)

BLEU, ROUGE-L, METEOR and BERTScore between each final draft and the human entry of the same paper, matched by PMCID
(Supplementary Section D). `stats/similarity_summary.py` makes the means, the quartiles and `results/similarity/similarity.md`.
These files replace `Benchmarking_V2/Benchmarking_V0_Deprecated/v2/copilot_vs_registry_text_metrics2_new.csv`, in which many
drafts were compared with the entry of another paper.

### Three LLM judges (`judges/`)

The judges cost money. Before every call `judges/spend.py` checks a STOP file, a hard stop, stage caps, judge caps and
call caps, and every 25 calls it compares the real key usage with the ledger. See `results/judges/README.md`.

    python3 judges/run.py pilot             # then stage1, stage2 and rerun
    python3 judges/analyse.py               # tables, numbers_judges.tsv and README.md in results/judges

### Numbers for the paper

    python3 stats/numbers_all.py            # numbers.tsv from the three number tables
    python3 stats/check_numbers.py          # lists the paper's number tokens that it cannot trace to numbers.tsv

`numbers.tsv` has one row per number with its key, value, script and result file. Rebuild it whenever
`results/numbers_free.tsv`, `results/judges/numbers_judges.tsv` or `results/rerun/numbers_rerun.tsv` changes.
`check_numbers.py` reads the number tokens of the paper build and for now only lists them; `--strict` makes it fail.
`results/paper_number_trace.tsv` is the trace written by the paper build: every number in the submitted text, its value and the result key or derivation it comes from.

### Figures (`figures/`)

Each script draws one figure in the shared style of `figures/dome_style.py`, which also checks the wording of every
figure. A local file `figures/.lint_names.txt`, which is not committed, can list further names that must not appear.

## Re-rating of two papers (`rerate/`)

In the 30-paper review the human text shown for PMC2752621 and PMC3967921 belonged to other papers
(`stats/check_human_side.py`); their DOME Copilot answers were right. The curator rated all 21 DOME fields of both
papers again on 22 December 2026 against their own Registry entries, with the same Copilot answers and PDFs.

    python3 -I rerate/setup_rerate.py       # corrected source folders in raw/rerate_source (git-ignored)
    python3 -I rerate/rerate_app.py         # the rating window, a copy of the original app; saves rerate/rerate_results.tsv
    python3 -I rerate/merge_rerate.py       # rerate/evaluation_results_30_corrected.tsv

The original `evaluation_results.tsv` is never changed. The main manual-review analysis (`results/human30_corrected`)
and the agreement of the judges with the curator (`judges/analyse.py`) use the corrected file; `human28` and `human30`
are kept as sensitivity analyses.
