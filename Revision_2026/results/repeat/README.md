# Repeated runs of the final system on the 30 reviewed papers

The final system was run 10 times on each of the 30 papers of the manual review (300 runs), with IFCA dome-copilot at commit e157c7b, Mistral Small 3.1 24B and Qwen3-Embedding-4B on AI4EOSC, all PDFs of each paper (main article first), no DOI and no post-processing, as in the bulk run of 2 March 2026. The relevance check was asked in every run and its answer recorded (gate_answer in runs.csv), but every field was answered whatever it said.

- `<PMCID>/run_XX.json`: the 29 answers of one run, keyed "section/field".
- `runs.csv`: one row per run: attempts, seconds, gate answer, status, start and end. Rows with status "failed" are runs whose attempts all failed; they were run again, and the later row holds the result.
- `summary.md`, `numbers_repeat.tsv`, `per_paper.csv`, `per_field.csv`: results of `rerun/analyse_repeat.py`.

Made by `rerun/repeat_runs.py` (runs in rounds, up to 4 attempts a run, pypdf caps raised so no PDF is skipped). Four early runs in which the PDF reader had skipped a file were set aside before the cap fix and run again.
