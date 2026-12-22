# Final-system drafts for the Registry papers the relevance gate refused

The final system asks the model, before it drafts anything, whether a paper contains AI or machine learning methods. If the reply is exactly "False", every field gets the text "Not a relevant AI or machine learning publication". In the final-system outputs of 2 March 2026 (`Copilot_Processed_Datasets_JSON/Copilot_222_v2_Processed_2026-03-02`), this happened to 24 of the 222 DOME Registry papers. All 24 are machine learning papers with a Registry entry, so these are false rejections, and they are reported as such (`results/gate.md`).

To compare the final system with the human entries on all 222 papers, the drafts for these 24 papers were made again with the gate switched off. Nothing else changed.

## How the drafts were made

- **Code:** the IFCA DOME Copilot, github.com/IFCA-Advanced-Computing/dome-copilot, commit e157c7b. Its prompts (`etc/v2`) and its inference logic are the same as in commit b81681d, the code in use on 2 March 2026. The later commit only names the models in full, because AI4EOSC no longer serves the old short names.
- **Models:** Mistral Small 3.1 24B Instruct (AI4EOSC/mistralai/Mistral-Small-3.1-24B-Instruct-2503) and Qwen3-Embedding-4B (AI4EOSC/Qwen/Qwen3-Embedding-4B), both on vllm.cloud.ai4eosc.eu.
- **Settings:** the code defaults:
  - temperature 0.1
  - 5 retrieved chunks
  - context window 25,000 tokens
  - the default PDF reader (no Docling)
  - no post-processing
- **Input:** as in the IFCA bulk script that made the March outputs:
  - all PDFs of the paper (the main article first, then the supplements)
  - no DOI, so the PMID, PMCID and DOI fields say "Please, provide the ... manually."
- **The one change:** `use_pre=False`, the code's own switch for the relevance gate.
- **Libraries:** llama-index-core 0.14.4, as pinned by the IFCA code. The full list is kept with the raw files.

Script: `rerun/gate_off_runs.py`. Run log: `runs.csv` (one row per paper; `attempts` 2 means the first attempt failed and the retry succeeded).

## Check against the March outputs

Two papers that the final system answered in March (PMC10316696, PMC10603766) were run again with the same script. Their drafts are in `controls/`, and `controls.md` compares them with the March outputs on the 21 DOME fields (`rerun/gate_off_compare.py`):
- mean normalised edit distance 0.336
- mean ROUGE-L F1 0.694

Ten runs of the official Copilot on the AlphaFold 2 paper differ from each other by 0.319 and 0.717, and from the earlier final-system output by 0.372 and 0.672. The gate-off drafts therefore differ from the March outputs about as much as two runs of the same system do.

## Redo of three drafts (22 December 2026, afternoon)

The PDF reader in this environment (pypdf 6.21.4) has a cap of 2,000,000 tokens per content stream and skipped the main PDF of PMC11258913, PMC12056507 and PMC12153353, so their first gate-off drafts were made without the main text. The caps are now raised tenfold (raise_pypdf_caps in rerun/gate_off_runs.py), and the three drafts were made again with the same code, models and inputs; no PDF was skipped. Their 12 judge calls were made again in stage flash_gateoff with the same prompt, judges and settings (0.0884 USD). The first drafts and their verdicts are kept outside the repository. No other gate-off draft lost a file.
