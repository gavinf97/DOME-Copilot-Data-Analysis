# Final-system drafts of 22 December 2026

The final system's drafts for 24 of the 222 DOME Registry papers, one JSON file per paper. With the 198 drafts of 2 March 2026 (`Copilot_Processed_Datasets_JSON/Copilot_222_v2_Processed_2026-03-02`) they are the final drafts of all 222 papers; `stats/common.py` `final_drafts()` puts them together. They replace the files of these 24 papers in the March folder.

## How the drafts were made

- **Code:** the IFCA DOME Copilot, github.com/IFCA-Advanced-Computing/dome-copilot, commit e157c7b. Its prompts (`etc/v2`) and its inference logic are the same as in commit b81681d, the code in use on 2 March 2026. The later commit only names the models in full, because AI4EOSC no longer serves the old short names.
- **Models:** Mistral Small 3.1 24B Instruct (AI4EOSC/mistralai/Mistral-Small-3.1-24B-Instruct-2503) and Qwen3-Embedding-4B (AI4EOSC/Qwen/Qwen3-Embedding-4B), both on vllm.cloud.ai4eosc.eu.
- **Settings:** the code defaults (temperature 0.1, 5 retrieved chunks, context window 25,000 tokens, the default PDF reader, no post-processing) and `use_pre=False`.
- **Input:** all PDFs of the paper (the main article first, then the supplements), and no DOI, as in the bulk run of 2 March.
- **Libraries:** llama-index-core 0.14.4, as pinned by the IFCA code.
- **PDF reader:** pypdf 6.21.4 with its size caps raised, so that no PDF is skipped.

Script: `rerun/gate_off_runs.py`. Run log: `runs.csv` (one row per paper; `attempts` 2 means the first attempt failed and the retry succeeded).

## Check against the March outputs

Two papers with a March draft (PMC10316696, PMC10603766) were run again with the same script. Their drafts are in `controls/`, and `controls.md` compares them with the March drafts on the 21 DOME fields (`rerun/gate_off_compare.py`): mean normalised edit distance 0.336, mean ROUGE-L F1 0.694. Ten runs of the official Copilot on the AlphaFold 2 paper differ from each other by 0.319 and 0.717, so the drafts of the two dates differ about as much as two runs of the same system do.
