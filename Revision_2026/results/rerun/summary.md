# Run-to-run reproducibility of the official Registry Copilot, one paper

This note reports how much the Copilot built into the official DOME Registry changes its answers when the same input is sent again. The input is the AlphaFold 2 paper (PMC8371605, DOI 10.1038/s41586-021-03819-2), the article PDF first and then the two supplementary PDFs, together with the DOI, which is what a Registry user uploads. Every run goes through the same hookup the official Registry uses: a Gradio client logs in to the Copilot service named in the Registry's production settings, calls the endpoint /generate_dome and maps the 29 returned texts onto the DOME fields in the fixed order of the Registry code. The analysis uses the 21 DOME fields (dataset 4, optimization 8, model 4, evaluation 5). The 8 publication fields are not analysed. Nothing here was judged by a language model. The runs use the deployed final system. The public code of the Copilot (IFCA dome-copilot) is set to Mistral Small 3.1 24B Instruct for the answers and Qwen3-Embedding-4B for retrieval, both served by AI4EOSC; the settings of the deployed service itself were not inspected.

## In short

- 10 of 10 runs succeeded; 0 of 10 calls failed; a call took 8.2 minutes on average (SD 1.8), of which the service itself needed about 4.6 minutes per run.
- 0 of 21 fields have identical text in all 10 runs. Mean pairwise edit distance 0.319, mean pairwise ROUGE-L F1 0.717.
- The phrase not enough information is in all runs for 8 fields, in no run for 10 and in some runs for 3. Of 61 matched sub-answers, 93.4 percent have the same abstention status in every run.
- 92.5 percent of the distinct links and 19.8 percent of the distinct numbers appear in every run.
- Run 1 against the earlier final-system output: mean edit distance 0.372, mean ROUGE-L F1 0.672; the runs differ from each other by 0.319 and 0.717.

## Outcome of the runs

| Run | Calls made | Outcome | Call time (s) | Estimated service time (s) | DOME fields filled (of 21) |
|---|---|---|---|---|---|
| 1 | 1 | ok | 291 | 291 | 21 |
| 2 | 1 | ok | 275 | 275 | 21 |
| 3 | 1 | ok | 538 | 263 | 21 |
| 4 | 1 | ok | 537 | 274 | 21 |
| 5 | 1 | ok | 562 | 288 | 21 |
| 6 | 1 | ok | 564 | 276 | 21 |
| 7 | 1 | ok | 555 | 279 | 21 |
| 8 | 1 | ok | 541 | 262 | 21 |
| 9 | 1 | ok | 524 | 262 | 21 |
| 10 | 1 | ok | 533 | 272 | 21 |

10 of 10 planned runs succeeded. Calls that failed: 0 of 10. Runs that used their one retry: 0. Runs that still failed after the retry: 0. A successful run took 8.2 minutes on average (492 seconds, sample SD 111 seconds, range 275 to 564 seconds). Two runs were active at most at any time, and the whole batch took 46.4 minutes from the first call to the last reply. The service seems to work through the runs one after the other: in 8 of 10 runs the call took more than 30 seconds longer than the time the service spent on the run, which fits a wait behind the other run in flight. Estimated from the times of the replies, the service spent 4.6 minutes per run on average (274 seconds, sample SD 10 seconds), which is 13.1 runs an hour.

## How alike are the runs

Of the 21 DOME fields, 0 have exactly the same text in all 10 runs. After removing markdown marks, line layout and case, 0 are the same. On average a field has 7.2 different texts among the 10 runs. Of the 8 publication fields, 5 are identical in all runs (journal, year, pmid, pmcid, doi).

Two measures are used for each pair of runs and each field. The normalised edit distance is the Levenshtein distance between the two texts divided by the length of the longer text, so 0 means identical and 1 means nothing in common. ROUGE-L F1 is the F1 of the longest common subsequence of word tokens, with the tokens of the rouge_score package (lower case, letters and digits only, no stemming). There are 45 pairs of runs, so 945 comparisons in all. Averaged over the 21 fields, the mean pairwise edit distance is 0.319 (SD over fields 0.197) and the mean pairwise ROUGE-L F1 is 0.717 (SD over fields 0.202). Word overlap with the order ignored (ROUGE-1 F1) is 0.765.

| Section | Fields | Mean edit distance | Mean ROUGE-L F1 | Fields identical in all runs |
|---|---|---|---|---|
| dataset | 4 | 0.348 | 0.687 | 0 |
| optimization | 8 | 0.342 | 0.699 | 0 |
| model | 4 | 0.284 | 0.733 | 0 |
| evaluation | 5 | 0.285 | 0.756 | 0 |


The most stable field is model/availability (edit distance 0.012, ROUGE-L F1 0.999). The least stable is evaluation/comparison (edit distance 0.669, ROUGE-L F1 0.324). The size of the answers is steady: the mean length of a field is 769 characters and the SD of the length across runs is 24.7 percent of the mean on average.

### Every field

| Field | Identical in all runs | Different texts | Edit distance | ROUGE-L F1 | Runs with the phrase | Phrase in all, none or split |
|---|---|---|---|---|---|---|
| dataset/provenance | no | 10 | 0.321 | 0.756 | 9 of 10 | split |
| dataset/splits | no | 9 | 0.608 | 0.428 | 10 of 10 | all |
| dataset/redundancy | no | 10 | 0.428 | 0.582 | 0 of 10 | none |
| dataset/availability | no | 6 | 0.034 | 0.983 | 10 of 10 | all |
| optimization/algorithm | no | 5 | 0.148 | 0.924 | 0 of 10 | none |
| optimization/meta | no | 5 | 0.456 | 0.539 | 0 of 10 | none |
| optimization/encoding | no | 10 | 0.465 | 0.600 | 0 of 10 | none |
| optimization/parameters | no | 5 | 0.196 | 0.800 | 10 of 10 | all |
| optimization/features | no | 3 | 0.136 | 0.893 | 10 of 10 | all |
| optimization/fitting | no | 10 | 0.585 | 0.461 | 0 of 10 | none |
| optimization/regularization | no | 10 | 0.565 | 0.505 | 0 of 10 | none |
| optimization/config | no | 6 | 0.184 | 0.871 | 10 of 10 | all |
| model/interpretability | no | 10 | 0.444 | 0.574 | 0 of 10 | none |
| model/output | no | 9 | 0.401 | 0.584 | 0 of 10 | none |
| model/duration | no | 10 | 0.280 | 0.773 | 1 of 10 | split |
| model/availability | no | 6 | 0.012 | 0.999 | 10 of 10 | all |
| evaluation/method | no | 9 | 0.306 | 0.746 | 0 of 10 | none |
| evaluation/measure | no | 4 | 0.124 | 0.943 | 0 of 10 | none |
| evaluation/comparison | no | 9 | 0.669 | 0.324 | 5 of 10 | split |
| evaluation/confidence | no | 3 | 0.137 | 0.892 | 10 of 10 | all |
| evaluation/availability | no | 2 | 0.190 | 0.877 | 10 of 10 | all |


## Agreement on not enough information

The final system is told to write the sentence "Not enough information is available" where the paper does not give the answer. Counting a field as abstaining when it contains that phrase anywhere, the phrase appears in all 10 runs for 8 fields, in no run for 10 fields and in only some runs for 3 fields. Counting a field as fully abstaining only when every content line carries the phrase, the numbers are 0 fields in all runs, 17 in no run and 4 split. Fields hold several labelled sub-answers, so a finer view is useful. Of 254 labelled sub-answers seen in any run, 61 (24.0 percent) carry the same label path in every run. Among those 61, 32 say not enough information in every run, 25 do so in no run and 4 split. The share with the same abstention status in all runs is 93.4 percent, and Fleiss kappa, with the runs as raters, is 0.957.

## Links and numbers

| Item | Distinct in any run | In every run | In only some runs | In one run only | Share in every run | Mean pairwise Jaccard |
|---|---|---|---|---|---|---|
| Links (URLs) | 40 | 37 | 3 | 1 | 92.5 percent | 0.983 |
| Numbers, all | 116 | 23 | 93 | 32 | 19.8 percent | 0.542 |
| Integers | 93 | 19 | 74 | 16 | 20.4 percent | 0.555 |
| Decimals | 23 | 4 | 19 | 16 | 17.4 percent | 0.414 |
| Numbers with a unit | 32 | 12 | 20 | 3 | 37.5 percent | 0.656 |

Items are counted per field and then added up, so the same number in two fields counts twice. Numbers are the numeric tokens outside links; numbers with a unit are a number followed by a percent sign or a unit word from a fixed list (for example min, h, GB, residues, TPU cores).

## Run 1 against the final-system output already on disk

The comparison file is the final-system output for the same paper from the 222 paper run of March 2026 (Copilot_222_v2_Processed_2026-03-02/PMC8371605.json). A second copy made for the 30 paper evaluation has the same text in 21 of the 21 DOME fields, so both copies come from one earlier run. Run 1 has the same text as it in 4 of 21 fields. Averaged over fields, the edit distance is 0.372, ROUGE-L F1 is 0.672 and ROUGE-1 F1 is 0.723. For reference, the runs differ from each other by an edit distance of 0.319 and the earlier output differs from the 10 new runs by 0.362 on average. In 19 of 21 fields the earlier output is no farther from the new runs than the most unusual new run is from the other new runs.

A second check treats the earlier output as one more draw. For each field the 11 texts (the 10 new runs and the earlier output) are ranked by their mean edit distance to the others, 1 for the text closest to the rest. If the earlier output came from the same system, its mean rank over the 21 fields would be near 6.0. It is 7.2, and it is the farthest text in 2 of 21 fields.

| Field | Edit distance | ROUGE-L F1 | Label overlap | Characters run 1 / earlier | Phrase count run 1 / earlier | Earlier output within the spread of the runs | Rank of the earlier output (1 is closest to the rest) |
|---|---|---|---|---|---|---|---|
| dataset/provenance | 0.323 | 0.757 | 0.517 | 1561 / 1215 | 8 / 6 | yes | 7 of 11 |
| dataset/splits | 0.625 | 0.391 | 0.500 | 1150 / 1273 | 6 / 6 | yes | 10 of 11 |
| dataset/redundancy | 0.503 | 0.502 | 1.000 | 1556 / 1596 | 0 / 0 | yes | 10 of 11 |
| dataset/availability | 0.000 | 1.000 | 1.000 | 989 / 989 | 7 / 7 | yes | 8 of 11 |
| optimization/algorithm | 0.210 | 0.815 | 1.000 | 124 / 157 | 0 / 0 | yes | 8 of 11 |
| optimization/meta | 0.862 | 0.066 | 0.125 | 1256 / 198 | 0 / 0 | yes | 7 of 11 |
| optimization/encoding | 0.400 | 0.706 | 0.167 | 2263 / 2896 | 0 / 0 | yes | 6 of 11 |
| optimization/parameters | 0.000 | 1.000 | 1.000 | 341 / 341 | 1 / 1 | yes | 7 of 11 |
| optimization/features | 0.000 | 1.000 | 1.000 | 104 / 104 | 1 / 1 | yes | 7 of 11 |
| optimization/fitting | 0.554 | 0.404 | 1.000 | 743 / 560 | 0 / 0 | yes | 7 of 11 |
| optimization/regularization | 0.721 | 0.320 | 0.105 | 1470 / 1191 | 0 / 0 | yes | 5 of 11 |
| optimization/config | 0.364 | 0.757 | 1.000 | 316 / 450 | 1 / 1 | yes | 10 of 11 |
| model/interpretability | 0.591 | 0.446 | 1.000 | 794 / 648 | 0 / 0 | no | 11 of 11 |
| model/output | 0.614 | 0.505 | 0.200 | 689 / 272 | 0 / 0 | yes | 8 of 11 |
| model/duration | 0.422 | 0.792 | 0.333 | 355 / 295 | 0 / 0 | no | 11 of 11 |
| model/availability | 0.019 | 0.993 | 0.920 | 2239 / 2199 | 23 / 23 | yes | 6 of 11 |
| evaluation/method | 0.125 | 0.896 | 0.000 | 528 / 506 | 0 / 0 | yes | 6 of 11 |
| evaluation/measure | 0.224 | 0.897 | 1.000 | 121 / 156 | 0 / 0 | yes | 3 of 11 |
| evaluation/comparison | 0.762 | 0.261 | 0.167 | 190 / 614 | 1 / 0 | yes | 3 of 11 |
| evaluation/confidence | 0.490 | 0.609 | 1.000 | 169 / 304 | 1 / 1 | yes | 10 of 11 |
| evaluation/availability | 0.000 | 1.000 | 1.000 | 85 / 85 | 1 / 1 | yes | 1 of 11 |

### Format

| Feature | Run 1 | Earlier output | Mean of 10 runs | Lowest run | Highest run |
|---|---|---|---|---|---|
| fields starting with a bullet | 86 percent | 90 percent | 88 percent | 86 percent | 90 percent |
| fields with bold marks | 71 percent | 71 percent | 68 percent | 62 percent | 71 percent |
| fields with the phrase not enough information | 48 percent | 43 percent | 45 percent | 38 percent | 52 percent |
| fields with nested bullets | 76 percent | 71 percent | 73 percent | 62 percent | 81 percent |
| mean characters per field | 812 | 764 | 769 | 710 | 865 |
| mean labelled sub-answers per field | 6.1 | 5.0 | 5.3 | 4.6 | 6.1 |
| mean phrase count per field | 2.4 | 2.2 | 2.3 | 1.9 | 2.6 |
| mean links per field | 1.9 | 1.8 | 1.9 | 1.8 | 1.9 |


## Limitations

- One paper only (AlphaFold 2, a long Nature paper with two supplements). Other papers can be more or less stable.
- The deployed system generates with a temperature of 0.1, so some variation between runs is built in and the numbers apply to that setting.
- The service runs on shared public GPUs through AI4EOSC, so load and model updates on the host can change answers and times between days.
- At most 2 runs were active at once because the service fails above that. It appeared to work on one run at a time, so the call time of the second run of a pair includes a wait, and the run times describe a quiet service with 2 runs in flight at most.
- The results describe the deployed final system reached through the official Registry hookup. They say nothing about other models or about the first development prototype.
- Edit distance and ROUGE-L measure text overlap. They do not say whether a changed answer is more or less correct. That needs the judged comparison with the human entry.
- The abstention measure looks for the standard phrase. A model that says the same thing in other words would not be counted.
- Labelled sub-answers are matched by their label path, so a renamed label counts as a different sub-answer.

## Files

- `Revision_2026/results/rerun/run_XX.json` the parsed fields of each successful run (flat keys such as dataset/provenance, 8 publication keys included)
- `Revision_2026/results/rerun/run_log.json` times, calls and outcome of every run
- `Revision_2026/results/rerun/per_field.csv` one row per DOME field
- `Revision_2026/results/rerun/pairwise.csv` every pair of runs for every field
- `Revision_2026/results/rerun/run1_vs_existing.csv` run 1 against the earlier output
- `Revision_2026/results/rerun/numbers_rerun.tsv` every number above with its source
- `Revision_2026/rerun/analyse_runs.py` makes all of these; `Revision_2026/rerun/official_copilot_runs.py` makes the runs
