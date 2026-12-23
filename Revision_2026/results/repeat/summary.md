# Run-to-run variability of the final system, 30 reviewed papers

Each of the 30 papers was run 10 times with the final system (IFCA code e157c7b, Mistral Small 3.1 24B and Qwen3-Embedding-4B on AI4EOSC), with all its PDFs, no DOI and no post-processing, as in the bulk run of 2 March 2026. The relevance gate was asked in every run and its answer was recorded, but every field was answered whatever it said. The analysis uses the 21 DOME fields. Corpus figures are means over papers, with 95% bootstrap intervals that resample papers. No language model judged these runs.

## In short

- 300 runs succeeded; 98 of them needed more than one attempt, and 6 runs whose attempts all failed were run again (0 still missing). A run took 6.8 minutes at the median.
- Mean pairwise edit distance 0.238 (95% CI 0.227 to 0.249); mean pairwise ROUGE-L F1 0.790 (0.781 to 0.800).
- Papers range from 0.161 to 0.304 in edit distance (SD between papers 0.031).
- 33 of 630 paper and field pairs have the same text in all 10 runs (71 after removing format).
- The phrase not enough information is in all runs for 299 pairs, in none for 245 and in some for 86; Fleiss kappa 0.902 at field level and 0.956 over 1106 sub-answers found in every run.
- 58.8 percent of distinct links and 29.9 percent of distinct numbers appear in every run of their paper.
- Runs against the March output: edit distance 0.306, against 0.238 between runs on the same papers.
- The relevance gate would have refused 30 of 300 runs; 3 papers at least once and 3 in every run.

## By section

| Section | Fields | Mean edit distance | Mean ROUGE-L F1 | Paper and field pairs identical in all runs |
|---|---|---|---|---|
| dataset | 4 | 0.235 | 0.791 | 4 |
| optimization | 8 | 0.239 | 0.789 | 16 |
| model | 4 | 0.201 | 0.823 | 4 |
| evaluation | 5 | 0.269 | 0.764 | 9 |

The most stable field is evaluation/availability (edit distance 0.045); the least stable is optimization/fitting (0.461).

## Every field

| Field | Edit distance | 95% CI | ROUGE-L F1 | Papers identical in all runs | Papers with the phrase in some runs only |
|---|---|---|---|---|---|
| dataset/provenance | 0.252 | 0.194 to 0.310 | 0.783 | 0 | 9 |
| dataset/splits | 0.279 | 0.221 to 0.337 | 0.759 | 0 | 11 |
| dataset/redundancy | 0.316 | 0.276 to 0.356 | 0.691 | 0 | 5 |
| dataset/availability | 0.093 | 0.050 to 0.141 | 0.929 | 4 | 0 |
| optimization/algorithm | 0.187 | 0.137 to 0.238 | 0.839 | 3 | 1 |
| optimization/meta | 0.144 | 0.081 to 0.213 | 0.891 | 4 | 0 |
| optimization/encoding | 0.301 | 0.244 to 0.357 | 0.744 | 1 | 4 |
| optimization/parameters | 0.310 | 0.256 to 0.362 | 0.706 | 1 | 2 |
| optimization/features | 0.181 | 0.120 to 0.245 | 0.845 | 2 | 4 |
| optimization/fitting | 0.461 | 0.411 to 0.506 | 0.567 | 0 | 7 |
| optimization/regularization | 0.145 | 0.090 to 0.207 | 0.878 | 2 | 3 |
| optimization/config | 0.186 | 0.111 to 0.268 | 0.842 | 3 | 3 |
| model/interpretability | 0.278 | 0.225 to 0.332 | 0.739 | 0 | 4 |
| model/output | 0.375 | 0.327 to 0.422 | 0.643 | 0 | 4 |
| model/duration | 0.084 | 0.048 to 0.128 | 0.948 | 4 | 0 |
| model/availability | 0.068 | 0.042 to 0.099 | 0.963 | 0 | 0 |
| evaluation/method | 0.385 | 0.332 to 0.435 | 0.644 | 0 | 3 |
| evaluation/measure | 0.361 | 0.281 to 0.437 | 0.673 | 1 | 8 |
| evaluation/comparison | 0.317 | 0.265 to 0.367 | 0.718 | 0 | 11 |
| evaluation/confidence | 0.239 | 0.176 to 0.303 | 0.811 | 0 | 7 |
| evaluation/availability | 0.045 | 0.023 to 0.070 | 0.972 | 8 | 0 |

## Every paper

| Paper | Edit distance | ROUGE-L F1 | Fields identical | Links in every run | Numbers in every run | Gate refusals |
|---|---|---|---|---|---|---|
| PMC10716825 | 0.220 | 0.799 | 2 | 1 of 11 | 2 of 8 | 0 of 10 |
| PMC10730818 | 0.234 | 0.802 | 1 | 4 of 5 | 30 of 51 | 10 of 10 |
| PMC10940896 | 0.240 | 0.787 | 2 | 3 of 4 | 20 of 33 | 0 of 10 |
| PMC11258913 | 0.176 | 0.845 | 1 | 3 of 4 | 2 of 6 | 10 of 10 |
| PMC11659980 | 0.261 | 0.776 | 1 | 4 of 5 | 11 of 39 | 10 of 10 |
| PMC11899596 | 0.259 | 0.766 | 1 | 3 of 5 | 3 of 21 | 0 of 10 |
| PMC12366053 | 0.304 | 0.745 | 0 | 6 of 6 | 22 of 49 | 0 of 10 |
| PMC2752621 | 0.214 | 0.815 | 1 | 2 of 2 | 3 of 16 | 0 of 10 |
| PMC3292016 | 0.243 | 0.786 | 0 | 1 of 3 | 15 of 39 | 0 of 10 |
| PMC3967921 | 0.221 | 0.793 | 1 | 2 of 2 | 6 of 12 | 0 of 10 |
| PMC4058174 | 0.242 | 0.791 | 0 | 3 of 3 | 25 of 36 | 0 of 10 |
| PMC4289375 | 0.252 | 0.782 | 1 | 0 of 4 | 21 of 54 | 0 of 10 |
| PMC4315323 | 0.291 | 0.743 | 2 | 0 of 2 | 10 of 174 | 0 of 10 |
| PMC4589233 | 0.238 | 0.781 | 1 | 1 of 1 | 14 of 30 | 0 of 10 |
| PMC4606520 | 0.161 | 0.854 | 2 | 1 of 1 | 6 of 29 | 0 of 10 |
| PMC4894951 | 0.212 | 0.800 | 3 | 0 of 0 | 5 of 15 | 0 of 10 |
| PMC5034704 | 0.201 | 0.820 | 2 | 0 of 0 | 3 of 6 | 0 of 10 |
| PMC5079830 | 0.246 | 0.785 | 0 | 1 of 1 | 7 of 33 | 0 of 10 |
| PMC5650527 | 0.272 | 0.757 | 0 | 0 of 1 | 10 of 17 | 0 of 10 |
| PMC5821114 | 0.215 | 0.825 | 1 | 0 of 0 | 15 of 37 | 0 of 10 |
| PMC5910428 | 0.266 | 0.763 | 2 | 0 of 0 | 11 of 66 | 0 of 10 |
| PMC6436896 | 0.270 | 0.757 | 1 | 2 of 8 | 14 of 147 | 0 of 10 |
| PMC6548586 | 0.241 | 0.779 | 1 | 0 of 1 | 13 of 53 | 0 of 10 |
| PMC6679781 | 0.252 | 0.773 | 0 | 0 of 0 | 8 of 22 | 0 of 10 |
| PMC6851483 | 0.255 | 0.772 | 1 | 0 of 0 | 11 of 72 | 0 of 10 |
| PMC7035778 | 0.222 | 0.808 | 0 | 2 of 2 | 18 of 52 | 0 of 10 |
| PMC7212484 | 0.249 | 0.795 | 0 | 11 of 12 | 38 of 48 | 0 of 10 |
| PMC7692026 | 0.202 | 0.834 | 1 | 0 of 0 | 19 of 59 | 0 of 10 |
| PMC7721480 | 0.247 | 0.780 | 2 | 0 of 2 | 36 of 110 | 0 of 10 |
| PMC8230313 | 0.244 | 0.779 | 3 | 0 of 0 | 9 of 29 | 0 of 10 |

## Relevance gate

The gate answer was recorded in 300 runs and was False in 30. Papers refused in at least one run: 3; in every run: 3. The gate refused 4 of these papers in March (PMC11258913, PMC11659980, PMC5821114, PMC7721480); PMC11258913 10 of 10; PMC11659980 10 of 10; PMC5821114 0 of 10; PMC7721480 0 of 10.

## Against the March output

Every run is compared with the final-system output of 2 March 2026 for the same paper (for papers the gate refused then, the gate-off draft of 22 December). Sources: {'march': 26, 'gate_off': 4}. Mean edit distance 0.306, ROUGE-L F1 0.723; between runs on the same papers 0.238.

## How many runs are enough

The corpus mean recomputed from the first k runs of each paper. When the mean and the width of its interval no longer move as k grows, more runs add little.

| Runs per paper | Mean edit distance | 95% CI low | 95% CI high | CI width | Fleiss kappa, field level |
|---|---|---|---|---|---|
| 2 | 0.247 | 0.231 | 0.263 | 0.033 | 0.911 |
| 3 | 0.249 | 0.235 | 0.262 | 0.027 | 0.898 |
| 5 | 0.241 | 0.229 | 0.253 | 0.024 | 0.900 |
| 10 | 0.238 | 0.227 | 0.249 | 0.022 | 0.902 |

## Method

Normalised edit distance is the Levenshtein distance divided by the length of the longer text (0 identical, 1 nothing in common). ROUGE-L F1 uses the tokens of the rouge_score package without stemming. Each field of each paper gives the mean over all pairs of runs; a paper's value is the mean over its 21 fields. A field abstains when it holds the phrase not enough information. Sub-answers are the labelled lines of a field; those with the same label path in every run are compared for abstention. Links and numbers are pooled over a paper's 21 fields. Measures and code are shared with analyse_runs.py.
