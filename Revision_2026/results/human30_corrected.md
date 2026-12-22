# 30 papers, corrected human side (main analysis)

Source: `rerate/evaluation_results_30_corrected.tsv`, 30 papers x 21 DOME fields (publication/* excluded). The original ratings of 28 papers, and the re-rating (22 Dec 2026) of PMC2752621 and PMC3967921 against their own Registry entries, whose human side in the first rating was another paper's text (Data check at the end).

## Counts
n=630, Copilot better 360 (57.1%), human better 70 (11.1%), ties 200 (high 136, low 64), mean preference 0.460, binomial sign test p = 4.3e-48 (one-sample t-test p = 9.65e-53). All 30 papers as originally rated: n=630, Copilot better 375, human better 67, ties 188, mean preference 0.489.

## a. Paper-level (cluster) analysis
Per-paper mean preference (n = 30): mean 0.460, SD 0.219, range -0.048 to 0.857; 29 of 30 papers above 0.
Wilcoxon signed-rank against 0 (two-sided): W = 1.0, p = 1.87e-06.

Cluster bootstrap (10000 resamples of papers, seed 20261221), 95% percentile CI:

| Measure | Point | 95% CI |
|---|---|---|
| Mean preference | 0.460 | [0.383, 0.537] |
| Copilot win rate | 57.1% | [51.9, 62.5] |
| Sufficiency rate | 78.7% | [74.0, 83.3] |

## b. Ties split and sufficiency (Wilson 95% CI, treating fields as independent)

| Measure | k / n | Rate | Wilson 95% CI |
|---|---|---|---|
| Copilot win | 360/630 | 57.1% | [53.2, 61.0] |
| Human win | 70/630 | 11.1% | [8.9, 13.8] |
| High-quality tie | 136/630 | 21.6% | [18.6, 25.0] |
| Low-quality tie | 64/630 | 10.2% | [8.0, 12.8] |
| Sufficiency (wins + high ties), all fields | 496/630 | 78.7% | [75.4, 81.7] |
| Sufficiency, fields without a low-quality tie | 496/566 | 87.6% | [84.7, 90.1] |

## c. Per field (n = 30 each)

Sign test is exact two-sided binomial on non-tied pairs. q = Benjamini-Hochberg, Holm = Holm-adjusted p, both across the 21 fields. Published p = one-sample t-test p from the published report (recomputed).

| Field | Copilot | Human | High tie | Low tie | Net pref. | Suff. % | Sign p | BH q | Holm p | Published t-test p |
|---|---|---|---|---|---|---|---|---|---|---|
| optimization/regularization | 25 | 0 | 4 | 1 | 0.833 | 96.7 | 5.96e-08 | 1.25e-06 | 1.25e-06 | 8.33e-13 |
| optimization/encoding | 26 | 2 | 1 | 1 | 0.800 | 90.0 | 3.03e-06 | 1.59e-05 | 5.66e-05 | 8.99e-09 |
| evaluation/method | 26 | 3 | 0 | 1 | 0.767 | 86.7 | 1.52e-05 | 5.33e-05 | 2.44e-04 | 2.34e-07 |
| dataset/provenance | 22 | 0 | 7 | 1 | 0.733 | 96.7 | 4.77e-07 | 5.01e-06 | 9.54e-06 | 8.05e-10 |
| evaluation/comparison | 23 | 1 | 3 | 3 | 0.733 | 86.7 | 2.98e-06 | 1.59e-05 | 5.66e-05 | 1.67e-08 |
| evaluation/confidence | 21 | 1 | 4 | 4 | 0.667 | 83.3 | 1.10e-05 | 4.61e-05 | 1.86e-04 | 2.52e-07 |
| optimization/fitting | 23 | 3 | 1 | 3 | 0.667 | 80.0 | 8.80e-05 | 1.85e-04 | 0.001 | 5.90e-06 |
| dataset/redundancy | 20 | 1 | 5 | 4 | 0.633 | 83.3 | 2.10e-05 | 6.29e-05 | 3.15e-04 | 8.30e-07 |
| evaluation/measure | 19 | 1 | 9 | 1 | 0.600 | 93.3 | 4.01e-05 | 1.05e-04 | 5.61e-04 | 2.51e-06 |
| optimization/features | 18 | 1 | 9 | 2 | 0.567 | 90.0 | 7.63e-05 | 1.78e-04 | 9.92e-04 | 7.04e-06 |
| model/output | 16 | 1 | 12 | 1 | 0.500 | 93.3 | 2.75e-04 | 5.24e-04 | 0.003 | 4.61e-05 |
| model/interpretability | 16 | 2 | 8 | 4 | 0.467 | 80.0 | 0.001 | 0.002 | 0.013 | 3.35e-04 |
| dataset/availability | 17 | 6 | 4 | 3 | 0.367 | 70.0 | 0.035 | 0.049 | 0.247 | 0.019 |
| model/duration | 11 | 1 | 14 | 4 | 0.333 | 83.3 | 0.006 | 0.010 | 0.057 | 0.002 |
| optimization/parameters | 14 | 4 | 4 | 8 | 0.333 | 60.0 | 0.031 | 0.046 | 0.247 | 0.016 |
| dataset/splits | 12 | 4 | 9 | 5 | 0.267 | 70.0 | 0.077 | 0.101 | 0.461 | 0.043 |
| optimization/config | 15 | 7 | 4 | 4 | 0.267 | 63.3 | 0.134 | 0.165 | 0.669 | 0.088 |
| optimization/algorithm | 11 | 7 | 6 | 6 | 0.133 | 56.7 | 0.481 | 0.561 | 1.000 | 0.354 |
| evaluation/availability | 9 | 8 | 9 | 4 | 0.033 | 60.0 | 1.000 | 1.000 | 1.000 | 0.813 |
| optimization/meta | 8 | 7 | 15 | 0 | 0.033 | 76.7 | 1.000 | 1.000 | 1.000 | 0.801 |
| model/availability | 8 | 10 | 8 | 4 | -0.067 | 53.3 | 0.815 | 0.900 | 1.000 | 0.645 |

Fields significant at 0.05 (of 21): raw sign test 15, BH q 15, Holm 12. Published t-test: raw 16, BH 15, Holm 13.

## d. Mixed model
Model used: R ordinal::clmm.
clmm(preference ~ 1 + (1|paper) + (1|field)), ordered outcome human < tie < copilot, n = 630, ordinal 2026.7.26.

| Term | Estimate | SE |
|---|---|---|
| human to tie | -2.440 | 0.256 |
| tie to copilot | -0.352 | 0.229 |
| variance paper | 0.336 |  |
| variance field | 0.697 |  |

Implied probabilities: 
|  | Human better | Tie | Copilot better |
|---|---|---|---|
| Typical paper and field (random effects 0) | 0.080 | 0.333 | 0.587 |
| Averaged over random effects | 0.111 | 0.316 | 0.573 |

Log-likelihood: both random effects -551.3; paper only -579.3; field only -559.9; none -584.7.

## e. Power, paper-level Wilcoxon
n = 30, two-sided alpha 0.05, power 0.80, ARE 0.955: minimum detectable standardized effect = 0.523. Observed standardized effect (mean / SD of paper means) = 2.100.

## Data check of the corrected file

Test: is the human text in `rerate/evaluation_results_30_corrected.tsv` equal to the paper's own entry in `DOME_Registry_Human_Reviews_258_20260205.json` (identical after trimming and collapsing white space; an empty field equals an empty field)? 29 of 30 papers match in all 21 fields. Papers with fewer matches:

| PMCID | Title | Fields equal (of 21) | Empty in file, filled in entry | Filled in file, empty in entry | Both filled, different | Flagged |
|---|---|---|---|---|---|---|
| PMC4589233 | PATBox: A Toolbox for Classification and Analysis of P-Type ATPases. | 15 | 4 | 0 | 2 | no |

A paper is flagged when fewer than 50% of the fields equal the paper's own Registry entry. No paper is flagged.
