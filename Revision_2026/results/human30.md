# Human 30-paper evaluation: reproduction and added analyses

Source: `evaluation_results.tsv`, 30 papers x 21 DOME fields (publication/* excluded).

## Reproduction of published numbers
All matched: n=630, Copilot better 375 (59.5%), human better 67 (10.6%), ties 188 (high 121, low 67), mean preference 0.489, binomial sign test p = 5.27e-53 (one-sample t-test p = 6.95e-59).

## a. Paper-level (cluster) analysis
Per-paper mean preference (n = 30): mean 0.489, SD 0.220, range -0.048 to 0.857; 29 of 30 papers above 0.
Wilcoxon signed-rank against 0 (two-sided): W = 1.0, p = 1.87e-06.

Cluster bootstrap (10000 resamples of papers, seed 20261221), 95% percentile CI:

| Measure | Point | 95% CI |
|---|---|---|
| Mean preference | 0.489 | [0.411, 0.565] |
| Copilot win rate | 59.5% | [54.3, 64.8] |
| Sufficiency rate | 78.7% | [74.0, 83.3] |

## b. Ties split and sufficiency (Wilson 95% CI, treating fields as independent)

| Measure | k / n | Rate | Wilson 95% CI |
|---|---|---|---|
| Copilot win | 375/630 | 59.5% | [55.6, 63.3] |
| Human win | 67/630 | 10.6% | [8.5, 13.3] |
| High-quality tie | 121/630 | 19.2% | [16.3, 22.5] |
| Low-quality tie | 67/630 | 10.6% | [8.5, 13.3] |
| Sufficiency (wins + high ties), all fields | 496/630 | 78.7% | [75.4, 81.7] |
| Sufficiency, fields without a low-quality tie | 496/563 | 88.1% | [85.2, 90.5] |

## c. Per field (n = 30 each)

Sign test is exact two-sided binomial on non-tied pairs. q = Benjamini-Hochberg, Holm = Holm-adjusted p, both across the 21 fields. Published p = one-sample t-test p from the published report (recomputed).

| Field | Copilot | Human | High tie | Low tie | Net pref. | Suff. % | Sign p | BH q | Holm p | Published t-test p |
|---|---|---|---|---|---|---|---|---|---|---|
| optimization/regularization | 25 | 0 | 4 | 1 | 0.833 | 96.7 | 5.96e-08 | 1.25e-06 | 1.25e-06 | 8.33e-13 |
| evaluation/method | 27 | 3 | 0 | 0 | 0.800 | 90.0 | 8.43e-06 | 2.95e-05 | 1.35e-04 | 6.65e-08 |
| optimization/encoding | 26 | 2 | 1 | 1 | 0.800 | 90.0 | 3.03e-06 | 1.27e-05 | 5.16e-05 | 8.99e-09 |
| evaluation/comparison | 24 | 1 | 3 | 2 | 0.767 | 90.0 | 1.55e-06 | 8.14e-06 | 2.79e-05 | 3.49e-09 |
| evaluation/confidence | 23 | 0 | 3 | 4 | 0.767 | 86.7 | 2.38e-07 | 2.50e-06 | 4.77e-06 | 1.14e-10 |
| dataset/provenance | 22 | 0 | 6 | 2 | 0.733 | 93.3 | 4.77e-07 | 3.34e-06 | 9.06e-06 | 8.05e-10 |
| optimization/fitting | 24 | 3 | 0 | 3 | 0.700 | 80.0 | 4.92e-05 | 1.03e-04 | 5.91e-04 | 2.17e-06 |
| dataset/redundancy | 21 | 1 | 3 | 5 | 0.667 | 80.0 | 1.10e-05 | 3.29e-05 | 1.65e-04 | 2.52e-07 |
| evaluation/measure | 20 | 1 | 8 | 1 | 0.633 | 93.3 | 2.10e-05 | 4.90e-05 | 2.94e-04 | 8.30e-07 |
| optimization/features | 20 | 1 | 7 | 2 | 0.633 | 90.0 | 2.10e-05 | 4.90e-05 | 2.94e-04 | 8.30e-07 |
| model/output | 18 | 1 | 10 | 1 | 0.567 | 93.3 | 7.63e-05 | 1.46e-04 | 8.39e-04 | 7.04e-06 |
| model/interpretability | 16 | 2 | 8 | 4 | 0.467 | 80.0 | 0.001 | 0.002 | 0.013 | 3.35e-04 |
| model/duration | 13 | 1 | 13 | 3 | 0.400 | 86.7 | 0.002 | 0.003 | 0.016 | 5.39e-04 |
| dataset/availability | 17 | 6 | 3 | 4 | 0.367 | 66.7 | 0.035 | 0.046 | 0.208 | 0.019 |
| optimization/parameters | 15 | 4 | 3 | 8 | 0.367 | 60.0 | 0.019 | 0.029 | 0.154 | 0.009 |
| dataset/splits | 13 | 3 | 9 | 5 | 0.333 | 73.3 | 0.021 | 0.030 | 0.154 | 0.010 |
| optimization/algorithm | 12 | 7 | 5 | 6 | 0.167 | 56.7 | 0.359 | 0.444 | 1.000 | 0.258 |
| optimization/config | 13 | 8 | 4 | 5 | 0.167 | 56.7 | 0.383 | 0.447 | 1.000 | 0.283 |
| evaluation/availability | 9 | 7 | 9 | 5 | 0.067 | 60.0 | 0.804 | 0.844 | 1.000 | 0.625 |
| optimization/meta | 9 | 7 | 14 | 0 | 0.067 | 76.7 | 0.804 | 0.844 | 1.000 | 0.625 |
| model/availability | 8 | 9 | 8 | 5 | -0.033 | 53.3 | 1.000 | 1.000 | 1.000 | 0.813 |

Fields significant at 0.05 (of 21): raw sign test 16, BH q 16, Holm 13. Published t-test: raw 16, BH 16, Holm 13.

## d. Mixed model
Model used: R ordinal::clmm.
clmm(preference ~ 1 + (1|paper) + (1|field)), ordered outcome human < tie < copilot, n = 630, ordinal 2026.7.26.

| Term | Estimate | SE |
|---|---|---|
| human to tie | -2.517 | 0.265 |
| tie to copilot | -0.473 | 0.237 |
| variance paper | 0.346 |  |
| variance field | 0.753 |  |

Implied probabilities: 
|  | Human better | Tie | Copilot better |
|---|---|---|---|
| Typical paper and field (random effects 0) | 0.075 | 0.309 | 0.616 |
| Averaged over random effects | 0.106 | 0.298 | 0.596 |

Log-likelihood: both random effects -536.8; paper only -566.6; field only -545.4; none -572.0.

## e. Power, paper-level Wilcoxon
n = 30, two-sided alpha 0.05, power 0.80, ARE 0.955: minimum detectable standardized effect = 0.523. Observed standardized effect (mean / SD of paper means) = 2.224.

## f. Check of the claimed table

Claimed fields significant after BH: 16; after Holm: 13. Computed: 16 and 13. Claimed format: Copilot wins / human wins, high-quality ties (HQ), low-quality ties (LQ).

| Field | Claimed (wins/human, HQ, LQ) | Computed | Status |
|---|---|---|---|
| regularization | 25/0, 4, 1 | 25/0, 4, 1 | ok |
| encoding | 26/2, 1, 1 | 26/2, 1, 1 | ok |
| evaluation/method | 27/3, 0, 0 | 27/3, 0, 0 | ok |
| confidence | 23/0, 3, 4 | 23/0, 3, 4 | ok |
| comparison | 24/1, 3, 2 | 24/1, 3, 2 | ok |
| provenance | 22/0, 6, 2 | 22/0, 6, 2 | ok |
| fitting | 24/3, 0, 3 | 24/3, 0, 3 | ok |
| redundancy | 21/1, 3, 5 | 21/1, 3, 5 | ok |
| features | 20/1, 7, 2 | 20/1, 7, 2 | ok |
| measure | 20/1, 8, 1 | 20/1, 8, 1 | ok |
| output | 18/1, 10, 1 | 18/1, 10, 1 | ok |
| interpretability | 16/2, 8, 4 | 16/2, 8, 4 | ok |
| duration | 13/1, 13, 3 | 13/1, 13, 3 | ok |
| parameters | 15/4, 3, 8 | 15/4, 3, 8 | ok |
| dataset/availability | 17/6, 3, 4 | 17/6, 3, 4 | ok |
| splits | 13/3, 9, 5 | 13/3, 9, 5 | ok |
| algorithm | 12/7, 5, 6 | 12/7, 5, 6 | ok |
| config | 13/8, 4, 5 | 13/8, 4, 5 | ok |
| evaluation/availability | 9/7, 9, 5 | 9/7, 9, 5 | ok |
| meta | 9/7, 14, 0 | 9/7, 14, 0 | ok |
| model/availability | 8/9, 8, 5 | 8/9, 8, 5 | ok |

Rows that differ: 0 of 21.
