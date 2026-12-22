# 28 papers with a verified human entry

Source: `evaluation_results.tsv`, 28 papers x 21 DOME fields (publication/* excluded). Left out: PMC2752621, PMC3967921 (42 ratings), because the human text filed under them is about other papers (Data check at the end).

## Counts
n=588, Copilot better 343 (58.3%), human better 65 (11.1%), ties 180 (high 120, low 60), mean preference 0.473, binomial sign test p = 1.02e-46 (one-sample t-test p = 1.59e-51). All 30 papers, as published: n=630, Copilot better 375, human better 67, ties 188, mean preference 0.489.

## a. Paper-level (cluster) analysis
Per-paper mean preference (n = 28): mean 0.473, SD 0.218, range -0.048 to 0.857; 27 of 28 papers above 0.
Wilcoxon signed-rank against 0 (two-sided): W = 1.0, p = 4.13e-06.

Cluster bootstrap (10000 resamples of papers, seed 20261221), 95% percentile CI:

| Measure | Point | 95% CI |
|---|---|---|
| Mean preference | 0.473 | [0.395, 0.551] |
| Copilot win rate | 58.3% | [53.1, 63.8] |
| Sufficiency rate | 78.7% | [73.6, 83.7] |

## b. Ties split and sufficiency (Wilson 95% CI, treating fields as independent)

| Measure | k / n | Rate | Wilson 95% CI |
|---|---|---|---|
| Copilot win | 343/588 | 58.3% | [54.3, 62.3] |
| Human win | 65/588 | 11.1% | [8.8, 13.8] |
| High-quality tie | 120/588 | 20.4% | [17.3, 23.9] |
| Low-quality tie | 60/588 | 10.2% | [8.0, 12.9] |
| Sufficiency (wins + high ties), all fields | 463/588 | 78.7% | [75.3, 81.9] |
| Sufficiency, fields without a low-quality tie | 463/528 | 87.7% | [84.6, 90.2] |

## c. Per field (n = 28 each)

Sign test is exact two-sided binomial on non-tied pairs. q = Benjamini-Hochberg, Holm = Holm-adjusted p, both across the 21 fields. Published p = one-sample t-test p from the published report (recomputed).

| Field | Copilot | Human | High tie | Low tie | Net pref. | Suff. % | Sign p | BH q | Holm p | Published t-test p |
|---|---|---|---|---|---|---|---|---|---|---|
| optimization/regularization | 24 | 0 | 3 | 1 | 0.857 | 96.4 | 1.19e-07 | 2.50e-06 | 2.50e-06 | 6.37e-13 |
| evaluation/method | 25 | 3 | 0 | 0 | 0.786 | 89.3 | 2.74e-05 | 8.23e-05 | 4.12e-04 | 4.43e-07 |
| optimization/encoding | 24 | 2 | 1 | 1 | 0.786 | 89.3 | 1.05e-05 | 4.41e-05 | 1.78e-04 | 7.15e-08 |
| dataset/provenance | 21 | 0 | 6 | 1 | 0.750 | 96.4 | 9.54e-07 | 6.68e-06 | 1.91e-05 | 1.29e-09 |
| evaluation/comparison | 22 | 1 | 3 | 2 | 0.750 | 89.3 | 5.72e-06 | 3.00e-05 | 1.03e-04 | 3.08e-08 |
| evaluation/confidence | 21 | 0 | 3 | 4 | 0.750 | 85.7 | 9.54e-07 | 6.68e-06 | 1.91e-05 | 1.29e-09 |
| dataset/redundancy | 20 | 1 | 3 | 4 | 0.679 | 82.1 | 2.10e-05 | 7.34e-05 | 3.36e-04 | 5.00e-07 |
| optimization/fitting | 22 | 3 | 0 | 3 | 0.679 | 78.6 | 1.57e-04 | 3.29e-04 | 0.002 | 1.15e-05 |
| evaluation/measure | 18 | 1 | 8 | 1 | 0.607 | 92.9 | 7.63e-05 | 1.78e-04 | 0.001 | 5.11e-06 |
| optimization/features | 18 | 1 | 7 | 2 | 0.607 | 89.3 | 7.63e-05 | 1.78e-04 | 0.001 | 5.11e-06 |
| model/output | 16 | 1 | 10 | 1 | 0.536 | 92.9 | 2.75e-04 | 5.24e-04 | 0.003 | 3.78e-05 |
| model/interpretability | 14 | 2 | 8 | 4 | 0.429 | 78.6 | 0.004 | 0.007 | 0.042 | 0.001 |
| dataset/availability | 16 | 6 | 3 | 3 | 0.357 | 67.9 | 0.052 | 0.073 | 0.392 | 0.030 |
| model/duration | 11 | 1 | 13 | 3 | 0.357 | 85.7 | 0.006 | 0.010 | 0.057 | 0.002 |
| optimization/parameters | 13 | 4 | 3 | 8 | 0.321 | 57.1 | 0.049 | 0.073 | 0.392 | 0.026 |
| dataset/splits | 11 | 3 | 9 | 5 | 0.286 | 71.4 | 0.057 | 0.075 | 0.392 | 0.030 |
| optimization/config | 13 | 7 | 4 | 4 | 0.214 | 60.7 | 0.263 | 0.325 | 1.000 | 0.184 |
| optimization/algorithm | 11 | 7 | 5 | 5 | 0.143 | 57.1 | 0.481 | 0.561 | 1.000 | 0.355 |
| evaluation/availability | 8 | 7 | 9 | 4 | 0.036 | 60.7 | 1.000 | 1.000 | 1.000 | 0.802 |
| model/availability | 8 | 8 | 8 | 4 | 0.000 | 57.1 | 1.000 | 1.000 | 1.000 | 1.000 |
| optimization/meta | 7 | 7 | 14 | 0 | 0.000 | 75.0 | 1.000 | 1.000 | 1.000 | 1.000 |

Fields significant at 0.05 (of 21): raw sign test 14, BH q 13, Holm 12. Published t-test: raw 16, BH 16, Holm 13.

## d. Mixed model
Model used: R ordinal::clmm.
clmm(preference ~ 1 + (1|paper) + (1|field)), ordered outcome human < tie < copilot, n = 588, ordinal 2026.7.26.

| Term | Estimate | SE |
|---|---|---|
| human to tie | -2.466 | 0.267 |
| tie to copilot | -0.417 | 0.239 |
| variance paper | 0.328 |  |
| variance field | 0.759 |  |

Implied probabilities: 
|  | Human better | Tie | Copilot better |
|---|---|---|---|
| Typical paper and field (random effects 0) | 0.078 | 0.319 | 0.603 |
| Averaged over random effects | 0.110 | 0.305 | 0.585 |

Log-likelihood: both random effects -508.6; paper only -536.5; field only -516.0; none -541.1.

## e. Power, paper-level Wilcoxon
n = 28, two-sided alpha 0.05, power 0.80, ARE 0.955: minimum detectable standardized effect = 0.542. Observed standardized effect (mean / SD of paper means) = 2.165.

## Data check

Test: is the human text in `evaluation_results.tsv` equal to the paper's own entry in `DOME_Registry_Human_Reviews_258_20260205.json` (identical after trimming and collapsing white space; an empty field equals an empty field)? 27 of 30 papers match in all 21 fields. Papers with fewer matches:

| PMCID | Title | Fields equal (of 21) | Empty in file, filled in entry | Filled in file, empty in entry | Both filled, different | Flagged |
|---|---|---|---|---|---|---|
| PMC2752621 | PineSAP--sequence alignment and SNP identification pipeline. | 0 | 3 | 0 | 18 | yes |
| PMC3967921 | An integrated model of multiple-condition ChIP-Seq data reveals predet | 2 | 7 | 1 | 11 | yes |
| PMC4589233 | PATBox: A Toolbox for Classification and Analysis of P-Type ATPases. | 15 | 4 | 0 | 2 | no |

A paper is flagged when fewer than 50% of the fields equal the paper's own Registry entry. The flagged papers have human text that is about other papers:

- PMC2752621 (PineSAP--sequence alignment and SNP identification pipeline.): the file text starts "Regression data Class I MHC binding affinity data in IEDB Broken link Class II MHC binding affinity "; no Registry entry matches it (best: PMC5860171, mean similarity 0.33, 0 of 18 non-empty fields identical).
- PMC3967921 (An integrated model of multiple-condition ChIP-Seq data reve): the file text starts "1208 peptide spectrum matches (PSMs) and 18149 mass spectra for validation"; it matches the entry of PMC2665034 (Modeling peptide fragmentation with dynamic Bayesian networks for pept): 8 of 14 non-empty fields identical, mean similarity 0.94.
