# Human side of the 30-paper evaluation: data check

## Result

Test: is the human text in `evaluation_results.tsv` equal to the paper's own entry in `DOME_Registry_Human_Reviews_258_20260205.json` (identical after trimming and collapsing white space; an empty field equals an empty field)? 27 of 30 papers match in all 21 fields. Papers with fewer matches:

| PMCID | Title | Fields equal (of 21) | Empty in file, filled in entry | Filled in file, empty in entry | Both filled, different | Flagged |
|---|---|---|---|---|---|---|
| PMC2752621 | PineSAP--sequence alignment and SNP identification pipeline. | 0 | 3 | 0 | 18 | yes |
| PMC3967921 | An integrated model of multiple-condition ChIP-Seq data reveals predet | 2 | 7 | 1 | 11 | yes |
| PMC4589233 | PATBox: A Toolbox for Classification and Analysis of P-Type ATPases. | 15 | 4 | 0 | 2 | no |

A paper is flagged when fewer than 50% of the fields equal the paper's own Registry entry. The flagged papers have human text that is about other papers:

- PMC2752621 (PineSAP--sequence alignment and SNP identification pipeline.): the file text starts "Regression data Class I MHC binding affinity data in IEDB Broken link Class II MHC binding affinity "; no Registry entry matches it (best: PMC5860171, mean similarity 0.33, 0 of 18 non-empty fields identical).
- PMC3967921 (An integrated model of multiple-condition ChIP-Seq data reve): the file text starts "1208 peptide spectrum matches (PSMs) and 18149 mass spectra for validation"; it matches the entry of PMC2665034 (Modeling peptide fragmentation with dynamic Bayesian networks for pept): 8 of 14 non-empty fields identical, mean similarity 0.94.

Best matching other Registry entries for PMC2752621:

| PMCID | Title | Identical non-empty fields | Mean similarity |
|---|---|---|---|
| PMC5860171 | Gating mass cytometry data by deep learning. | 0 of 18 | 0.33 |
| PMC8093828 | Identifying the minimum amplicon sequence depth to adequately predict classes in | 1 of 18 | 0.33 |
| no PMCID (10.1038/s41593-020-00733-0) | Modeling behaviorally relevant neural dynamics enabled by preferential subspace  | 1 of 18 | 0.33 |

Best matching other Registry entries for PMC3967921:

| PMCID | Title | Identical non-empty fields | Mean similarity |
|---|---|---|---|
| PMC2665034 | Modeling peptide fragmentation with dynamic Bayesian networks for peptide identi | 8 of 14 | 0.94 |
| no PMCID (10.1093/jac/dky514) | Supervised machine learning for the prediction of infection on admission to hosp | 0 of 14 | 0.36 |
| PMC6690680 | A modeling and machine learning approach to ECG feature engineering for the dete | 0 of 14 | 0.33 |
