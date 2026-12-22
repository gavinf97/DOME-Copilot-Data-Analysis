# Relevance gate (v2)

A paper is rejected when its DOME fields hold "Not a relevant AI or machine learning publication".

| Set | Papers | Rejected | Passed |
|---|---|---|---|
| 222 v2 | 222 | 24 | 198 |
| 1,012 positive v2 | 1012 | 14 | 998 |
| 1,012 negative v2 | 1012 | 546 | 466 |

Positives are expected to pass, negatives to be rejected.

| Metric | Value |
|---|---|
| Sensitivity, 1,012 positives | 98.6% (998/1012; Wilson 95% CI 97.7 to 99.2) |
| Sensitivity, 222 | 89.2% (198/222; Wilson 95% CI 84.4 to 92.6) |
| Sensitivity, pooled (1,234) | 96.9% (1196/1234; Wilson 95% CI 95.8 to 97.7) |
| Specificity, 1,012 negatives | 54.0% (546/1012; Wilson 95% CI 50.9 to 57.0) |
| Precision, pooled positives vs negatives | 72.0% (1196/1662; Wilson 95% CI 69.8 to 74.1) |
| NPV, pooled | 93.5% (546/584; Wilson 95% CI 91.2 to 95.2) |
| F1, pooled | 0.8260 (bootstrap 95% CI 0.8158 to 0.8362) |
| MCC, pooled | 0.5771 (bootstrap 95% CI 0.5474 to 0.6060) |
| Precision, 1,012 positives vs 1,012 negatives only | 68.2% (998/1464; Wilson 95% CI 65.7 to 70.5) |
| NPV, 1,012 vs 1,012 only | 97.5% (546/560; Wilson 95% CI 95.8 to 98.5) |
| F1, 1,012 vs 1,012 only | 0.8061 (bootstrap 95% CI 0.7954 to 0.8167) |
| MCC, 1,012 vs 1,012 only | 0.5876 (bootstrap 95% CI 0.5604 to 0.6132) |

Pooled confusion matrix: TP 1196, FN 38, TN 546, FP 466. Pooled precision and NPV depend on the 1,234 : 1,012 mix of positives and negatives.

## Falsely rejected positives and 222 papers (38)

| Set | PMCID | Journal | Year | Title |
|---|---|---|---|---|
| 222 | PMC10087011 | GigaScience | 2022 | Delineating regions of interest for mass spectrometry imaging by multimodally corroborated spatial segmentation. |
| 222 | PMC10646871 | GigaScience | 2022 | Euler characteristic curves and profiles: a stable shape invariant for big data problems. |
| 222 | PMC10673642 | GigaScience | 2022 | Imputation method for single-cell RNA-seq data using neural topic model. |
| 222 | PMC10821710 | GigaScience | 2024 | MMV_Im2Im: an open-source microscopy machine vision toolbox for image-to-image transformation. |
| 222 | PMC11238428 | GigaScience | 2024 | Omada: robust clustering of transcriptomes through multiple testing. |
| 222 | PMC11258913 | GigaScience | 2024 | spatiAlign: an unsupervised contrastive learning model for data integration of spatially resolved transcriptomics. |
| 222 | PMC11423353 | GigaScience | 2024 | PhageGE: an interactive web platform for exploratory analysis and visualization of bacteriophage genomes. |
| 222 | PMC11629979 | GigaScience | 2024 | Stratum corneum nanotexture feature detection using deep learning and spatial analysis: a noninvasive tool for skin barrier assessment. |
| 222 | PMC11653894 | GigaScience | 2024 | A dataset profiling the multiomic landscape of the prefrontal cortex in amyotrophic lateral sclerosis. |
| 222 | PMC11659980 | GigaScience | 2024 | PlasGO: enhancing GO-based function prediction for plasmid-encoded proteins based on genetic structure. |
| 222 | PMC11734293 | GigaScience | 2024 | Learning a generalized graph transformer for protein function prediction in dissimilar sequences. |
| 222 | PMC11816797 | GigaScience | 2025 | Unlocking the power of AI for phenotyping fruit morphology in Arabidopsis. |
| 222 | PMC11912559 | GigaScience | 2025 | NanoMnT: an STR analysis tool for Oxford Nanopore sequencing data driven by a comprehensive analysis of error profile in STR regions. |
| 222 | PMC11927397 | GigaScience | 2025 | Healthy microbiome-moving towards functional interpretation. |
| 222 | PMC11945317 | GigaScience | 2025 | High-fidelity wheat plant reconstruction using 3D Gaussian splatting and neural radiance fields. |
| 222 | PMC12056507 | GigaScience | 2025 | Image segmentation of treated and untreated tumor spheroids by fully convolutional networks. |
| 222 | PMC12087453 | GigaScience | 2025 | Multiomics analysis of umbilical cord hematopoietic stem cells from a multiethnic cohort of Hawaii reveals the intergenerational effect of maternal prepregnancy obesity and risks for cancers. |
| 222 | PMC12153353 | GigaScience | 2025 | The FIP 1.0 Data Set: Highly resolved annotated image time series of 4,000 wheat plots grown in 6 years. |
| 222 | PMC12206155 | GigaScience | 2025 | CellBinDB: a large-scale multimodal annotated dataset for cell segmentation with benchmarking of universal models. |
| 222 | PMC12365963 | GigaScience | 2025 | CODARFE: Unlocking the prediction of continuous environmental variables based on microbiome. |
| 222 | PMC12569769 | GigaScience | 2025 | SurGen: 1020 H&amp;E-stained whole-slide images with survival and genetic markers. |
| 222 | PMC1847686 | BMC genomics | 2007 | Predicting protein function by machine learning on amino acid sequences--a critical evaluation. |
| 222 | PMC5821114 | Current biology : CB | 2017 | Neural Circuit Inference from Function to Structure. |
| 222 | PMC7721480 | Frontiers in genetics | 2020 | Identifying 8-mRNAsi Based Signature for Predicting Survival in Patients With Head and Neck Squamous Cell Carcinoma via Machine Learning. |
| pos | PMC10311696 | Contemporary clinical trials | 2022 | Performance of EHR classifiers for patient eligibility in a clinical trial of precision screening. |
| pos | PMC10549471 | Annals of family medicine | 2023 | Explainable Machine Learning Model to Predict COVID-19 Severity Among Older Adults in the Province of Quebec. |
| pos | PMC10837709 | JSES international | 2024 | Evaluation of information from artificial intelligence on rotator cuff repair surgery. |
| pos | PMC11227463 | Clinical and experimental medicine | 2024 | Deciphering glutamine metabolism patterns for malignancy and tumor microenvironment in clear cell renal cell carcinoma. |
| pos | PMC11278897 | Molecular metabolism | 2024 | Autophagic signaling promotes systems-wide remodeling in skeletal muscle upon oncometabolic stress by D2-HG. |
| pos | PMC11707953 | Molecular medicine (Cambridge, Mass.) | 2025 | Multi‑omics identification of a novel signature for serous ovarian carcinoma in the context of 3P medicine and based on twelve programmed cell death patterns: a multi-cohort machine learning study. |
| pos | PMC11711536 | American journal of cancer research | 2024 | Predictive value of peripheral blood indicators plus procalcitonin clearance rate for mortality in cancer patients with sepsis. |
| pos | PMC11747270 | Frontiers in nutrition | 2024 | A data-driven machine learning algorithm to predict the effectiveness of inulin intervention against type II diabetes. |
| pos | PMC11845296 | Molecular cell | 2025 | Combinatorial mapping of E3 ubiquitin ligases to their target substrates. |
| pos | PMC11872868 | GeroScience | 2025 | Multiscale neural dynamics in sleep transition volatility across age scales: a multimodal EEG-EMG-EOG analysis of temazepam effects. |
| pos | PMC6153696 | Metabolomics : Official journal of the Metabolomic Society | 2018 | Characterization of missing values in untargeted MS-based metabolomics data and evaluation of missing data handling strategies. |
| pos | PMC9586871 | Nature cancer | 2022 | Multimodal integration of radiology, pathology and genomics for prediction of response to PD-(L)1 blockade in patients with non-small cell lung cancer. |
| pos | PMC9789372 | Food security | 2023 | Food insecurity and disasters: predicting disparities in total and first-time food pantry visits during the COVID-19 pandemic. |
| pos | PMC9962729 | Vaccines | 2023 | Identification and Validation of a Novel Prognostic Signature Based on Ferroptosis-Related Genes in Ovarian Cancer. |

Random sample of 100 of the 466 negatives that passed (seed 20261221): `results/negatives_passed_sample100.tsv`.
