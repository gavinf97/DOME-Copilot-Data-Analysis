# URLs, DOIs and accessions in v2 answers vs the paper text

Scope: v2 answers of the 222 and the 1,012 positives that pass the gate, 21 DOME fields. Items: URLs (any scheme, plus bare github.com, zenodo.org, figshare.com, doi.org, gitlab.com), DOIs (10.xxxx/...) outside URLs, GEO (GSE/GSM), SRA (SRR/SRP/PRJNA), PDB ids only after the word PDB, UniProt accessions only after the word UniProt. Text searched: the pdftotext cache (main PDF plus supplement PDFs). Comparison removes all whitespace and lowercases both sides and strips trailing punctuation from the item, so a URL split across a line break still matches. 'Lenient' also ignores http(s)://, www., a trailing slash and .git. A mention is one item in one field answer; 'unique' counts each item once per paper. 'Invisible characters removed' also drops zero-width spaces, soft hyphens and byte order marks (Unicode category Cf) on both sides; pdftotext leaves them inside typeset URLs, and the first run did not remove them. The text cache comes from pdftotext, not the pypdf parser that v2 used, so an item can be missing here that the model saw.

| Group | Mentions | Found verbatim | % verbatim | % lenient | Unique per paper | % unique verbatim | Found, invisible characters removed | % found, invisible characters removed | % unique found, invisible characters removed |
|---|---|---|---|---|---|---|---|---|---|
| All | 3031 | 1946 | 64.2 | 65.0 | 1472 | 75.1 | 2425 | 80.0 | 81.6 |
| Set 222 | 761 | 642 | 84.4 | 85.2 | 520 | 79.8 | 666 | 87.5 | 82.9 |
| Set pos | 2270 | 1304 | 57.4 | 58.2 | 952 | 72.6 | 1759 | 77.5 | 80.9 |

## By kind

| Kind | Mentions | Found verbatim | % verbatim | % lenient | Unique per paper | % unique verbatim | Found, invisible characters removed | % found, invisible characters removed | % unique found, invisible characters removed |
|---|---|---|---|---|---|---|---|---|---|
| doi | 19 | 19 | 100.0 | 100.0 | 15 | 100.0 | 19 | 100.0 | 100.0 |
| figshare | 14 | 9 | 64.3 | 64.3 | 11 | 63.6 | 12 | 85.7 | 81.8 |
| geo | 622 | 622 | 100.0 | 100.0 | 173 | 100.0 | 622 | 100.0 | 100.0 |
| github | 533 | 441 | 82.7 | 83.9 | 350 | 81.4 | 484 | 90.8 | 88.9 |
| pdb | 9 | 9 | 100.0 | 100.0 | 4 | 100.0 | 9 | 100.0 | 100.0 |
| sra | 18 | 18 | 100.0 | 100.0 | 10 | 100.0 | 18 | 100.0 | 100.0 |
| url_other | 1766 | 799 | 45.2 | 46.3 | 867 | 67.7 | 1226 | 69.4 | 74.7 |
| zenodo | 50 | 29 | 58.0 | 58.0 | 42 | 59.5 | 35 | 70.0 | 73.8 |

## By field

| Field | Mentions | Found verbatim | % verbatim | % lenient | Unique per paper | % unique verbatim | Found, invisible characters removed | % found, invisible characters removed | % unique found, invisible characters removed |
|---|---|---|---|---|---|---|---|---|---|
| dataset/availability | 996 | 448 | 45.0 | 46.2 | 660 | 64.4 | 494 | 49.6 | 71.2 |
| dataset/provenance | 534 | 502 | 94.0 | 94.2 | 345 | 91.3 | 525 | 98.3 | 97.7 |
| dataset/redundancy | 79 | 79 | 100.0 | 100.0 | 62 | 100.0 | 79 | 100.0 | 100.0 |
| dataset/splits | 40 | 40 | 100.0 | 100.0 | 29 | 100.0 | 40 | 100.0 | 100.0 |
| evaluation/availability | 17 | 14 | 82.4 | 82.4 | 17 | 82.4 | 15 | 88.2 | 88.2 |
| evaluation/comparison | 49 | 44 | 89.8 | 91.8 | 46 | 89.1 | 44 | 89.8 | 89.1 |
| evaluation/confidence | 4 | 4 | 100.0 | 100.0 | 4 | 100.0 | 4 | 100.0 | 100.0 |
| evaluation/measure | 10 | 10 | 100.0 | 100.0 | 6 | 100.0 | 10 | 100.0 | 100.0 |
| evaluation/method | 56 | 56 | 100.0 | 100.0 | 55 | 100.0 | 56 | 100.0 | 100.0 |
| model/availability | 904 | 448 | 49.6 | 50.7 | 540 | 78.7 | 833 | 92.1 | 87.6 |
| model/interpretability | 3 | 2 | 66.7 | 66.7 | 3 | 66.7 | 3 | 100.0 | 100.0 |
| optimization/config | 270 | 231 | 85.6 | 85.6 | 263 | 85.2 | 254 | 94.1 | 93.9 |
| optimization/encoding | 33 | 33 | 100.0 | 100.0 | 33 | 100.0 | 33 | 100.0 | 100.0 |
| optimization/features | 4 | 4 | 100.0 | 100.0 | 4 | 100.0 | 4 | 100.0 | 100.0 |
| optimization/fitting | 28 | 28 | 100.0 | 100.0 | 27 | 100.0 | 28 | 100.0 | 100.0 |
| optimization/parameters | 4 | 3 | 75.0 | 75.0 | 4 | 75.0 | 3 | 75.0 | 75.0 |

## Up to 30 items not found (random, seed 20261221; 1085 not found in total)

| Set | PMCID | Field | Kind | Item | Found leniently | Found, invisible characters removed |
|---|---|---|---|---|---|---|
| 222 | PMC7352871 | dataset/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE30122` | False | False |
| pos | PMC10425526 | dataset/provenance | url_other | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75436` | False | True |
| pos | PMC11590401 | dataset/availability | url_other | `https://www.kaggle.com/datasets/uciml/statlog-shuttle` | False | False |
| pos | PMC10249943 | dataset/provenance | url_other | `https://www.ins.gov.co/Pagin` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| 222 | PMC8351329 | dataset/availability | url_other | `https://www.cancer.gov/about-nci/organization/ccg/research/structural-genomics/tcga` | False | False |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10869931 | dataset/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79962` | False | False |
| pos | PMC8629362 | dataset/availability | url_other | `https://ecosis.org` | True | False |
| pos | PMC9338423 | dataset/availability | github | `https://github.com/MSKCC-Computational-Pathology/MSKCC_RCM_BCC` | False | False |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC8851712 | model/availability | github | `https://github.com/AckermanLab/Butler_et_al_COVID_2020` | False | True |
| pos | PMC11590401 | dataset/availability | url_other | `https://www.kaggle.com/datasets/uciml/statlog-hepatitis` | False | False |
| 222 | PMC11659981 | dataset/availability | zenodo | `https://zenodo.org` | False | False |
| pos | PMC11590401 | dataset/availability | url_other | `https://www.kaggle.com/datasets/uciml/statlog-landsat-satellite` | False | False |
| pos | PMC8811587 | dataset/availability | url_other | `https://www.kaggle.com/sudalairajkumar/novel-corona-virus-2019-dataset` | False | True |
| pos | PMC11228957 | dataset/availability | url_other | `https://singlecell.broadinstitute.org/single_cell/study/SCP498/transcriptional-and-cellular-diversit` | False | False |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC10425526 | dataset/provenance | url_other | `https://www.broadinstitute.org/mitocarta` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC11590401 | dataset/availability | url_other | `https://www.kaggle.com/datasets/uciml/statlog-german-credit-data` | False | False |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC11590401 | dataset/availability | url_other | `https://www.kaggle.com/datasets/uciml/statlog-landsat-satellite` | False | False |
| pos | PMC9630254 | model/availability | url_other | `https://data.mendeley.com/datasets/9rdmnn2x4x/1` | False | True |
| pos | PMC10425526 | model/availability | url_other | `https://www.ncbi.nlm.nih.gov/geo/` | False | True |
| pos | PMC9840815 | optimization/config | github | `https://github.com/pratheebaJ/multiRNA-COVID` | False | True |
