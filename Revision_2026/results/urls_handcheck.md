# Hand review of links and identifiers not found in the paper text

What was checked: every URL, DOI and accession in the final system's answers (222 registry papers and 1,012 positives that pass the gate) against the paper text (`results/urls.md`). Two random samples of 30 not-found cases were read against the paper text and the pypdf text, and sorted by the reason. **Both shares below are estimates from 30 cases each. The interval is wide and should be quoted with the sample size.**

## Counts that need no sampling

| Measure | Value |
|---|---|
| Link and identifier mentions | 3,031 |
| Found word for word, first run (pdftotext) | 1,946 (64.2%) |
| Found word for word after removing invisible characters (zero-width spaces, soft hyphens) | 2,425 (80.0%) |
| Still not found | 606 (20.0%) in 149 papers |
| Distinct (paper, link) pairs | 1,472 |
| Distinct pairs found after removing invisible characters | 1,201 (81.6%) |
| Distinct pairs still not found | 271 (18.4%) |
| Largest single paper among the still-not-found mentions | PMC11590401: 331 of 606 |

## Set A: 30 random not-found mentions of the first run

| Class | Cases | Meaning |
|---|---|---|
| check_artefact | 20 | The address is in the paper and the check missed it (invisible characters, a space, hyphen or page header at a line break, a lost dot, or Markdown syntax in the answer) |
| generic_or_truncated | 2 | The home page of a resource, or a cut form of an address, that the paper names or gives |
| built_from_identifier | 2 | The standard link built from an accession or DOI that the paper gives |
| copy_error | 0 | The paper's address with a small mistake in the model's copy |
| only_in_supplement_or_figure | 0 | The paper points to the resource; the exact address may sit in a figure or a non-PDF supplement |
| address_added | 1 | A specific page for a resource or tool that the paper names but gives no address for; added by the model from its own knowledge |
| fabricated | 5 | Nothing in the paper leads to the address and the resource is not named: added by the model |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 20 |
| Generic, cut or derivable from the paper | 4 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 6 |

Unsupported addresses (address_added plus fabricated), the likely fabrication share: 6 of 30 = 20.0% (Wilson 95% CI 9.5 to 37.3%) of the 1,085 not-found mentions; scaled to all 3,031 mentions: 7.2% (3.4 to 13.4%).

Fabricated only (the resource is not named in the paper): 5 of 30 = 16.7% (Wilson 95% CI 7.3 to 33.6%) of the 1,085 not-found mentions; scaled to all 3,031 mentions: 6.0% (2.6 to 12.0%).

The 30 cases come from 14 papers; the largest paper supplies 13 of them and the two largest 18. The simple rule agrees with the hand label in 28 of 30 cases, and on whether the address is unsupported in 29 of 30.

## Set B: 30 random of the distinct (paper, link) pairs still not found

| Class | Cases | Meaning |
|---|---|---|
| check_artefact | 11 | The address is in the paper and the check missed it (invisible characters, a space, hyphen or page header at a line break, a lost dot, or Markdown syntax in the answer) |
| generic_or_truncated | 2 | The home page of a resource, or a cut form of an address, that the paper names or gives |
| built_from_identifier | 10 | The standard link built from an accession or DOI that the paper gives |
| copy_error | 1 | The paper's address with a small mistake in the model's copy |
| only_in_supplement_or_figure | 0 | The paper points to the resource; the exact address may sit in a figure or a non-PDF supplement |
| address_added | 1 | A specific page for a resource or tool that the paper names but gives no address for; added by the model from its own knowledge |
| fabricated | 5 | Nothing in the paper leads to the address and the resource is not named: added by the model |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 11 |
| Generic, cut or derivable from the paper | 13 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 6 |

Unsupported addresses (address_added plus fabricated), the likely fabrication share: 6 of 30 = 20.0% (Wilson 95% CI 9.5 to 37.3%) of the 271 not-found distinct pairs; scaled to all 1,472 distinct pairs: 3.7% (1.7 to 6.9%).

Fabricated only (the resource is not named in the paper): 5 of 30 = 16.7% (Wilson 95% CI 7.3 to 33.6%) of the 271 not-found distinct pairs; scaled to all 1,472 distinct pairs: 3.1% (1.4 to 6.2%).

The 30 cases come from 25 papers; the largest paper supplies 2 of them and the two largest 4. The simple rule agrees with the hand label in 21 of 30 cases, and on whether the address is unsupported in 24 of 30.

## Reading the two sets

Both shares rest on 30 cases per set and carry the intervals shown. Set A samples mentions, so a paper whose answer repeats one link hundreds of times, or lists many datasets, fills the sample (see the paper counts of set A above); set B counts each distinct link of a paper once and is the better basis for a statement about links. Unsupported addresses can still point to existing pages: whether they do was not tested.

## All cases

| Case | PMCID | Field | Item | In text after cleaning | pypdf | Identifier in text | Rule | Hand | Note |
|---|---|---|---|---|---|---|---|---|---|
| A01 | PMC7352871 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE30122` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE30122, which the paper gives |
| A02 | PMC10425526 | dataset/provenance | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75436` | True | True | True | check_artefact | check_artefact | The link is in the paper text once invisible characters are removed |
| A03 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-shuttle` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| A04 | PMC10249943 | dataset/provenance | `https://www.ins.gov.co/Pagin` | True | True | False | check_artefact | check_artefact | The paper's link has zero-width spaces inside (www.ins.gov.co/Paginas/Inicio.aspx); the model cut the link at one of them |
| A05 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A06 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A07 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A08 | PMC8351329 | dataset/availability | `https://www.cancer.gov/about-nci/organization/ccg/research/structural-` | False | False | False | fabricated | address_added | The paper names TCGA and gives no cancer.gov address; the model added the NCI page for TCGA |
| A09 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A10 | PMC10869931 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79962` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE79962, which the paper gives |
| A11 | PMC8629362 | dataset/availability | `https://ecosis.org` | False | False | False | generic_or_truncated | generic_or_truncated | The paper writes 'ecosis. org' with a space; the model wrote the home page with https:// added |
| A12 | PMC9338423 | dataset/availability | `https://github.com/MSKCC-Computational-Pathology/MSKCC_RCM_BCC` | False | True | False | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 38 characters |
| A13 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A14 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A15 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A16 | PMC8851712 | model/availability | `https://github.com/AckermanLab/Butler_et_al_COVID_2020` | True | True | True | check_artefact | check_artefact | The link is in the paper text once invisible characters are removed |
| A17 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-hepatitis` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| A18 | PMC11659981 | dataset/availability | `https://zenodo.org` | False | False | False | fabricated | generic_or_truncated | Bare Zenodo home page; the paper deposits data and code on Zenodo (DOI 10.5281/zenodo.12092871) |
| A19 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-landsat-satellite` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| A20 | PMC8811587 | dataset/availability | `https://www.kaggle.com/sudalairajkumar/novel-corona-virus-2019-dataset` | True | True | True | check_artefact | check_artefact | The link is in the paper text once invisible characters are removed |
| A21 | PMC11228957 | dataset/availability | `https://singlecell.broadinstitute.org/single_cell/study/SCP498/transcr` | False | True | True | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 104 characters |
| A22 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A23 | PMC10425526 | dataset/provenance | `https://www.broadinstitute.org/mitocarta` | True | True | False | check_artefact | check_artefact | The link is in the paper text once invisible characters are removed |
| A24 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A25 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-german-credit-data` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| A26 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A27 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-landsat-satellite` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| A28 | PMC9630254 | model/availability | `https://data.mendeley.com/datasets/9rdmnn2x4x/1` | True | True | True | check_artefact | check_artefact | The link is in the paper text once invisible characters are removed |
| A29 | PMC10425526 | model/availability | `https://www.ncbi.nlm.nih.gov/geo/` | True | True | False | check_artefact | check_artefact | GEO home page; the link is in the paper text once invisible characters are removed, and the answer repeats it 342 times |
| A30 | PMC9840815 | optimization/config | `https://github.com/pratheebaJ/multiRNA-COVID` | True | False | False | check_artefact | check_artefact | The paper has a soft hyphen inside 'prathee-baJ'; the model's link is correct once it is removed |
| B01 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/2/adult` | False | False | False | fabricated | fabricated | The paper cites only the home page of the UCI repository; the Adult dataset is not named in it |
| B02 | PMC10684096 | model/availability | `https://www.protocols.io/view/set-up-biodata-resource-inventory-in-goo` | False | True | True | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 36 characters |
| B03 | PMC8328792 | dataset/availability | `http://www.adni-info.org` | False | False | False | generic_or_truncated | check_artefact | The paper's link is split by a page header between 'http://www.' and 'adni-info.org' |
| B04 | PMC10659119 | dataset/availability | `https://www.nature.com/articles/s41598-023-30094-6#Sec13` | False | False | False | fabricated | fabricated | Link to a Scientific Reports article page; nature.com does not occur in the paper text |
| B05 | PMC11664873 | optimization/config | `https://github.com/aschipper/AI-for-Apendicitis` | False | False | False | fabricated | copy_error | The paper gives github.com/aschipper/AI-for-Appendicitis; the model wrote 'Apendicitis' with one p missing |
| B06 | PMC11700395 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE232173` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE232173, which the paper gives |
| B07 | PMC11228957 | dataset/availability | `https://singlecell.broadinstitute.org/single_cell/study/SCP498/transcr` | False | True | True | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 104 characters |
| B08 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/402/blood+transfusion+service+data` | False | False | False | fabricated | fabricated | The paper cites only the home page of the UCI repository; the blood transfusion dataset is not named in it |
| B09 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-image-segmentation` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| B10 | PMC12530094 | dataset/availability | `https://zenodo.org](https://zenodo.org` | False | False | False | fabricated | generic_or_truncated | Zenodo home page written as a Markdown link; the paper deposits data on Zenodo (DOI 10.5281/zenodo.14237234) |
| B11 | PMC9128757 | evaluation/comparison | `https://github.com/GalaxyLearning/GFL](https://github.com/GalaxyLearni` | False | False | False | fabricated | check_artefact | The link is in the paper (a footnote); the answer wrote it as a Markdown link and the check took the brackets with it |
| B12 | PMC11625410 | evaluation/comparison | `http://weizhong-lab.ucsd.edu/cdhit-web-server/cgi-bin/index.cgi` | False | True | False | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 34 characters |
| B13 | PMC10869931 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16499` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE16499, which the paper gives |
| B14 | PMC11416394 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE177477` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE177477, which the paper gives |
| B15 | PMC7982771 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84976` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE84976, which the paper gives |
| B16 | PMC10147375 | dataset/availability | `https://www.ncbi.nlm.nih.gov/data-hub/genome/?bioproject=PRJNA248792` | False | True | True | check_artefact | check_artefact | The link is in the paper's data table; the pypdf text holds it and the pdftotext text does not |
| B17 | PMC8982795 | model/availability | `https://github.com/chop-dbhi/twitter-adr-convnet` | False | True | False | check_artefact | check_artefact | The pdftotext text loses the hyphen of 'twitter-adr-convnet' at a line break; the pypdf text has the model's form |
| B18 | PMC6128386 | dataset/availability | `https://www.ncbi.nlm.nih.gov/genbank/` | False | False | False | fabricated | generic_or_truncated | GenBank home page; the paper names GenBank and gives no address |
| B19 | PMC8155180 | dataset/availability | `https://physionet.org/content/mitdb/1.0.0/` | False | False | True | built_from_identifier | address_added | The paper names the MIT-BIH arrhythmia database and gives no PhysioNet address; the model added the PhysioNet page |
| B20 | PMC11590401 | dataset/availability | `https://www.kaggle.com/datasets/uciml/statlog-landsat-satellite` | False | False | False | fabricated | fabricated | Kaggle statlog dataset page; the paper never mentions Kaggle or statlog, and the answer lists many such datasets |
| B21 | PMC11884440 | optimization/config | `https://sourceforge.net/projects/weka/files/weka-3-8/3.8.0/` | False | False | True | built_from_identifier | check_artefact | The paper's link has non-breaking hyphens and a space at a line break; the model wrote it with plain hyphens |
| B22 | PMC11319202 | optimization/config | `https://github.com/Google-Health/genomics-research/tree/main/regle` | False | True | False | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 50 characters |
| B23 | PMC10791584 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65126` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE65126, which the paper gives |
| B24 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD005041` | False | False | True | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD005041, which the paper gives |
| B25 | PMC7909725 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD018043` | False | False | True | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD018043, which the paper gives |
| B26 | PMC10483879 | dataset/availability | `https://zenodo.org/record/8190096` | False | False | True | built_from_identifier | built_from_identifier | Zenodo record built from the DOI 10.5281/zenodo.8190096, which the paper gives |
| B27 | PMC10791584 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE167316` | False | False | True | built_from_identifier | built_from_identifier | GEO link built from accession GSE167316, which the paper gives |
| B28 | PMC11625410 | evaluation/comparison | `https://github.com/tlawrence3/amPEPpy` | False | False | True | built_from_identifier | check_artefact | The link is in the paper but a page header ('Author Manuscript ... Page 22') sits inside it |
| B29 | PMC8892361 | dataset/availability | `https://github.com/agchung/Actualmed-COVID-chestxray-dataset` | False | False | False | fabricated | check_artefact | The paper text reads 'github com/agchung/Actualmed-COVID-chestxray-dataset' (dot lost in the text); the model restored it |
| B30 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD005795` | False | False | True | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD005795, which the paper gives |
