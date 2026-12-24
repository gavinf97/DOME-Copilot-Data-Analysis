# Links not found in the paper text, 222 Registry papers: labels by an AI assistant, not verified by hand

Mentions 761; found word for word 642 (84.4%); after removing invisible characters 666 (87.5%); distinct (paper, link) pairs 520, of which 89 still not found. Largest paper among the mentions still not found: PMC10541796 with 10 of 95.

## Set A (mentions)

| Class | Cases |
|---|---|
| check_artefact | 5 |
| generic_or_truncated | 6 |
| built_from_identifier | 11 |
| copy_error | 0 |
| only_in_supplement_or_figure | 0 |
| address_added | 8 |
| fabricated | 0 |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 5 |
| Generic, cut or derivable from the paper | 17 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 8 |

Unsupported: 8 of 30 (26.7%, Wilson 14.2 to 44.4%) of 119 not-found mentions; scaled to all 761: 4.2% (2.2 to 7.0%). Cases come from 18 papers.

## Set B (distinct pairs)

| Class | Cases |
|---|---|
| check_artefact | 5 |
| generic_or_truncated | 4 |
| built_from_identifier | 10 |
| copy_error | 0 |
| only_in_supplement_or_figure | 0 |
| address_added | 8 |
| fabricated | 3 |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 5 |
| Generic, cut or derivable from the paper | 14 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 11 |

Unsupported: 11 of 30 (36.7%, Wilson 21.9 to 54.5%) of 89 not-found distinct pairs; scaled to all 520: 6.3% (3.7 to 9.3%). Cases come from 19 papers.

## Set B on the 192 held-out papers

Distinct pairs 462, of which 86 not found. Unsupported: 10 of the 29 sampled pairs; scaled to all 462: 6.4% (3.7 to 9.8%).

## All cases

| Case | PMCID | Field | Item | Rule | Label | Note |
|---|---|---|---|---|---|---|
| A01 | PMC10483879 | model/availability | `https://doi.org/10.5281/zenodo.8190096` | check_artefact | built_from_identifier | doi.org link built from the Zenodo DOI 10.5281/zenodo.8190096 that the paper gives |
| A02 | PMC6629660 | dataset/availability | `https://www.ebi.ac.uk/ega/home` | fabricated | generic_or_truncated | Home page of the European Genome-phenome Archive, which the paper names with EGA accessions |
| A03 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/45/heart+disease` | fabricated | address_added | UCI page for the heart disease dataset; the paper names the UCI heart dataset but gives no address |
| A04 | PMC7035778 | optimization/config | `https://github.com/tbwxmu/SAMPN` | check_artefact | check_artefact | The address is in the paper text; the check missed it at a line break |
| A05 | PMC2275242 | dataset/availability | `https://mips.helmholtz-muenchen.de/genre/proj/yeast/` | fabricated | address_added | MIPS yeast page; the paper names MIPS but gives no address |
| A06 | PMC6214550 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/` | fabricated | generic_or_truncated | GEO home page; the paper names NCBI GEO and gives accessions |
| A07 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/154/` | fabricated | address_added | UCI page for the Bank Marketing dataset; the paper names it in its table but gives no address |
| A08 | PMC11340644 | model/availability | `https://anaconda.org/bioconda` | fabricated | address_added | Bioconda page; the paper text mentions bioconda only in a reviewer question and gives no address |
| A09 | PMC11340644 | model/availability | `https://anaconda.org/bioconda` | fabricated | address_added | Bioconda page; the paper text mentions bioconda only in a reviewer question and gives no address |
| A10 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set` | fabricated | address_added | UCI page for the Real Estate dataset; the paper names it in its table but gives no address |
| A11 | PMC7352871 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE47185` | built_from_identifier | built_from_identifier | GEO link built from accession GSE47185, which the paper gives |
| A12 | PMC9757591 | model/availability | `https://github.com/BV-BRC-dependencies/zou-plasmid-prediction` | check_artefact | check_artefact | The address is in the paper; the hyphen in BV-BRC-dependencies was lost at a line break |
| A13 | PMC10762911 | optimization/config | `https://github.com/YihePang/DisoFLAG` | check_artefact | check_artefact | The address is in the paper text |
| A14 | PMC11659981 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115469` | built_from_identifier | built_from_identifier | GEO link built from accession GSE115469, which the paper gives |
| A15 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD006257` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD006257, which the paper gives |
| A16 | PMC6495231 | dataset/availability | `https://www.ebi.ac.uk/ena/browser/view/ERP110592` | built_from_identifier | built_from_identifier | ENA link built from accession ERP110592, which the paper gives |
| A17 | PMC5113897 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GDS4467` | built_from_identifier | built_from_identifier | GEO link built from accession GDS4467, which the paper gives |
| A18 | PMC5113897 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GDS4477` | built_from_identifier | built_from_identifier | GEO link built from accession GDS4477, which the paper gives |
| A19 | PMC7406221 | dataset/availability | `https://www.ncbi.nlm.nih.gov/sra/SRP130967` | built_from_identifier | built_from_identifier | SRA link built from accession SRP130967, which the paper gives |
| A20 | PMC10762911 | model/availability | `http://bliulab.net/DisoFLAG/` | check_artefact | check_artefact | The address is in the paper text |
| A21 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD002694` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD002694, which the paper gives |
| A22 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/1/abalone` | fabricated | address_added | UCI page for the Abalone dataset; the paper names it in its table but gives no address |
| A23 | PMC10659119 | dataset/availability | `https://www.softwareheritage.org` | generic_or_truncated | generic_or_truncated | Home page of Software Heritage, whose archive address the paper gives |
| A24 | PMC5113897 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GDS4470` | built_from_identifier | built_from_identifier | GEO link built from accession GDS4470, which the paper gives |
| A25 | PMC2275242 | dataset/availability | `https://thebiogrid.org/` | fabricated | generic_or_truncated | Home page of BioGRID, which the paper names as its data source |
| A26 | PMC10483879 | dataset/provenance | `https://www.mobidb.org/` | check_artefact | check_artefact | The address is in the paper text |
| A27 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD005041` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD005041, which the paper gives |
| A28 | PMC12530094 | dataset/availability | `https://gigadb.org](https://gigadb.org` | fabricated | generic_or_truncated | GigaDB home page in Markdown link syntax; the paper names GigaDB |
| A29 | PMC8100172 | model/availability | `https://www.cellclassifier.org` | generic_or_truncated | generic_or_truncated | The paper gives www.cellclassifier.org without the scheme |
| A30 | PMC11659981 | dataset/availability | `https://www.cancer.gov/about-nci/organization/ccg/research/structural-` | fabricated | address_added | NCI page about TCGA; the paper names TCGA but gives no address |
| B01 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/320/student+performance` | fabricated | address_added | UCI page for the Student Performance dataset; the paper names it in its table but gives no address |
| B02 | PMC8545175 | dataset/availability | `https://arxiv.org/abs/2003.13865` | built_from_identifier | built_from_identifier | arXiv link built from arXiv:2003.13865, which the paper cites |
| B03 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/45/heart+disease` | fabricated | address_added | UCI page for the heart disease dataset; the paper names the UCI heart dataset but gives no address |
| B04 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD000409` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD000409, which the paper gives |
| B05 | PMC7352871 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE30122` | built_from_identifier | built_from_identifier | GEO link built from accession GSE30122, which the paper gives |
| B06 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/402/blood+transfusion+service+data` | fabricated | fabricated | The paper cites only the home page of the UCI repository; the blood transfusion dataset is not named in it |
| B07 | PMC11899596 | dataset/availability | `https://www.humanconnectome.org/study/WU-Minn_HCP_1200` | fabricated | address_added | Page for the WU-Minn HCP 1200 release; the paper names the release and gives another page of the same site |
| B08 | PMC11959188 | model/availability | `https://zenodo.org/` | fabricated | generic_or_truncated | Zenodo home page; the paper gives a DOI that it calls a Zenodo DOI |
| B09 | PMC11340644 | model/availability | `https://anaconda.org/bioconda` | fabricated | address_added | Bioconda page; the paper text mentions bioconda only in a reviewer question and gives no address |
| B10 | PMC9757591 | dataset/availability | `https://www.bv-brc.org/` | check_artefact | check_artefact | The address is in the paper; the check missed it because of a line break |
| B11 | PMC11659981 | dataset/availability | `https://zenodo.org` | fabricated | generic_or_truncated | Bare Zenodo home page; the paper deposits data and code on Zenodo (DOI 10.5281/zenodo.12092871) |
| B12 | PMC12532322 | dataset/availability | `https://support.10xgenomics.com/single-cell-multiome-atac-gex/datasets` | check_artefact | check_artefact | The address is in the paper; the PDF text lost a dot and added spaces |
| B13 | PMC6495231 | dataset/availability | `https://www.ebi.ac.uk/ena/browser/view/ERP106495` | built_from_identifier | built_from_identifier | ENA link built from accession ERP106495, which the paper gives |
| B14 | PMC6629660 | dataset/availability | `https://www.ebi.ac.uk/ega/home` | fabricated | generic_or_truncated | Home page of the European Genome-phenome Archive, which the paper names with EGA accessions |
| B15 | PMC11878767 | dataset/availability | `https://www.gigadb.org/` | generic_or_truncated | generic_or_truncated | GigaDB home page; the paper names GigaDB |
| B16 | PMC10659119 | dataset/availability | `https://www.nature.com/articles/s41598-023-30094-6#Sec13` | fabricated | fabricated | Link to a Scientific Reports article page; nature.com does not occur in the paper text |
| B17 | PMC11659981 | dataset/availability | `https://figshare.com/s/00000000000000000000` | fabricated | fabricated | Placeholder figshare address with zeros; the paper names no figshare deposit |
| B18 | PMC6495231 | dataset/availability | `https://www.ebi.ac.uk/ena/browser/view/ERP110592` | built_from_identifier | built_from_identifier | ENA link built from accession ERP110592, which the paper gives |
| B19 | PMC6214550 | model/availability | `https://zenodo.org/record/1294110` | built_from_identifier | built_from_identifier | Zenodo record link built from DOI 10.5281/zenodo.1294110, which the paper gives |
| B20 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/1/abalone` | fabricated | address_added | UCI page for the Abalone dataset; the paper names it in its table but gives no address |
| B21 | PMC6036478 | optimization/config | `https://cran.r-project.org/web/packages/e1071/` | built_from_identifier | check_artefact | The address is in the paper; the PDF text uses a non-breaking hyphen in r-project |
| B22 | PMC8469072 | dataset/availability | `https://doi.org/10.1038/s41597-020-00627-5` | fabricated | address_added | A Scientific Data DOI for the second dataset; the paper points to a reference but gives no DOI |
| B23 | PMC12532322 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162170` | built_from_identifier | built_from_identifier | GEO link built from accession GSE162170, which the paper gives |
| B24 | PMC11659981 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162170` | built_from_identifier | built_from_identifier | GEO link built from accession GSE162170, which the paper gives |
| B25 | PMC9757591 | optimization/config | `https://github.com/BV-BRC-dependencies/zou-plasmid-prediction` | check_artefact | check_artefact | The address is in the paper; the hyphen in BV-BRC-dependencies was lost at a line break |
| B26 | PMC11659981 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115469` | built_from_identifier | built_from_identifier | GEO link built from accession GSE115469, which the paper gives |
| B27 | PMC7352871 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99339` | built_from_identifier | built_from_identifier | GEO link built from accession GSE99339, which the paper gives |
| B28 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/491/residential+building+data+set` | fabricated | address_added | UCI page for the Residential Building dataset; the paper names it in its table but gives no address |
| B29 | PMC2660303 | dataset/availability | `http://www.biomedcentral.com/content/supplementary/1471-2105-10-25-S5.` | check_artefact | check_artefact | The address is in the paper; the hyphen in 1471-2105 was lost at a line break |
| B30 | PMC2275242 | dataset/availability | `https://genome-www5.stanford.edu/` | fabricated | address_added | Stanford genome server; the paper names the Stanford Microarray Database but gives no address |
