# Links not found in the paper text, 222 Registry papers: labels by an AI assistant, not verified by hand

Mentions 951; found word for word 786 (82.6%); after removing invisible characters 810 (85.2%); distinct (paper, link) pairs 662, of which 131 still not found. Largest paper among the mentions still not found: PMC10673642 with 12 of 141.

## Set A (mentions)

| Class | Cases |
|---|---|
| check_artefact | 8 |
| generic_or_truncated | 6 |
| built_from_identifier | 10 |
| copy_error | 0 |
| only_in_supplement_or_figure | 0 |
| address_added | 5 |
| fabricated | 1 |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 8 |
| Generic, cut or derivable from the paper | 16 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 6 |

Unsupported: 6 of 30 (20.0%, Wilson 9.5 to 37.3%) of 165 not-found mentions; scaled to all 951: 3.5% (1.6 to 6.5%). Cases come from 23 papers.

## Set B (distinct pairs)

| Class | Cases |
|---|---|
| check_artefact | 5 |
| generic_or_truncated | 8 |
| built_from_identifier | 9 |
| copy_error | 0 |
| only_in_supplement_or_figure | 0 |
| address_added | 3 |
| fabricated | 5 |

| Group | Cases |
|---|---|
| In the paper, missed by the check | 5 |
| Generic, cut or derivable from the paper | 17 |
| Only in a supplement or figure | 0 |
| Unsupported (likely fabrication) | 8 |

Unsupported: 8 of 30 (26.7%, Wilson 14.2 to 44.4%) of 131 not-found distinct pairs; scaled to all 662: 5.3% (2.8 to 8.8%). Cases come from 23 papers.

## Set B on the 192 held-out papers

Distinct pairs 593, of which 126 not found. Unsupported: 7 of the 27 sampled pairs; scaled to all 593: 5.5% (2.8 to 9.5%).

## All cases

| Case | PMCID | Field | Item | Rule | Label | Note |
|---|---|---|---|---|---|---|
| A01 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+diagnos` | fabricated | address_added | UCI page for the Breast Cancer dataset; the paper names it in its table but gives no address |
| A02 | PMC10646871 | model/availability | `https://bio.tools/` | generic_or_truncated | generic_or_truncated | Home page of bio.tools, which the paper names |
| A03 | PMC6091426 | model/availability | `http://github.com/rdk/p2rank` | check_artefact | check_artefact | The address is in the paper text |
| A04 | PMC7406221 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109174` | built_from_identifier | built_from_identifier | GEO link built from accession GSE109174, which the paper gives |
| A05 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set` | fabricated | address_added | UCI page for the Real Estate dataset; the paper names it in its table but gives no address |
| A06 | PMC11653894 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD043300` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD043300, which the paper gives |
| A07 | PMC11659981 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115469` | built_from_identifier | built_from_identifier | GEO link built from accession GSE115469, which the paper gives |
| A08 | PMC10673642 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133` | built_from_identifier | built_from_identifier | GEO link built from accession GSE84133, which the paper gives |
| A09 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/320/student+performance` | fabricated | address_added | UCI page for the Student Performance dataset; the paper names it in its table but gives no address |
| A10 | PMC11340644 | model/availability | `https://pypi.org/` | fabricated | generic_or_truncated | Home page of PyPI, where the authors say in the review file that the package is distributed |
| A11 | PMC11878767 | dataset/availability | `https://www.gigadb.org/` | generic_or_truncated | generic_or_truncated | GigaDB home page; the paper names GigaDB |
| A12 | PMC6495231 | dataset/availability | `https://www.ebi.ac.uk/ena/browser/view/ERP110592` | built_from_identifier | built_from_identifier | ENA link built from accession ERP110592, which the paper gives |
| A13 | PMC7068237 | dataset/availability | `https://cancer.gov/tcga` | generic_or_truncated | generic_or_truncated | The paper gives cancer.gov/tcga without the scheme |
| A14 | PMC11629979 | dataset/availability | `https://workflowhub.eu/` | generic_or_truncated | generic_or_truncated | Home page of WorkflowHub, whose DOI the paper gives |
| A15 | PMC10673642 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE45719` | built_from_identifier | built_from_identifier | GEO link built from accession GSE45719, which the paper gives |
| A16 | PMC10762911 | dataset/availability | `http://bliulab.net/DisoFLAG/` | check_artefact | check_artefact | The address is in the paper text |
| A17 | PMC6629660 | dataset/availability | `https://www.ebi.ac.uk/ega/home` | fabricated | generic_or_truncated | Home page of the European Genome-phenome Archive, which the paper names with EGA accessions |
| A18 | PMC5930664 | model/availability | `https://github.com/gbgolding/crema` | generic_or_truncated | check_artefact | The address is in the paper; a space was added at a line break |
| A19 | PMC10483879 | dataset/provenance | `https://disprot.org/` | check_artefact | check_artefact | The address is in the paper text read by pypdf |
| A20 | PMC2275242 | dataset/availability | `https://genome-www5.stanford.edu/` | fabricated | address_added | Stanford genome server; the paper names the Stanford Microarray Database but gives no address |
| A21 | PMC7602301 | model/availability | `https://zhulab.ahu.edu.cn/m5CPr` | check_artefact | check_artefact | The address is in the paper text read by pypdf |
| A22 | PMC11878767 | model/availability | `https://www.gigadb.org/dataset/100764` | fabricated | fabricated | GigaDB page with a dataset number (100764) that the paper does not give; its own GigaDB dataset is 102633 |
| A23 | PMC11340644 | model/availability | `https://anaconda.org/bioconda` | fabricated | address_added | Bioconda page; the paper text mentions bioconda only in a reviewer question and gives no address |
| A24 | PMC9757591 | optimization/config | `https://github.com/BV-BRC-dependencies/zou-plasmid-prediction` | check_artefact | check_artefact | The address is in the paper; the hyphen in BV-BRC-dependencies was lost at a line break |
| A25 | PMC11238428 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182409` | built_from_identifier | built_from_identifier | GEO link built from accession GSE182409, which the paper gives |
| A26 | PMC5113897 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GDS4477` | built_from_identifier | built_from_identifier | GEO link built from accession GDS4477, which the paper gives |
| A27 | PMC7406221 | dataset/availability | `https://www.ncbi.nlm.nih.gov/sra/SRP130967` | built_from_identifier | built_from_identifier | SRA link built from accession SRP130967, which the paper gives |
| A28 | PMC2660303 | dataset/availability | `http://www.biomedcentral.com/content/supplementary/1471-2105-10-25-S4.` | check_artefact | check_artefact | The address is in the paper; the hyphen in 1471-2105 was lost at a line break |
| A29 | PMC7073919 | dataset/availability | `http://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE86474` | built_from_identifier | built_from_identifier | GEO link built from accession GSE86474, which the paper gives |
| A30 | PMC10762911 | dataset/availability | `https://github.com/YihePang/DisoFLAG` | check_artefact | check_artefact | The address is in the paper text |
| B01 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/491/residential+building+data+set` | fabricated | address_added | UCI page for the Residential Building dataset; the paper names it in its table but gives no address |
| B02 | PMC10673642 | dataset/availability | `http://gigadb.org/dataset/100673` | fabricated | fabricated | GigaDB page with a dataset number (100673) that the paper does not give; its own GigaDB dataset is 102454 |
| B03 | PMC7352871 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99339` | built_from_identifier | built_from_identifier | GEO link built from accession GSE99339, which the paper gives |
| B04 | PMC10659119 | dataset/availability | `https://www.softwareheritage.org` | generic_or_truncated | generic_or_truncated | Home page of Software Heritage, whose archive address the paper gives |
| B05 | PMC10684096 | model/availability | `https://www.protocols.io/view/set-up-biodata-resource-inventory-in-goo` | check_artefact | check_artefact | Found word for word in the pypdf text; the pdftotext text breaks the link after 36 characters |
| B06 | PMC7845959 | optimization/config | `https://gitlab.com/mgarciat/genome-wide-prediction-of-topoisomerase-ii` | check_artefact | check_artefact | The address is in the paper; a hyphen was lost at a line break |
| B07 | PMC10821710 | dataset/availability | `https://github.com/MMV-Lab/mmv_im2im/tree/main/paper_configs/prepare_d` | check_artefact | check_artefact | The address is in the paper; the PDF text lost the letters fi |
| B08 | PMC10659119 | dataset/availability | `https://www.nature.com/articles/s41598-023-30094-6#Sec13` | fabricated | fabricated | Link to a Scientific Reports article page; nature.com does not occur in the paper text |
| B09 | PMC6214550 | model/availability | `https://zenodo.org/record/1294110` | built_from_identifier | built_from_identifier | Zenodo record link built from DOI 10.5281/zenodo.1294110, which the paper gives |
| B10 | PMC10541796 | dataset/availability | `https://archive.ics.uci.edu/dataset/2/adult` | fabricated | fabricated | The paper cites only the home page of the UCI repository; the Adult dataset is not named in it |
| B11 | PMC7721480 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41613` | built_from_identifier | built_from_identifier | GEO link built from accession GSE41613, which the paper gives |
| B12 | PMC10673642 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75688` | built_from_identifier | built_from_identifier | GEO link built from accession GSE75688, which the paper gives |
| B13 | PMC11340644 | model/availability | `https://anaconda.org/bioconda` | fabricated | address_added | Bioconda page; the paper text mentions bioconda only in a reviewer question and gives no address |
| B14 | PMC2660303 | dataset/availability | `http://www.biomedcentral.com/content/supplementary/1471-2105-10-25-S5.` | check_artefact | check_artefact | The address is in the paper; the hyphen in 1471-2105 was lost at a line break |
| B15 | PMC4606520 | model/availability | `http://www.cs.waikato.ac.nz/~ml/weka/index.html` | fabricated | check_artefact | The address is in the paper; the PDF text uses another tilde character |
| B16 | PMC12087453 | dataset/availability | `https://gigadb.org/` | fabricated | generic_or_truncated | GigaDB home page; the paper names GigaDB |
| B17 | PMC12365963 | dataset/availability | `https://dome-science.org/` | fabricated | fabricated | dome-science.org does not occur in the paper; the paper gives another address for the DOME Registry |
| B18 | PMC6242780 | dataset/availability | `https://www.ebi.ac.uk/pride/archive/projects/PXD002694` | built_from_identifier | built_from_identifier | PRIDE link built from accession PXD002694, which the paper gives |
| B19 | PMC10673642 | dataset/availability | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85241` | built_from_identifier | built_from_identifier | GEO link built from accession GSE85241, which the paper gives |
| B20 | PMC2275242 | dataset/availability | `https://mips.helmholtz-muenchen.de/` | fabricated | generic_or_truncated | Home page of MIPS, which the paper names as its data source |
| B21 | PMC10646871 | model/availability | `https://bio.tools/` | generic_or_truncated | generic_or_truncated | Home page of bio.tools, which the paper names |
| B22 | PMC10673642 | dataset/availability | `https://www.ebi.ac.uk/arrayexpress/experiments/E-MTAB-5061/` | built_from_identifier | built_from_identifier | ArrayExpress link built from accession E-MTAB-5061, which the paper gives |
| B23 | PMC6495231 | dataset/availability | `https://www.ebi.ac.uk/ena/browser/view/ERP106495` | built_from_identifier | built_from_identifier | ENA link built from accession ERP106495, which the paper gives |
| B24 | PMC12087453 | dataset/availability | `https://www.metabolomicsworkbench.org/` | fabricated | generic_or_truncated | Home page of the Metabolomics Workbench, which the paper names with a study ID |
| B25 | PMC11899596 | dataset/availability | `https://www.humanconnectome.org/study/WU-Minn_HCP_1200` | fabricated | address_added | Page for the WU-Minn HCP 1200 release; the paper names the release and gives another page of the same site |
| B26 | PMC10483879 | dataset/availability | `https://zenodo.org/record/8190096` | built_from_identifier | built_from_identifier | Zenodo record built from the DOI 10.5281/zenodo.8190096, which the paper gives |
| B27 | PMC2275242 | dataset/availability | `https://thebiogrid.org/` | fabricated | generic_or_truncated | Home page of BioGRID, which the paper names as its data source |
| B28 | PMC11816797 | dataset/availability | `https://www.dome-registry.org/` | fabricated | fabricated | dome-registry.org does not occur in the paper; the paper gives another address for the DOME Registry |
| B29 | PMC7068237 | dataset/availability | `https://cancer.gov/tcga` | generic_or_truncated | generic_or_truncated | The paper gives cancer.gov/tcga without the scheme |
| B30 | PMC11423353 | model/availability | `https://gigadb.org/` | fabricated | generic_or_truncated | GigaDB home page; the paper names GigaDB |
