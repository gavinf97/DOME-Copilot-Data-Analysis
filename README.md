# DOME Copilot data and analysis

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Data DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25614959-blue.svg)](https://doi.org/10.5281/zenodo.25614959)

Data preparation, figures and analysis code for the paper "DOME Copilot: A resource to automate transparent reporting of artificial intelligence methods".

DOME Copilot reads the PDF of an AI methods paper and drafts a report on its data, optimization, model and evaluation, following the [DOME Recommendations](https://dome-ml.org). The benchmark is 222 papers with a human entry in the [DOME Registry](https://registry.dome-ml.org): 30 development papers and 192 held-out papers.

## Where each result comes from

| Result in the paper | Folder |
|---|---|
| Growth of AI publications in Europe PMC (Figure 1) | [EPMC_growth_graph](EPMC_growth_graph/) |
| Workflow, ecosystem and result figures | [Analysis/figures](Analysis/figures/) |
| Manual review of 30 papers (Supplementary B) | [Human_30_Copilot_vs_Human_Evaluations_Interface](Human_30_Copilot_vs_Human_Evaluations_Interface/), [Analysis/rerate](Analysis/rerate/), [Analysis/stats](Analysis/stats/) |
| AlphaFold 2 expert case (Supplementary B.6) | [AlphaFold2_Copilot_v2_vs_Human_Evaluation](AlphaFold2_Copilot_v2_vs_Human_Evaluation/) |
| Three LLM judges (Supplementary C) | [Analysis/judges](Analysis/judges/), [results](Analysis/results/judges/) |
| Text similarity (Supplementary D) | [Analysis/results/similarity](Analysis/results/similarity/) |
| Repeated runs (Supplementary E.1 and E.2) | [Analysis/rerun](Analysis/rerun/), [ten runs on AlphaFold 2](Analysis/results/rerun/), [ten runs on each of 30 papers](Analysis/results/repeat/) |
| Answer format, links and text extraction (Supplementary E.3 to E.5) | [Analysis/stats](Analysis/stats/), [Analysis/results](Analysis/results/) |

[Analysis/README.md](Analysis/README.md) gives the commands. [Analysis/numbers.tsv](Analysis/numbers.tsv) lists each computed number with its script and result file.

In file names, `v0` is the first development prototype and `v2` is the final system.

## Data

- `DOME_Registry_Human_Reviews_258_20260205.json`: 258 human Registry entries, 222 of which form the benchmark.
- [Copilot_Processed_Datasets_JSON](Copilot_Processed_Datasets_JSON/): the DOME Copilot drafts for the 222 papers.
- [Datasets_Metadata](Datasets_Metadata/): title, journal, year and identifiers of the 222 papers.
- [Download_DOME_Registry_222_PDFs_PMCID_Full_Text_and_Supplementary](Download_DOME_Registry_222_PDFs_PMCID_Full_Text_and_Supplementary/): downloads the article PDFs from PubMed Central. The PDFs of the 222 papers are not in this repository.

The study data are archived on Zenodo: **[10.5281/zenodo.25614959](https://doi.org/10.5281/zenodo.25614959)**. [croissant_metadata.json](croissant_metadata.json) describes them in the [Croissant](https://mlcommons.org/croissant/) format.

## Tools

- [DOI_to_Metadata_Tool](DOI_to_Metadata_Tool/): publication metadata from a DOI.
- [DOME_TSV_JSON_Converter_Tool](DOME_TSV_JSON_Converter_Tool/): converts Registry entries between TSV and JSON.
- [Copilot_Processed_Viewer_JSON](Copilot_Processed_Viewer_JSON/): a simple viewer for the drafts.

## Links

- DOME Copilot in the DOME Registry: https://registry.dome-ml.org/copilot
- DOME Copilot code: https://github.com/IFCA-Advanced-Computing/dome-copilot
- DOME Registry code: https://github.com/BioComputingUP/dome-registry
- DOME report of this work: https://registry.dome-ml.org/review/3koqekylfy
- Videos: [Registry interface](https://www.youtube.com/watch?v=c6OVpb1urss) and [Gradio interface](https://www.youtube.com/watch?v=iIMjrchceGg) (also in [this repository](DOME_Copilot_v2_demo_video_20260330/))

## License

[CC BY 4.0](LICENSE.md). Contact: contact@dome-ml.org
