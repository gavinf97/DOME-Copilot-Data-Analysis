# Metadata of the 222 Registry papers

- `DOME_Registry_222_Metadata.tsv`: title, authors, journal, year, PMID, PMCID and DOI of each paper.
- `dataset_pmcids.csv`: the PMCIDs, input of the first script.
- `fetch_dataset_metadata.py`: fetches the metadata from Europe PMC, then from NCBI for missing fields. Run it from this folder.
- `update_metadata_jsons.py`: writes the metadata into the drafts in `Copilot_Processed_Datasets_JSON/*_Updated_Metadata`. Run it from the repository root.
- `qc_metadata_update.py`: checks that only the publication fields changed. Run it from the repository root.
