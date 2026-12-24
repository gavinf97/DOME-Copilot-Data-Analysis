# Corpus ID check: Registry entries against the 222-paper list

Script: `stats/corpus_ids.py`. Reference: `Datasets_Metadata/DOME_Registry_222_Metadata.tsv`. Human side: `DOME_Registry_Human_Reviews_258_20260205.json`, each paper's entry found by its PMCID, as the judges script does. DOIs are compared after trimming, lowercasing and removing a doi.org prefix.

| Check | Papers | Of |
|---|---|---|
| Distinct PMCIDs in the list | 222 | 222 |
| Registry entry found by PMCID | 222 | 222 |
| More than one Registry entry for the PMCID | 0 | 222 |
| PMCID equal | 222 | 222 |
| PMID equal | 222 | 222 |
| DOI equal | 222 | 222 |
| DOI equal with no change at all | 222 | 222 |
| PMCID, PMID and DOI all equal | 222 | 222 |
| Final system output file present | 222 | 222 |
| PDF folder present | 222 | 222 |

The Registry file holds 258 entries; 30 of them have no PMCID and cannot be matched to a paper, and 6 have a PMCID outside the 222 (PMC11897427, PMC12262795, PMC12690466, PMC12824728, PMC4507953, PMC6902683).

No mismatch: every one of the 222 papers has one Registry entry with the same PMCID, PMID and DOI.
