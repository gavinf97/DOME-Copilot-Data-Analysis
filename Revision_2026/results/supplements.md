# Supplement PDFs per paper

Counted from the paper folders (PDFs other than `<PMCID>_main.pdf`). Reviewer reports and revisions can sit among them in the 222 set, since that set was cleaned by a different script.

| Set | Papers | 0 supplement PDFs | 1 | 2 or more | Total supplement PDFs | Papers with no main PDF |
|---|---|---|---|---|---|---|
| 222 registry papers | 222 | 114 (51.4%) | 34 (15.3%) | 74 (33.3%) | 575 | 0 |
| 1,012 positives | 1012 | 823 (81.3%) | 127 (12.5%) | 62 (6.1%) | 311 | 0 |
| 1,012 negatives | 1012 | 912 (90.1%) | 81 (8.0%) | 19 (1.9%) | 145 | 6 |

Non-PDF files inside the paper folders: 0 (the only other file in each set folder is README.md).

## Non-PDF supplementary files left out

No download report TSVs (for example `positive_entries_status.tsv` or `*_TSV_Files/`) exist in the `Download_*` folders; they hold only the scripts, Dockerfiles, notebooks and the input PMCID lists. The count of non-PDF supplementary files left out cannot therefore be taken from a report. What the scripts show:

- `Download_Negative_1012_PDFs_PMCID_Full_Text_and_Supplementary` / `Download_1012_Negative_PMC_Full_Text_and_Supplementary.py`: keeps only extensions {'.pdf'}; removes supplement files whose names contain [r'review', r'comment', r'response', r'revision', r'original', r'author', r'letter', r'correction'].
- `Download_Positive_1012_PDFs_PMCID_Full_Text_and_Supplementary` / `Download_1012_Positive_PMC_Full_Text_and_Supplementary.py`: keeps only extensions {'.pdf'}; removes supplement files whose names contain [r'review', r'comment', r'response', r'revision', r'original', r'author', r'letter', r'correction'].

Supplementary packages are downloaded as archives from the NCBI OA service and only `.pdf` entries are extracted, so Excel, CSV, Word, zip and text supplements were dropped without a record. Recounting them needs a fresh query of the OA service (not done here).
