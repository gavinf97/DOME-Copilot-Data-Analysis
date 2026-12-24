# Paper text cache (pdftotext, plain mode)

Text of the main PDF followed by each supplement PDF under `=== SUPPLEMENT: <filename> ===`, in `raw/text/<set>/<PMCID>.txt` (git-ignored). Pages are counted from form feeds. A failure is a non-zero exit, a timeout, or a PDF with under 50 characters of text (no text layer).

| Set | Papers | Characters, median [IQR] | Median pages | Papers with supplement PDFs | Supplement PDFs | Papers without main PDF | PDF failures |
|---|---|---|---|---|---|---|---|
| 222 registry papers | 222 | 64,673 [47,974, 173,198] | 19 | 108 | 575 | 0 | 15 |

## Failures

| Set | PMCID | File | Error |
|---|---|---|---|
| 222 | PMC10653424 | pcbi.1011563.s001.pdf | no text layer |
| 222 | PMC10653424 | pcbi.1011563.s002.pdf | no text layer |
| 222 | PMC10776382 | 41592_2023_2086_MOESM1_ESM.pdf | no text layer |
| 222 | PMC5120500 | 12864_2016_3289_MOESM4_ESM.pdf | no text layer |
| 222 | PMC6436896 | elife-39397-supp1.pdf | no text layer |
| 222 | PMC6436896 | elife-39397-supp2.pdf | no text layer |
| 222 | PMC6436896 | elife-39397-supp3.pdf | no text layer |
| 222 | PMC7297119 | supp_074161.119_Supplemental_Fig_2.pdf | no text layer |
| 222 | PMC7297119 | supp_074161.119_Supplemental_Fig_3.pdf | no text layer |
| 222 | PMC7297119 | supp_074161.119_Supplemental_Fig_7.pdf | no text layer |
| 222 | PMC7297119 | supp_074161.119_Supplemental_Fig_9.pdf | no text layer |
| 222 | PMC8100175 | 41467_2021_22869_MOESM3_ESM.pdf | no text layer |
| 222 | PMC8225676 | 41467_2021_24150_MOESM5_ESM.pdf | no text layer |
| 222 | PMC8295265 | 41467_2021_24773_MOESM3_ESM.pdf | no text layer |
| 222 | PMC9329459 | 41467_2022_32007_MOESM2_ESM.pdf | no text layer |
