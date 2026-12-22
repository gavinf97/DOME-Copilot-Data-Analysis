# Paper text cache (pdftotext, plain mode)

Text of the main PDF followed by each supplement PDF under `=== SUPPLEMENT: <filename> ===`, in `raw/text/<set>/<PMCID>.txt` (git-ignored). Pages are counted from form feeds. A failure is a non-zero exit, a timeout, or a PDF with under 50 characters of text (no text layer).

| Set | Papers | Characters, median [IQR] | Median pages | Papers with supplement PDFs | Supplement PDFs | Papers without main PDF | PDF failures |
|---|---|---|---|---|---|---|---|
| 222 registry papers | 222 | 64,673 [47,974, 173,198] | 19 | 108 | 575 | 0 | 15 |
| 1,012 positives | 1012 | 49,272 [39,262, 63,507] | 13 | 189 | 311 | 0 | 14 |
| 1,012 negatives | 1012 | 53,339 [35,990, 75,328] | 13 | 100 | 145 | 6 | 1 |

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
| pos | PMC10611569 | 41684_2023_1268_MOESM2_ESM.pdf | no text layer |
| pos | PMC10709126 | mmc2.pdf | no text layer |
| pos | PMC10791584 | 41556_2023_1316_MOESM2_ESM.pdf | no text layer |
| pos | PMC10846766 | gox-12-e5599-s002.pdf | no text layer |
| pos | PMC10933352 | 43856_2024_472_MOESM2_ESM.pdf | no text layer |
| pos | PMC11148103 | 42003_2024_6332_MOESM4_ESM.pdf | no text layer |
| pos | PMC11319202 | 41588_2024_1831_MOESM2_ESM.pdf | no text layer |
| pos | PMC4879664 | mmc2.pdf | no text layer |
| pos | PMC6293604 | 13148_2018_591_MOESM2_ESM.pdf | no text layer |
| pos | PMC6293604 | 13148_2018_591_MOESM5_ESM.pdf | no text layer |
| pos | PMC7616866 | hcq-17-e010602-s003.pdf | no text layer |
| pos | PMC8821670 | 41537_2021_197_MOESM2_ESM.pdf | no text layer |
| pos | PMC8975993 | 41531_2022_288_MOESM7_ESM.pdf | no text layer |
| pos | PMC9586871 | 43018_2022_416_MOESM2_ESM.pdf | no text layer |
| neg | PMC10421878 | 41539_2023_177_MOESM2_ESM.pdf | no text layer |
