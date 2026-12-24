# Extraction check: Europe PMC XML vs PDF text

Papers: 30 of the 192-paper holdout (222 minus the 30 human-evaluated), random order with seed 20261221, first 30 that returned usable full-text XML (35 tried); the sample is pinned in the script. XML reference = paragraphs outside figures and tables, plus section titles (bibliography citation marks removed); tables = table cells. PDF text = the main PDF only. Token recall = multiset share of XML word tokens (\w+, lowercased) found in the PDF text. Sentences = XML paragraphs split at sentence ends, 20+ characters, found as an exact substring after NFKC, lowercasing and whitespace collapsing. Cells = non-empty XML table cells found as a substring after removing all whitespace. Hyphenation splits = line-end hyphen followed by a lowercase letter on the next line. Values are median [IQR] over papers, in %, except splits (count per paper).

| Measure | pypdf | pdftotext | pypdfium2 |
|---|---|---|---|
| Token recall, % | 98.4 [91.8, 99.2] | 99.6 [98.7, 99.8] | 98.5 [97.9, 99.2] |
| Token recall after joining hyphenated line breaks, % | 98.8 [91.8, 99.7] | 99.6 [98.7, 99.8] | 98.5 [97.9, 99.2] |
| Sentences found intact, % | 45.7 [17.9, 53.5] | 70.1 [64.6, 74.1] | 45.7 [38.7, 55.0] |
| Table cells found, % (all non-empty) | 100.0 [99.4, 100.0] | 100.0 [99.2, 100.0] | 100.0 [99.4, 100.0] |
| Table cells found, % (4+ characters) | 100.0 [99.3, 100.0] | 100.0 [99.2, 100.0] | 100.0 [99.3, 100.0] |
| Hyphenation splits per paper | 52 [2, 114] | 0 [0, 0] | 0 [0, 0] |
| Hyphenation splits, total | 1945 | 0 | 0 |

Papers without any table cells in the XML are left out of the cell rows. Papers used: PMC10659119, PMC6214550, PMC6457539, PMC10483879, PMC10783149, PMC7520974, PMC6036855, PMC7876317, PMC6664791, PMC12087453, PMC11299106, PMC12080225, PMC4315436, PMC7845959, PMC5976622, PMC11816797, PMC6732622, PMC8192578, PMC11734293, PMC2660303, PMC7493359, PMC8668950, PMC7648120, PMC10174551, PMC7237030, PMC5550971, PMC7794018, PMC6242780, PMC7751093, PMC10316696.
