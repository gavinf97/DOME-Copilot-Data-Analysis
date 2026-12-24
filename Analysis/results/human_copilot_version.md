# Which Copilot version the rater saw

Source: `evaluation_results.tsv`, 30 papers x 27 fields = 810 rows. The Copilot text of each row is compared with the processed JSON of the first development prototype (v0) and the final system (v2), after collapsing white space.

| Rows | Equal to v0 only | Equal to v2 only | Equal to both | Equal to neither |
|---|---|---|---|---|
| 21 DOME fields (630) | 630 | 0 | 0 | 0 |
| 6 publication fields (180) | 57 | 3 | 20 | 100 |
| All rows (810) | 687 | 3 | 20 | 100 |

In the 21 DOME fields, 630 of 630 Copilot texts (100.0%) equal the first development prototype and 0 (0.0%) equal the final system. 0 equal neither version (in 0 papers).
