# Cut test: significance

52 papers, 128 calls, 2688 fields. Shares over fields; tests paired by paper (Wilcoxon signed-rank), Holm over the 18 tests of each column.

| Judge | Measure | Original | Rerun with cut | Full text | p full vs rerun (Holm) | p full vs original (Holm) | p rerun vs original |
|---|---|---|---|---|---|---|---|
| dsflash | copilot_better | 0.292 | 0.296 | 0.294 | 0.409 (1.000) | 0.928 (1.000) | 0.619 |
| dsflash | human_better | 0.422 | 0.437 | 0.432 | 0.808 (1.000) | 0.332 (1.000) | 0.192 |
| dsflash | sufficient | 0.484 | 0.475 | 0.481 | 0.968 (1.000) | 0.717 (1.000) | 0.480 |
| dsflash | preference | -0.130 | -0.141 | -0.138 | 0.497 (1.000) | 0.531 (1.000) | 0.953 |
| dsflash | unsupported_copilot | 0.144 | 0.170 | 0.148 | 0.330 (1.000) | 0.360 (1.000) | 0.044 |
| dsflash | unsupported_human | 0.048 | 0.060 | 0.042 | 0.098 (1.000) | 0.622 (1.000) | 0.086 |
| glmflash | copilot_better | 0.478 | 0.461 | 0.496 | 0.020 (0.326) | 0.158 (1.000) | 0.516 |
| glmflash | human_better | 0.381 | 0.388 | 0.361 | 0.019 (0.325) | 0.098 (1.000) | 0.453 |
| glmflash | sufficient | 0.576 | 0.577 | 0.609 | 0.048 (0.723) | 0.081 (1.000) | 0.785 |
| glmflash | preference | 0.097 | 0.073 | 0.135 | 0.018 (0.325) | 0.043 (0.772) | 0.343 |
| glmflash | unsupported_copilot | 0.299 | 0.260 | 0.250 | 0.896 (1.000) | 0.047 (0.794) | 0.056 |
| glmflash | unsupported_human | 0.297 | 0.288 | 0.294 | 0.453 (1.000) | 0.763 (1.000) | 0.226 |
| both | copilot_better | 0.385 | 0.378 | 0.395 | 0.352 (1.000) | 0.393 (1.000) | 0.861 |
| both | human_better | 0.401 | 0.412 | 0.396 | 0.178 (1.000) | 0.829 (1.000) | 0.199 |
| both | sufficient | 0.530 | 0.526 | 0.545 | 0.167 (1.000) | 0.410 (1.000) | 0.663 |
| both | preference | -0.017 | -0.034 | -0.001 | 0.195 (1.000) | 0.512 (1.000) | 0.479 |
| both | unsupported_copilot | 0.221 | 0.215 | 0.199 | 0.564 (1.000) | 0.688 (1.000) | 0.657 |
| both | unsupported_human | 0.173 | 0.174 | 0.168 | 0.547 (1.000) | 0.687 (1.000) | 0.862 |

Verdict changes against the original (McNemar on fields):

| Judge | Fields | Changed by full text | Changed by rerun with cut | Full only | Rerun only | p |
|---|---|---|---|---|---|---|
| dsflash | 1344 | 0.181 | 0.150 | 132 | 90 | 0.006 |
| glmflash | 1344 | 0.199 | 0.199 | 115 | 116 | 1.000 |
| both | 2688 | 0.190 | 0.174 | 247 | 206 | 0.060 |
