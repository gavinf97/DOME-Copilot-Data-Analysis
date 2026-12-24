# Text similarity between the final drafts and the human entries

192 held-out papers, 3,794 pairs of texts (a pair needs text on both sides). Each draft is compared with the human entry of the same paper.

| Metric | Mean | SD | Field means | Field lower quartiles | Field upper quartiles | AlphaFold 2 paper |
|---|---|---|---|---|---|---|
| BLEU | 0.015 | 0.042 | 0.000 to 0.076 | 0.000 to 0.000 | 0.000 to 0.163 | 0.015 |
| ROUGE-L | 0.113 | 0.106 | 0.071 to 0.192 | 0.000 to 0.095 | 0.108 to 0.308 | 0.125 |
| METEOR | 0.139 | 0.118 | 0.086 to 0.225 | 0.000 to 0.102 | 0.121 to 0.333 | 0.142 |
| BERTScore | 0.423 | 0.101 | 0.364 to 0.471 | 0.301 to 0.416 | 0.403 to 0.590 | 0.493 |

## BERTScore by field

| Field | Papers | Mean | SD | Q1 | Median | Q3 |
|---|---|---|---|---|---|---|
| dataset/availability | 191 | 0.453 | 0.134 | 0.351 | 0.411 | 0.558 |
| dataset/provenance | 192 | 0.449 | 0.093 | 0.384 | 0.448 | 0.507 |
| dataset/redundancy | 172 | 0.417 | 0.115 | 0.328 | 0.441 | 0.498 |
| dataset/splits | 184 | 0.452 | 0.096 | 0.391 | 0.452 | 0.510 |
| evaluation/availability | 177 | 0.381 | 0.074 | 0.325 | 0.368 | 0.445 |
| evaluation/comparison | 181 | 0.401 | 0.118 | 0.325 | 0.394 | 0.469 |
| evaluation/confidence | 167 | 0.364 | 0.090 | 0.301 | 0.365 | 0.418 |
| evaluation/measure | 189 | 0.453 | 0.110 | 0.385 | 0.443 | 0.525 |
| evaluation/method | 192 | 0.444 | 0.089 | 0.382 | 0.452 | 0.500 |
| model/availability | 185 | 0.470 | 0.134 | 0.352 | 0.447 | 0.590 |
| model/duration | 164 | 0.389 | 0.094 | 0.325 | 0.376 | 0.439 |
| model/interpretability | 187 | 0.406 | 0.086 | 0.336 | 0.407 | 0.474 |
| model/output | 191 | 0.408 | 0.096 | 0.345 | 0.391 | 0.465 |
| optimization/algorithm | 191 | 0.469 | 0.086 | 0.416 | 0.471 | 0.522 |
| optimization/config | 181 | 0.408 | 0.117 | 0.337 | 0.403 | 0.469 |
| optimization/encoding | 178 | 0.471 | 0.121 | 0.404 | 0.467 | 0.538 |
| optimization/features | 184 | 0.439 | 0.079 | 0.400 | 0.442 | 0.476 |
| optimization/fitting | 154 | 0.398 | 0.110 | 0.301 | 0.416 | 0.487 |
| optimization/meta | 191 | 0.371 | 0.071 | 0.335 | 0.361 | 0.403 |
| optimization/parameters | 174 | 0.425 | 0.099 | 0.356 | 0.429 | 0.492 |
| optimization/regularization | 169 | 0.422 | 0.105 | 0.379 | 0.439 | 0.493 |
