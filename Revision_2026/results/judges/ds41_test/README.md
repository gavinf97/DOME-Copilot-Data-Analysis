# DeepSeek judge with low reasoning (23 Dec 2026)

The first DeepSeek judge, DeepSeek V4 Flash, ran with reasoning off. The other two judges ran with minimal reasoning. DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1214`, Cohere fp8, reasoning effort low, temperature 0) was tested on the 60 prototype calls of the 30 reviewed papers (`ds41_test.py`).

It changed every measure significantly (paired Wilcoxon over papers, Holm p < 0.05):

| Measure | V4 Flash, reasoning off | V4.1 Flash, low reasoning |
|---|---|---|
| Copilot better | 38.3% | 58.2% |
| Ties | 30.8% | 17.9% |
| Unsupported claim, Copilot answer | 15.2% | 35.3% |
| Unsupported claim, human entry | 5.0% | 25.2% |
| Same verdict in both orders | 65.1% | 84.1% |

Agreement with the curator was unchanged: linear weighted kappa 0.238 and 0.229, change −0.009 (95% CI −0.085 to 0.062).

All DeepSeek calls were then redone with V4.1 Flash: the held-out papers (192 calls), the final system on the 30 papers (60) and the AlphaFold reruns (10). `adopt_ds41.py` put them into `../verdicts.csv` in place of the V4 Flash rows. The V4 Flash rows are kept only outside the repository (`Revision_2026/archive/`, not tracked) and in `../ledger.csv` for the money record.

Files:
- `verdicts.csv`: the V4.1 Flash verdicts.
- `summary.json`: the test above.
- `reanalysis/orig`: analyse.py rerun on the verdicts as they were before the swap. It reproduces the old numbers, which checks the method.
