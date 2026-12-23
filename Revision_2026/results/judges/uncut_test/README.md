# Cut test: the 52 papers cut at 200,000 characters

The study cut each paper's text at 200,000 characters. The cut hit 52 of the 222 papers, always in the supplements, never in the main text.
Every call on those papers by DeepSeek V4 Flash and GLM 5.3 Flash (64 per judge, AlphaFold repeated-run scoring left out) was made again twice, with the same prompt, pair and order: with the full text (full/) and with the same cut (control/, rerun noise). GPT-5.6 Luna was not rerun.
256 calls, 0 failures, 1.44 USD, 23 Dec 2026. Code: judges/uncut_test.py, uncut_stats.py, uncut_reanalyse.py.

Result: no reported result changes.
- Verdict shares move by at most 2.4 points with the full text, about as much as the rerun with the cut. No paired test is significant after Holm correction (stats.md).
- analyse.py rerun with the full-text verdicts swapped in (reanalysis/full): held-out majority Copilot better 59.2% -> 59.3%, sufficiency 75.4% -> 75.4%, unsupported claims (mean of 3 judges) Copilot 22.3% -> 22.3%, human 22.9% -> 22.8%. No per-field sign test crosses 0.05.
- Agreement with Gavin (30 papers): majority linear kappa 0.327 -> 0.314 (rerun with cut 0.321), judges 0.21 to 0.28 -> 0.21 to 0.27.
- DeepSeek Flash changed a verdict a little more often with the full text than on a rerun (18.1% vs 15.0% of fields, McNemar p = 0.006), with no direction in the outcomes. GLM Flash: 19.9% both ways.
reanalysis/orig reproduces numbers_judges.tsv exactly (spend lines aside), which checks the method.
