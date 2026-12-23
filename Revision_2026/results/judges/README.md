# Three LLM judges

Three judges from three model families, none from Mistral (the system under test runs on Mistral), rate the same human vs Copilot pairs that Gavin rated, blind, then the final system against the human entries of the registry corpus. All three are small and fast model tiers. Code: Revision_2026/judges (run.py, spend.py, prompts.py, analyse.py).

## Judges and settings

- DeepSeek V4.1 Flash (`ds41low`): OpenRouter model `deepseek/deepseek-v4.1-flash-1214`, pinned to the endpoint cohere/fp8 (fp8) with allow_fallbacks false and require_parameters true; reasoning {'effort': 'low'}, temperature 0; JSON output; max_tokens 16000. List price per million tokens: 0.1 input, 0.0025 cached input, 0.5 output.
- GPT-5.6 Luna (`luna`): OpenRouter model `openai/gpt-5.6-luna`, pinned to the endpoint openai (unknown) with allow_fallbacks false and require_parameters true; reasoning {'effort': 'minimal'}; JSON output; max_tokens 6000. List price per million tokens: 0.2 input, 0.02 cached input, 1.2 output.
- GLM 5.3 Flash (`glmflash`): OpenRouter model `z-ai/glm-5.3-flash`, pinned to the endpoint wafer/us (nvfp4) with allow_fallbacks false and require_parameters true; reasoning {'effort': 'minimal'}, temperature 0; JSON output; max_tokens 16000. List price per million tokens: 0.042 input, 0.041 cached input, 0.184 output.

Pilot (3 papers, prototype vs human, one order): DeepSeek V4 Flash (superseded) 0.009064 USD, 40880 prompt and 1142 completion tokens per call, provider Cohere; GPT-5.6 Luna 0.035602 USD, 41196 prompt and 1307 completion tokens per call, provider OpenAI; GLM 5.3 Flash 0.010442 USD, 43708 prompt and 4050 completion tokens per call, provider Wafer. All replies parsed: True. Gate passed: True.

Gate refusals: the relevance gate refused 24 of the 222 registry papers in March 2026. A refusal is not a draft, so these papers were judged on drafts made with the same code and models and the gate switched off (results/gate_off/README.md, stage flash_gateoff). The gate itself is evaluated separately. Section 5b repeats the held-out result without these papers.

Gates: pilot (every reply parses, cost per call within 1.3 times the estimate in cost_estimate_flash.md); stage 2 only if, per judge, parse failures are at most 5%, the linear weighted kappa vs Gavin on the 28 valid papers is at least 0.05, and stage 1 cost is at most 1.3 times its projection.

Prompt: paper text first (pdftotext of main paper and supplements, cut at 200,000 characters), then the rules, then the 21 fields with their DOME questions and answers A and B stripped of Markdown. Sides are random per paper (seed 20261221); the source of each answer is never named and Gavin's comments are never shown. Four verdicts as in Table 2 (A_BETTER, B_BETTER, TIE_HIGH, TIE_LOW) plus unsupported_A and unsupported_B per field. Up to four attempts on a reply that fails validation or on an HTTP 429 rate limit.

Human side: for the prototype comparison, the exact values in Gavin's rating TSV for the 28 valid papers. For PMC2752621 and PMC3967921 the TSV human side is another paper's text, so their prototype comparison uses their own registry entry (the same source as the final-system comparison). For the final system, the published registry entry (DOME_Registry_Human_Reviews_258_20260205.json, matched by PMCID). Judge-based prototype results therefore cover all 30 papers (_p30). Gavin's ratings for those two papers were first made against the old human text; he re-rated both against their own registry entries on 22 Dec 2026 (Revision_2026/rerate), so agreement with Gavin also covers all 30 papers (_p30), and _p28 leaves the two papers out as a sensitivity analysis.

Baseline before the first call of the study (2026-12-21T21:15:32Z): OpenRouter key usage 0.011547956 USD, DeepSeek balance 9.37 USD.

Money checks (spend.py, before every call): STOP file, hard stop 15.00 USD on the ledger total, stage caps flash_smoke 0.02, flash_pilot 0.20, flash_stage1 3.00, flash_stage2 5.00, flash_rerun 1.00, flash_gateoff 1.00, flash_uncut_full 1.40, flash_uncut_ctrl 0.80, flash_ds41_p30 1.20, flash_ds41_ho 2.60, flash_ds41_v2p30 0.80, flash_ds41_af 0.25 USD, judge caps dsflash 3.36, luna 3.36, glmflash 3.36, ds41low 4.00 USD, call cap per stage (expected plus failed attempts already spent, plus 5%), and a check of the true OpenRouter key usage against the ledger every 25 calls (abort above 15%).

## Keys

spend.py reads the OpenRouter key from the file named by OPENROUTER_API_KEY_FILE (default ~/.config/dome/openrouter-bench.key) and the DeepSeek key, used only to report the account balance, from the file named by DEEPSEEK_API_KEY_FILE (default ~/.config/dome/deepseek.key). Keys are never printed or written to any output.

  OPENROUTER_API_KEY_FILE=/path/to/openrouter.key DEEPSEEK_API_KEY_FILE=/path/to/deepseek.key python3 run.py pilot

## Spend

| Stage | Judge | Calls (attempts) | Route(s) | Provider(s) | USD |
|---|---|---|---|---|---|
| flash_ds41_af | DeepSeek V4.1 Flash | 11 | openrouter | Cohere | 0.0655 |
| flash_ds41_ho | DeepSeek V4.1 Flash | 194 | openrouter | Cohere | 1.3309 |
| flash_ds41_p30 | DeepSeek V4.1 Flash | 60 | openrouter | Cohere | 0.3592 |
| flash_ds41_v2p30 | DeepSeek V4.1 Flash | 61 | openrouter | Cohere | 0.2555 |
| flash_gateoff | GLM 5.3 Flash | 33 | openrouter | Wafer | 0.1040 |
| flash_gateoff | GPT-5.6 Luna | 32 | openrouter | OpenAI | 0.4667 |
| flash_pilot | GLM 5.3 Flash | 7 | openrouter | Wafer | 0.0104 |
| flash_pilot | GPT-5.6 Luna | 3 | openrouter | OpenAI | 0.0356 |
| flash_rerun | GLM 5.3 Flash | 10 | openrouter | Wafer | 0.0392 |
| flash_rerun | GPT-5.6 Luna | 10 | openrouter | OpenAI | 0.1735 |
| flash_stage1 | GLM 5.3 Flash | 139 | openrouter | Wafer | 0.2685 |
| flash_stage1 | GPT-5.6 Luna | 130 | openrouter | OpenAI | 0.8872 |
| flash_stage2 | GLM 5.3 Flash | 175 | openrouter | Wafer | 0.3358 |
| flash_stage2 | GPT-5.6 Luna | 172 | openrouter | OpenAI | 1.4610 |

Total 5.7931 USD: OpenRouter 5.7931, DeepSeek direct 0.0000.

Attempt statuses: {'http_error': 17, 'ok': 982, 'parse_fail': 38}.
Calls that failed for good: 0 ({}).

## Files

- ledger.csv: one row per attempt, with tokens, cost and its source.
- verdicts.csv: one row per field per finished call, verdicts mapped to the human and Copilot sides.
- failures.csv: calls without a valid reply.
- cost_estimate_flash.md: the estimate. flash_pilot_gate.json, flash_stage1_gate.json: gates.
- agreement_vs_gavin.md and the .tsv tables: analysis. numbers_judges.tsv: every quotable number.
- raw_replies/: raw model replies (not committed).
