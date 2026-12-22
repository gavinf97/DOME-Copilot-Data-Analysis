# Cost estimate for the flash-tier judges (no API calls)

Token counts measured on the same stage 1 prompts in the stopped run with larger models of the same families: dsflash 4.17 characters per prompt token and 1,207 output tokens per call, luna 4.13 characters per prompt token and 1,896 output tokens per call, glmflash 4.22 characters per prompt token and 4,241 output tokens per call. Prices in USD per million tokens (input, cached input, output) at the pinned OpenRouter endpoints, read from openrouter.ai/api/v1/models/<model>/endpoints on 21 Dec 2026: dsflash deepseek/deepseek-v4-flash on cohere/fp8: 0.07, 0.014, 0.14; luna openai/gpt-5.6-luna on openai: 0.2, 0.02, 1.2; glmflash z-ai/glm-5.3-flash on wafer/us: 0.042, 0.041, 0.184.

No cache assumed (upper bound). Gate refusals are not judged. Paper text cut at 200,000 characters.

| Stage | Judge | Calls | Mean prompt tokens | USD |
|---|---|---|---|---|
| pilot | dsflash | 3 | 39,207 | 0.009 |
| pilot | luna | 3 | 39,549 | 0.031 |
| pilot | glmflash | 3 | 38,766 | 0.007 |
| pilot | all | 9 | | **0.047** |
| stage1 | dsflash | 112 | 25,635 | 0.220 |
| stage1 | luna | 112 | 25,859 | 0.834 |
| stage1 | glmflash | 112 | 25,347 | 0.207 |
| stage1 | all | 336 | | **1.261** |
| stage2 | dsflash | 172 | 25,073 | 0.331 |
| stage2 | luna | 172 | 25,292 | 1.261 |
| stage2 | glmflash | 172 | 24,791 | 0.313 |
| stage2 | all | 516 | | **1.906** |
| rerun | dsflash | 10 | 56,237 | 0.041 |
| rerun | luna | 10 | 56,728 | 0.136 |
| rerun | glmflash | 10 | 55,605 | 0.031 |
| rerun | all | 30 | | **0.208** |

Stage 1, stage 2 and the rerun scoring together: **3.37 USD** at most. The pilot calls are part of stage 1, so they are not counted twice. The rerun scoring is estimated with the final-system AlphaFold 2 output in place of the reruns when the 10 rerun files are not all present.
