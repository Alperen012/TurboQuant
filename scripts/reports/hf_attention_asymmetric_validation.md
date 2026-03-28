# HF Asymmetric Attention Validation Report

Model: `Qwen/Qwen2.5-0.5B-Instruct`
Device: `cuda`

| bits | context | compression_x | cosine_mean | top1_% | top5_% |
|---:|---:|---:|---:|---:|---:|
| 2 | 402 | 2.98 | 0.882497 | 4.2 | 8.3 |
| 3 | 402 | 2.72 | 0.969239 | 12.5 | 22.9 |
| 4 | 402 | 2.51 | 0.992715 | 31.2 | 62.5 |
| 2 | 1554 | 2.98 | 0.857022 | 2.1 | 8.3 |
| 3 | 1554 | 2.72 | 0.960565 | 12.5 | 25.0 |
| 4 | 1554 | 2.51 | 0.991122 | 39.6 | 58.3 |

Best cosine run: bits=4, context=402, cosine=0.992715

