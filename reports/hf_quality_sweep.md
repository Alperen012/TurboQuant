# HF TurboQuant Quality Sweep Report

Model: `Qwen/Qwen2.5-0.5B-Instruct`
Device: `cuda`
Prompt: `Explain TurboQuant in one paragraph.`
max_new_tokens: `8`

| bits | token_match_% | mean_key_mse | mean_value_mse | key_compression | value_compression |
|---:|---:|---:|---:|---:|---:|
| 3 | 12 | 154.429562 | 1.253945 | 1.60x | 1.60x |
| 4 | 25 | 28.962627 | 0.247145 | 1.52x | 1.52x |
| 5 | 25 | 4.818051 | 0.036429 | 1.45x | 1.45x |

Best token-match run: bits=4 (25%)

## Best run output excerpts

Baseline:

```text
 TurboQuant is a high-performance, high
```

Quantized-cache emulation:

```text
 Turbo Turbo, in, in, Quant
```
