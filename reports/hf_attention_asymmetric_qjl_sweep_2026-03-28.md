# HF Asymmetric Attention QJL Sweep (4-bit)

Model: `Qwen/Qwen2.5-0.5B-Instruct`  
Device: `cuda`  
Context target: `512` (actual tokenized: `402`)

## Results

| qjl_sketch_dim | cosine_mean | top1_% | top5_% | compression_x |
|---:|---:|---:|---:|---:|
| 128 | 0.992715 | 31.25 | 62.50 | 2.51 |
| 256 | 0.996408 | 45.83 | 66.67 | 1.54 |
| 512 | 0.998187 | 50.00 | 77.08 | 0.87 |

## Practical recommendation

- **Best fidelity:** `qjl_sketch_dim=512`
- **Best compression/fidelity balance:** `qjl_sketch_dim=256`
- **Best compression among these while still reasonable:** `qjl_sketch_dim=128`

Why:

- Increasing `qjl_sketch_dim` improves attention fidelity metrics (cosine/top1/top5).
- But it also increases storage cost, reducing compression.
- In this run, `512` exceeded FP16-equivalent bytes (compression < 1x), so it is not practical if memory reduction is a primary goal.

## Output files

- `reports/hf_attention_asymmetric_validation_qjl128.json`
- `reports/hf_attention_asymmetric_validation_qjl256.json`
- `reports/hf_attention_asymmetric_validation_qjl512.json`
