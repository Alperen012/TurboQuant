# TurboQuant KV-Cache Performance Report

**Generated:** 2026-03-29 01:21:58

## Configuration

| Parameter | Value |
|-----------|-------|
| Model | `llama-3.2-3b-instruct-q4_k_m.gguf` |
| Context Window | 4096 tokens |
| Tokens Generated | 5 |
| GPU Layers | 999 |
| Platform | Windows AMD64 |

## Results

| KV Type | Bits | Prompt (t/s) | vs f16 | Generation (t/s) | vs f16 | Est. VRAM |
|---------|------|-------------|--------|-----------------|--------|-----------|
| FP16 (Baseline) | 16 | 1574.5 | baseline | 101.4 | baseline | 0.0 MB (real) |
| Q8_0 (8-bit) | 8 | 1538.0 | -2.3% | 91.7 | -9.6% | 0.0 MB (real) |
| Q4_0 (4-bit) | 4 | 1576.3 | +0.1% | 91.3 | -10.0% | 0.0 MB (real) |
| TurboQuant-4 (4-bit) | 4 | FAILED | — | FAILED | — | — |
| TurboQuant-3 (3-bit) | 3 | FAILED | — | FAILED | — | — |

## Key Findings

- **Q8_0 (8-bit)**: Prompt **0.98x** faster, Generation **0.90x** faster, KV-cache VRAM **2.0x** smaller (theoretical)
- **Q4_0 (4-bit)**: Prompt **1.00x** faster, Generation **0.90x** faster, KV-cache VRAM **4.0x** smaller (theoretical)

## How to Reproduce

```bash
python benchmarks/run_kv_cache_benchmark.py --context 4096 --tokens 5
```

## Raw Data

```json
{
  "f16": {
    "kv_type": "f16",
    "prompt_speed": 1574.5,
    "gen_speed": 101.4,
    "vram_delta_mb": 0.0,
    "vram_peak_mb": 12.0,
    "success": true,
    "n_runs": 1
  },
  "q8_0": {
    "kv_type": "q8_0",
    "prompt_speed": 1538.0,
    "gen_speed": 91.7,
    "vram_delta_mb": 0.0,
    "vram_peak_mb": 12.0,
    "success": true,
    "n_runs": 1
  },
  "q4_0": {
    "kv_type": "q4_0",
    "prompt_speed": 1576.3,
    "gen_speed": 91.3,
    "vram_delta_mb": 0.0,
    "vram_peak_mb": 12.0,
    "success": true,
    "n_runs": 1
  },
  "turbo4": {
    "kv_type": "turbo4",
    "success": false,
    "error": "Loading model... \nggml_cuda_init: found 1 CUDA devices (Total VRAM: 6143 MiB):\r\n  Device 0: NVIDIA RTX A3000 Laptop GPU, compute capability 8.6, VMM: yes, VRAM: 6143 MiB\r\nturbo_telemetry: requested=turbo4 effective=turbo4 mode=dedicated\r\nturbo_telemetry: requested=turbo4 effective=turbo4 mode=dedicated\r\nC:\\Users\\a1\\Documents\\myprojects\\llama.cpp\\ggml\\src\\ggml-backend.cpp:809: pre-allocated tensor (cache_k_l0 (view)) in a buffer (CUDA0) that cannot run the operation (SET_ROWS)",
    "n_runs": 0
  },
  "turbo3": {
    "kv_type": "turbo3",
    "success": false,
    "error": "Loading model... \nggml_cuda_init: found 1 CUDA devices (Total VRAM: 6143 MiB):\r\n  Device 0: NVIDIA RTX A3000 Laptop GPU, compute capability 8.6, VMM: yes, VRAM: 6143 MiB\r\nturbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated\r\nturbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated\r\nC:\\Users\\a1\\Documents\\myprojects\\llama.cpp\\ggml\\src\\ggml-backend.cpp:809: pre-allocated tensor (cache_k_l0 (view)) in a buffer (CUDA0) that cannot run the operation (SET_ROWS)",
    "n_runs": 0
  }
}
```
