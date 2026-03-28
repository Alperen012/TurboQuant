# TurboQuant Reference

Reference implementation workspace for TurboQuant research and validation.

## Practical usage (no fluff)

Use this repo in 3 modes:

1. **Single run check** ("does it run?")
2. **Bit sweep** ("which bit-width is least bad?")
3. **Attention fidelity validation** ("paper-style metric check")

If you only do one thing, do this sequence:

```text
python -m pip install -e .[dev,hf]
python scripts/run_hf_turboquant_demo.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --max-new-tokens 8 --output-json reports/hf_demo_results_cuda.json
python scripts/run_hf_quality_sweep.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --max-new-tokens 8 --bits-list 3,4,5 --output-json reports/hf_quality_sweep.json --output-md reports/hf_quality_sweep.md
python scripts/validate_hf_attention_asymmetric.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --contexts 512,2048 --bits-list 2,3,4 --output-json reports/hf_attention_asymmetric_validation.json --output-md reports/hf_attention_asymmetric_validation.md
```

If CUDA is unavailable, change `--device cuda` to `--device cpu`.

## Quick start

1. Create a virtual environment
2. Install package with dev extras
3. Run tests

```text
python -m pip install -e .[dev]
python -m pytest
```

## Hugging Face LLM integration (experimental)

This repository now includes an **optional** integration path to:

1. Download/load an open-source HF CausalLM model
2. Run baseline generation
3. Run TurboQuant KV-cache **quantized-cache emulation** generation
4. Output distortion/compression and token-match metrics

Install optional dependencies:

```text
python -m pip install -e .[dev,hf]
```

Run demo:

```text
python scripts/run_hf_turboquant_demo.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cpu --max-new-tokens 32 --output-json reports/hf_demo_results.json
```

Run quality sweep (bits comparison):

```text
python scripts/run_hf_quality_sweep.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --max-new-tokens 8 --bits-list 3,4,5,6 --output-json reports/hf_quality_sweep.json --output-md reports/hf_quality_sweep.md
```

Run asymmetric attention validation (closer to TurboQuant paper-style evaluation):

```text
python scripts/validate_hf_attention_asymmetric.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --contexts 512,2048 --bits-list 2,3,4 --output-json reports/hf_attention_asymmetric_validation.json --output-md reports/hf_attention_asymmetric_validation.md
```

Notes:

- This is KV-cache quantization emulation (quantize->dequantize in Python loop), not a fused native compressed runtime.
- For untrusted models, keep `--trust-remote-code` unset (default false).

## llama.cpp Phase-1 MVP integration scaffold

This repo now includes a **starter runner** for the native backend path (forked `llama.cpp` target):

- Config template: `configs/llamacpp_mvp_phase1.json`
- Runner: `scripts/run_llamacpp_mvp_benchmark.py`

Dry-run first (recommended):

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_phase1.json --dry-run
```

Precheck only (binary/model/flag probe):

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_phase1.json --precheck-only
```

Compare mode (baseline vs turbo variants from config):

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare.json --compare --output-dir reports/llamacpp_mvp --dry-run
```

Compare mode + auto markdown table in one command:

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare_fast.json --compare --output-dir reports/llamacpp_mvp_fast --emit-compare-md
```

Optional custom markdown output path:

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare_fast.json --compare --output-dir reports/llamacpp_mvp_fast --emit-compare-md --compare-md-path reports/llamacpp_mvp_fast/latest-compare.md
```

Generate markdown comparison table from summary JSON (`variant | tokens/s | peak_gpu_mem_mb | quality_metric`):

```text
python scripts/generate_llamacpp_compare_report.py --summary-dir reports/llamacpp_mvp
```

Or for a specific summary file:

```text
python scripts/generate_llamacpp_compare_report.py --summary-json reports/llamacpp_mvp/20260328-145802-summary.json --output-md reports/llamacpp_mvp/20260328-145802-compare.md
```

Actual run (after setting `binary_path` and `model_path` in config):

```text
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_phase1.json --output-dir reports/llamacpp_mvp
```

The runner writes:

- `*-manifest.json` (exact executed command)
- `*-raw.txt` (stdout/stderr capture)
- `*-parsed.json` (simple parsed benchmark metrics)

Compare summary/parsed outputs now include these common axes (when available):

- `tokens_per_s`
- `peak_gpu_mem_mb`
- `quality_metric`

Optional compare config keys:

- `vram_probe_mode`: `auto` (default), `nvidia-smi`, `off`
- `quality_metric_file`: external JSON file path for quality metric ingestion
- `quality_metric_key`: JSON key path (dot notation supported), default `quality_metric`
- `quality_metric_name`: display label for metric name in output JSON
