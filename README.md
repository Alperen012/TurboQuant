# TurboQuant Reference

Reference implementation workspace and native C++/CUDA integration for TurboQuant research and validation.

## Real Performance Upgrades (Fused Backend) 🚀

This repository integrates **PolarQuant** (TurboQuant's core algorithmic engine) natively into the `llama.cpp` inference pipeline. By moving decoding from the CPU to **fuse directly within GPU registers**, we achieved massive throughput characteristics:

* **Massive VRAM Savings:** Compress K/V cache from `FP16` (16-bit) down to `TURBO3` (3-bit) or `TURBO4` (4-bit), effectively reducing context memory overhead by **~75-80%**.
* **Zero Global Memory Stalls:** The newly implemented `dequantize_turbo3_fused` and `dequantize_turbo4_fused` CUDA routines utilize `__shared__` memory arrays to completely bypass standard GPU global memory bandwidth bottlenecks.
* **Warp-Parallelism:** By executing exactly 32 threads (one full warp) per quantization block, threads dynamically fetch codebooks and perform intrinsic `__syncthreads()` and 32x32 rotation-matrix dot products purely inside local GPU SMs.
* **Immediate CuBLAS/Flash Attention Compatibility:** `ggml-cuda` seamlessly unrolls the compressed K/V cache straight into `FP16` before passing it to native attention operations.

## Quick Start

### 1. Compile with CUDA Support

You must have the **NVIDIA CUDA Toolkit (13.0+)** installed to unlock the fused GPU kernels.

```bash
cd llama.cpp
cmake -B build -S . -DGGML_CUDA=ON -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12
```

### 2. Verify Performance

Use `llama-bench` to directly evaluate the VRAM and tokens-per-second capabilities using the new `turbo3` and `turbo4` KV-cache types:

```bash
# Test 512 context limit using Turbo3 (3-bit) KV Cache
./llama.cpp/build/bin/llama-bench -m data/TinyLlama.gguf -p 512 -n 512 -ngl 999 -ctk turbo3 -ctv turbo3
```

### 3. Run a Local LLM (Inference)

You can run any `.gguf` model using the newly compiled `llama-cli` or `llama-server` and force the Context Cache to automatically compress down to your Fused CUDA codebooks (`-ctk turbo3 -ctv turbo3`)!

**Interactive Chat (CLI):**
```bash
# Example: Running TinyLlama locally with 3-bit KV Cache
./llama.cpp/build/bin/llama-cli -m data/TinyLlama.gguf -p "You are a helpful assistant" -cnv -ngl 999 -c 4096 -ctk turbo3 -ctv turbo3
```

**Local API Server (OpenAI Compatible):**
```bash
./llama.cpp/build/bin/llama-server -m data/TinyLlama.gguf --port 8080 -ngl 999 -c 4096 -ctk turbo3 -ctv turbo3
```
* `-ctk turbo3 -ctv turbo3`: Compresses the K/V sequence into 3-bit TurboQuant caches!
* `-ngl 999`: Offloads all layers to the GPU.
* `-c 4096`: Sets maximum context window.

---

## Python Benchmark Runner

You can also use this repository to run automated evaluation testing and comparison pipelines:

```bash
# Create a virtual environment and load PyTorch & HuggingFace deps
python -m pip install -e .[dev,hf]
```

### Compare Baseline vs TurboQuant

Run automated integration workflows to benchmark your local `llama.cpp` build:

```bash
# Run the fast automated comparison array (Baseline vs Q4_0 proxy vs Turbo3)
python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare_fast.json --require-real-turbo
```

The runner outputs JSON reports and Markdown tables into `reports/llamacpp_mvp_fast` outlining:
- `tokens_per_s`
- `peak_gpu_mem_mb`
- `quality_metric` (via perplexity sweeps)

### High-Fidelity Validation (Paper Quality)

Test structural fidelity using asymmetric decoding evaluations:

```bash
python scripts/validate_hf_attention_asymmetric.py --model-id Qwen/Qwen2.5-0.5B-Instruct --device cuda --contexts 512,2048 --bits-list 2,3,4 --output-json reports/hf_attention_asymmetric_validation.json --output-md reports/hf_attention_asymmetric_validation.md
```
