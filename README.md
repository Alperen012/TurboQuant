# ⚡ TurboQuant

<div align="center">
  <h3>Ultra-Low Bit KV-Cache Compression for LLM Inference</h3>
  <br>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License"></a>
  <a href="https://isocpp.org/"><img src="https://img.shields.io/badge/C++-17-blue.svg?style=for-the-badge" alt="C++"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-13.0+-green.svg?style=for-the-badge" alt="CUDA"></a>
  <a href="https://github.com/ggerganov/llama.cpp"><img src="https://img.shields.io/badge/Powered_by-llama.cpp-orange.svg?style=for-the-badge" alt="llama.cpp"></a>
</div>

<hr>

## 🚀 The Motivation

Large Language Models (LLMs) are notoriously constrained by memory bandwidth and VRAM capacity, particularly as sequence lengths expand. The Key-Value (KV) cache grows linearly with context size, often becoming the bottleneck for generation throughput on consumer-grade hardware.

**TurboQuant** is an aggressive optimization layer built on top of `llama.cpp`. By integrating custom CUDA kernels that fuse the decoding and access patterns of the KV-cache directly into local Streaming Multiprocessors (SMs), we achieve a **~75-80% reduction in KV-cache VRAM overhead** while largely maintaining FP16 arithmetic precision where it matters.

## ✨ Core Technical Capabilities

* **Asymmetric Codec Operations:** Implements highly quantized `TURBO3` (3-bit) and `TURBO4` (4-bit) KV-cache topologies.
* **Warp-Level Fused Fetching:** Dynamic codebook decompression executed directly in GPU registers, bypassing global memory bandwidth stalls.
* **Extended Context Windows:** Drastically increase your maximum sequence length within the same VRAM budget, enabling longer conversations and document processing.
* **Drop-in Compatibility:** Fully interoperable with standard GGUF models.

---

## 🛠️ Installation & Build

### Prerequisites
* **OS:** Linux or Windows (WSL2 supported)
* **GPU:** NVIDIA GPU with Compute Capability >= 6.0 (RTX series highly recommended)
* **Toolkit:** CUDA Toolkit 13.0+, CMake 3.14+, Ninja (optional but recommended)

### Quick Build
We build directly incorporating our custom GPU kernels into the GGML backend.

```bash
git clone https://github.com/Alperen012/TurboQuant.git
cd TurboQuant/llama.cpp

cmake -B build -S . -DGGML_CUDA=ON -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
cd ..
```

---

## 📦 Model Zoo & Acquisition

TurboQuant consumes standard `.gguf` weights. You can download any quant tier (e.g., `Q4_K_M`) and our engine will compress the KV cache dynamically at runtime.

<details>
<summary><b>View Sample Models (1B to 123B)</b></summary>

### Lightweight (1B - 3B)
* [Llama-3.2-3B-Instruct (Q4_K_M)](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf)
* [TinyLlama-1.1B-Chat-v1.0 (Q4_K_M)](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf)

### Mid-Tier (8B - 32B)
* [Llama-3.1-8B-Instruct (Q4_K_M)](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf)
* [Qwen-2.5-32B-Instruct (Q4_K_M)](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/resolve/main/qwen2.5-32b-instruct-q4_k_m.gguf)

### Heavyweight (70B - 120B+)
* [Llama-3.1-70B-Instruct (Q4_K_M)](https://huggingface.co/bartowski/Meta-Llama-3.1-70B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf)
* [Mistral-Large-Instruction-2407 (123B) (Q4_K_M)](https://huggingface.co/bartowski/Mistral-Large-Instruct-2407-GGUF/resolve/main/Mistral-Large-Instruct-2407-Q4_K_M.gguf)

</details>

```bash
mkdir -p models
# Download a 3B model for testing
wget -O models/Llama-3.2-3B.gguf "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
```

---

## 💻 Usage Guide

TurboQuant acts as a powerful drop-in extension. To enforce the ultra-low bit compression, append the `-ctk turbo3` and `-ctv turbo3` flags.

### 1. Local Terminal Chat (Ollama-style)
The interactive `-cnv` CLI is perfect for isolated, localized testing.

```bash
./llama.cpp/build/bin/llama-cli \
  -m models/Llama-3.2-3B.gguf \
  -cnv \
  -p "You are an expert system-level engineer." \
  -ngl 999 \
  -c 8192 \
  -ctk turbo3 -ctv turbo3
```
* **`-ngl 999`**: Offloads all layers to VRAM.
* **`-c 8192`**: Establishes an 8k context window (radically cheaper to host due to TurboQuant).
* **`-ctk / -ctv`**: Explicitly routes the KV types to our 3-bit CUDA kernels.

### 2. High-Performance REST API
Expose an OpenAI-compliant endpoint to integrate with UIs (like Open-WebUI or SillyTavern) or agentic pipelines.

```bash
./llama.cpp/build/bin/llama-server \
  -m models/Llama-3.2-3B.gguf \
  --port 8080 \
  -ngl 999 \
  -c 16384 \
  -ctk turbo3 -ctv turbo3
```
> Send payloads to `http://127.0.0.1:8080/v1/chat/completions`.

---

## 📊 Profiling & VRAM Diagnostics

Rigorous optimization requires empirical benchmarking. Use the internal `llama-bench` tool to observe the exact VRAM footprint and token/s enhancements:

```bash
./llama.cpp/build/bin/llama-bench \
  -m models/Llama-3.2-3B.gguf \
  -n 1024 \
  -ngl 999 \
  -ctk turbo3 -ctv turbo3
```
Monitor the resulting `VRAM` output line compared to running without the `-ctk/-ctv` flags to observe the ~80% context memory savings.

---

## 🤝 Contributing

We welcome Pull Requests addressing kernel optimization, architectural expansions (expanding beyond GGML formats), or expanded precision types block support.

## � Academic Grounding & Citation

TurboQuant's core asymmetric quantization concepts, polar quantization logic, and residual correction paths are heavily inspired by foundational research in ultra-low bit KV-cache compression (including techniques like QJL and PolarQuant). 

If you use this engine in your academic or professional workflows, please acknowledge the original research papers that made these compression codecs theoretically possible:

```bibtex
@article{turboquant_reference,
  title={Please insert the primary arXiv paper / Article Title here},
  author={Original Authors},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2024}
}
```
*(Note to maintainer: Replace the bibtex placeholder with the exact paper details used during the implementation).*

## 🙏 Acknowledgments

* Fundamental algorithmic theories provided by the academic NLP compression community.
* Engine structure fundamentally enabled by the fantastic architecture of [llama.cpp](https://github.com/ggerganov/llama.cpp).
* The open-source AI community extending the limits of consumer hardware. 
