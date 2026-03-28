# llama.cpp Integration Notes (Reference)

This repository is a NumPy-first reference implementation. For `llama.cpp` integration, use this mapping:

## 1) Data path mapping

- `PolarQuantizer.quantize` maps to KV write path quantization.
- `PolarQuantizer.dequantize` maps to dequant fallback path.
- `TurboQuant.estimate_inner_products` maps to attention score path with optional residual correction.

## 2) Recommended incremental integration strategy

1. Add Stage-1 (PolarQuant/MSE) first with dequant-then-dot fallback.
2. Validate perplexity + long-context retrieval before adding Stage-2.
3. Add Stage-2 (QJL residual correction) to reduce dot-product bias.
4. Optimize kernels only after correctness parity is established.

## 3) Validation checklist for integration

- Shape/layout parity for K/V cache tensors.
- Deterministic seed handling for rotation/projection artifacts.
- Dot-product fidelity against baseline across multiple context lengths.
- No NaN/Inf under saturation/outlier stress cases.

## 4) Performance checklist

- Profile quantize/dequantize and score paths independently.
- Measure prefill and decode separately.
- Validate context-scaling behavior instead of relying on short-context throughput.

## 5) Paper-faithful codec contract (handoff to llama.cpp fork)

Bu repodaki runner ve rapor altyapisinin "paper-proof" kabulu icin, harici `llama.cpp` fork'unun asagidaki kontrati saglamasi beklenir.

### 5.1 CLI contract

- Binary MUST expose KV capability probe:
	- `--list-kv-cache-types`
- Probe ciktisinda `turbo3` ve `turbo4` satirlari bulunmali ve mode degeri acikca yazilmali:
	- Simple format: `turbo3 : real|proxy|unsupported`
	- Structured format: `turbo3 : mode=dedicated backend=ggml-turbo-quant`
- Strict gate icin desteklenmeli:
	- `--require-real-turbo`
	- Bu bayrak aktifken `turbo3/turbo4` real degilse process non-zero donmeli.

### 5.2 Telemetry/diagnostics contract

- Runtime log MUST include effective cache type resolution:
	- requested `cache_type_k/cache_type_v`
	- effective `cache_type_k/cache_type_v`
- **Structured telemetry format** (runner tarafindan otomatik parse edilir):
	- `turbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated`
	- `turbo_telemetry: requested=turbo4 effective=q5_0 mode=proxy`
- Proxy alias kullanimi varsa acik warning formati korunmali (runner parse eder):
	- `warning: turbo3 is currently a temporary alias to <type>`
	- `warning: turbo4 is currently a temporary alias to <type>`

**Example telemetry output (dedicated mode):**
```
turbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated
turbo_telemetry: requested=turbo4 effective=turbo4 mode=dedicated
```

**Example telemetry output (proxy mode):**
```
turbo_telemetry: requested=turbo3 effective=q4_0 mode=proxy
warning: turbo3 is currently a temporary alias to q4_0
```

### 5.3 Peak memory reporting contract

Runner iki yoldan olcum toplar:

1. Log parse (tercih edilen)
2. `nvidia-smi` snapshot fallback

Bu yuzden binary loglarinda asagidaki formatlardan en az biri onerilir:

- `peak gpu mem: <value> MiB`
- `peak vram: <value> MiB`
- `peak_gpu_mem_mb=<value>`

Not: Olcum yoksa repo tarafinda alan `null` yazilir ve reason uretilir (sessiz kayip yok).

### 5.4 Acceptance gate contract

Paper-faithful "done" icin asagidaki kosullar birlikte saglanmali:

1. `turbo_real_available == true` (probe sonucu)
2. `turbo_implementation_mode == "dedicated"` (precheck sonucu)
3. strict compare run no-proxy gecmeli (`--require-real-turbo` ile)
4. Telemetry `effective == requested` ve `mode == dedicated` olmali
5. summary JSON ve compare markdown ayni run icin uretilebilmeli
6. her varyant satirinda metrik anahtarlari bulunmali:
	 - `tokens_per_s`
	 - `peak_gpu_mem_mb`
	 - `quality_metric`

Cross-reference:

- `plan/feature-llamacpp-paper-faithful-codec-and-vram-proof-1.md`
- `plan/feature-llamacpp-real-turbo-codec-1.md`
- `plan/feature-llamacpp-turboquant-fused-backend-1.md`
