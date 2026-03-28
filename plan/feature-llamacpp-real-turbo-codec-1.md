---
goal: llama.cpp fork içinde proxy yerine real TurboQuant KV codec aktive etmek
version: 1.0
date_created: 2026-03-28
last_updated: 2026-03-28
owner: TurboQuant Project
status: 'Planned'
tags: [feature, llama.cpp, turboquant, kv-cache, codec, benchmark]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

Bu planın amacı, mevcut `turbo3 -> q4_0` ve `turbo4 -> q5_0` alias davranışını kaldırıp, `llama.cpp` fork içinde gerçek (dedicated) TurboQuant KV codec yolunu devreye almak ve repo benchmark/strict gate ile doğrulamaktır.

## 1. Requirements & Constraints

- **REQ-001**: `turbo3` ve `turbo4` runtime’da alias map olmadan ayrı KV cache type olarak işlenmeli.
- **REQ-002**: `--list-kv-cache-types` çıktısı hardcoded değil gerçek runtime capability’den türetilmeli.
- **REQ-003**: `--require-real-turbo` strict modu alias mapping tespitinde fail etmeli.
- **REQ-004**: `llama-bench` raw çıktısında effective type alanı turbo3/turbo4 olarak gözlemlenebilmeli veya eşdeğer telemetry verilmeli.
- **REQ-005**: `TurboQuant` benchmark pipeline (`scripts/run_llamacpp_mvp_benchmark.py`) mevcut formatı bozulmadan çalışmalı.
- **SEC-001**: Yeni codec path için invalid input durumlarında fail-fast hata ve OOB guard sağlanmalı.
- **CON-001**: Değişiklikler upstream merge riski için küçük ve bağımsız patch setlerine bölünmeli.
- **GUD-001**: Önce correctness, sonra performance optimizasyonu.
- **PAT-001**: Incremental rollout: truthful diagnostics -> dedicated type plumbing -> codec kernels -> benchmark gate.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Teşhis katmanını truthful yapmak (yanıltıcı “real”/“proxy alias” metinlerini düzeltmek).

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | `llama.cpp/tools/llama-bench/llama-bench.cpp` içinde `--list-kv-cache-types` çıktısını hardcoded string yerine gerçek capability fonksiyonundan üretilecek hale getir. |  |  |
| TASK-002 | `llama.cpp/tools/llama-bench/llama-bench.cpp` help metnindeki `turbo3/turbo4 proxy aliases` ifadesini gerçek davranışa uygun hale getir (dedicated ise proxy metnini kaldır, proxy ise açıkça belirt). |  |  |
| TASK-003 | `llama.cpp/common/arg.cpp` ve `llama.cpp/tools/llama-bench/llama-bench.cpp` içindeki mapping satırlarını işaretleyecek debug log/telemetry ekle (`requested`, `effective`, `mapping_mode`). |  |  |

### Implementation Phase 2

- GOAL-002: Dedicated turbo type plumbing (alias kaldırma).

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-004 | `llama.cpp/common/arg.cpp` içindeki `kv_cache_type_from_str` map’inde `turbo3/turbo4 -> q4_0/q5_0` alias dönüşünü kaldır; dedicated type enum/dispatch yoluna bağla. |  |  |
| TASK-005 | `llama.cpp/tools/llama-bench/llama-bench.cpp` içindeki `ggml_type_from_name` fonksiyonunda `turbo3/turbo4` dönüşlerini alias yerine dedicated type/descriptor üzerinden resolve et. |  |  |
| TASK-006 | KV write/read path’te dedicated turbo type için encode/decode çağrılarını bağla; fallback yalnızca açık flag ile mümkün olsun (sessiz fallback yasak). |  |  |

### Implementation Phase 3

- GOAL-003: Strict doğrulama ve benchmark entegrasyonu.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-007 | `--require-real-turbo` davranışını runtime effective type kontrolüyle güçlendir: effective type turbo değilse non-zero dönüş + açıklayıcı stderr. |  |  |
| TASK-008 | `TurboQuant` repo benchmark koşusu: `--compare --require-real-turbo` ile baseline/turbo3/turbo4 run al, `strict_violations == []` doğrula. |  |  |
| TASK-009 | `reports/*-compare.md` ve `*-summary.json` çıktılarında turbo variant’ların effective type ve metrikleri raporlanarak acceptance gate’i kaydet. |  |  |

### Implementation Phase 4

- GOAL-004: Paper-faithful done gate kapatma.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-010 | `docs/llama_cpp_integration_notes.md` contract bölümünü gerçek codec telemetry formatıyla güncelle (örnek satırlar dahil). |  |  |
| TASK-011 | `plan/feature-llamacpp-paper-faithful-codec-and-vram-proof-1.md` içinde done gate doğrulama notunu real run ID ile işaretle. |  |  |
| TASK-012 | Son karar raporu üret: alias kaldırıldı mı, strict gate geçti mi, quality metric bağlı mı, VRAM/tokens/s farkı gözlemlendi mi. |  |  |

## 3. Alternatives

- **ALT-001**: Alias bırakıp yalnızca metin düzeltmek. Reddedildi: gerçek codec hedefini karşılamaz.
- **ALT-002**: Sadece `--require-real-turbo` kontrolünü sıkılaştırmak. Reddedildi: runtime path hala alias olabilir.
- **ALT-003**: Tam fused kernel’e direkt geçmek. Reddedildi: önce dedicated type correctness doğrulanmalı.

## 4. Dependencies

- **DEP-001**: `C:/Users/a1/Documents/myprojects/llama.cpp` fork write erişimi.
- **DEP-002**: CUDA-enabled build ve `llama-bench --list-devices` altında GPU görünürlüğü.
- **DEP-003**: GGUF model (Qwen2.5-0.5B-Instruct).
- **DEP-004**: Kalite metrik JSON kaynağı (quality_metric_file).

## 5. Files

- **FILE-001**: `C:/Users/a1/Documents/myprojects/llama.cpp/common/arg.cpp`
- **FILE-002**: `C:/Users/a1/Documents/myprojects/llama.cpp/tools/llama-bench/llama-bench.cpp`
- **FILE-003**: `scripts/run_llamacpp_mvp_benchmark.py`
- **FILE-004**: `docs/llama_cpp_integration_notes.md`
- **FILE-005**: `reports/llamacpp_mvp_fast/*`

## 6. Testing

- **TEST-001**: `llama-bench --list-kv-cache-types` çıktısında turbo mapping mode truthful olmalı.
- **TEST-002**: `llama-bench` raw çıktısında `requested/effective` type telemetry görünmeli.
- **TEST-003**: `--require-real-turbo` ile turbo alias durumunda non-zero fail.
- **TEST-004**: `python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare_fast.json --compare --require-real-turbo --output-dir reports/llamacpp_mvp_fast --emit-compare-md` komutu başarıyla tamamlanmalı.
- **TEST-005**: `quality_metric_file` bağlandığında `quality_metric` null olmamalı.

## 7. Risks & Assumptions

- **RISK-001**: Dedicated type ekleme upstream ggml type sisteminde geniş refactor gerektirebilir.
- **RISK-002**: GPU backend yoksa VRAM ölçümü yanıltıcı kalır.
- **RISK-003**: küçük modelde (`0.5B`) metrik farkı istatistiksel olarak zayıf kalabilir.
- **ASSUMPTION-001**: Önce truthful diagnostics düzeltmesi hızlıca merge edilebilir.
- **ASSUMPTION-002**: Dedicated type sonrası strict gate, alias/path çelişkisini ortadan kaldırır.

## 8. Related Specifications / Further Reading

- `plan/feature-llamacpp-paper-faithful-codec-and-vram-proof-1.md`
- `plan/feature-llamacpp-turboquant-fused-backend-1.md`
- `docs/llama_cpp_integration_notes.md`
- `reports/llamacpp_mvp_fast/20260328-160444-summary.json`
- TurboQuant: https://arxiv.org/abs/2504.19874
