-
goal: Paper-faithful TurboQuant codec + real LLM VRAM proof sprint lock
version: 1.0
date_created: 2026-03-28
last_updated: 2026-03-28
owner: TurboQuant Project
status: 'Completed'
tags: [feature, llama.cpp, turboquant, benchmark, vram, quality, validation]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

Bu plan, mevcut proxy-mode (`turbo3->q4_0`, `turbo4->q5_0`) durumundan çıkarak makaleye sadık özgün codec yolunu gerçek LLM üzerinde ölçülebilir şekilde doğrulamak için hazırlanmıştır. Sprint tamamlanma şartı: aynı model/prompt/batch altında baseline vs paper-method karşılaştırmasında `tokens/s`, `peak_gpu_mem_mb`, `quality_metric` alanlarını otomatik ve tekrarlanabilir üretmek.

## 1. Requirements & Constraints

- **REQ-001**: `turbo3/turbo4` alias/proxy path yerine gerçek codec backend yolu kullanılmalı (no alias fallback in strict mode).
- **REQ-002**: Runner raporuna her varyant için `tokens_per_s` (veya mevcut `mean_of_means` ile eşlenmiş throughput), `peak_gpu_mem_mb`, `quality_metric` eklenmeli.
- **REQ-003**: Ölçüm aynı model, aynı prompt/prefill/decode ayarları, aynı batch koşulunda baseline ile kıyaslanmalı.
- **REQ-004**: `--require-real-turbo` açıkken proxy alias tespit edilirse run fail etmeli (mevcut gate korunacak).
- **REQ-005**: Çıktı hem JSON hem Markdown özet üretmeli.
- **REQ-006**: Ölçüm altyapısı yoksa raporda `null` + gerekçe üretmeli (sessiz kayıp yasak).
- **SEC-001**: Dış komut çağrılarında timeout ve parse guard korunmalı.
- **CON-001**: Bu repo `llama.cpp`’yi patch etmiyor; codec implementasyonu harici forkta yapılacak, bu repoda entegrasyon/ölçüm ve gate değişiklikleri yapılacak.
- **GUD-001**: Önce doğruluk ve ölçülebilirlik, sonra performans optimizasyonu.
- **PAT-001**: Incremental: ölçüm altyapısı -> kalite metriği -> strict compare raporu.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Benchmark runner içinde metrik yüzeyini genişletmek (VRAM + kalite + karşılaştırmalı tablo girdileri).

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | `scripts/run_llamacpp_mvp_benchmark.py` içinde yeni yardımcı fonksiyon ekle: `_sample_peak_gpu_mem_mb(cfg: dict[str, Any], run_stdout: str, run_stderr: str) -> float | None`. Öncelik: `nvidia-smi` sorgusu, alternatif: stderr parser (`peak.*(MiB|MB)` regex). | ✅ | 2026-03-28 |
| TASK-002 | `scripts/run_llamacpp_mvp_benchmark.py` içinde `_extract_tokens_per_s(parsed: dict[str, Any]) -> float | None` ekle. Kural: varsa doğrudan parse edilen tg/pp satırlarından aggregate, yoksa `mean_of_means` fallback. | ✅ | 2026-03-28 |
| TASK-003 | `scripts/run_llamacpp_mvp_benchmark.py` içine kalite metriği entegrasyon noktası ekle: `_compute_quality_metric(cfg, variant) -> dict[str, Any]` (çıktı: `{ "quality_metric": float|None, "quality_metric_name": str|None, "quality_metric_source": str }`). İlk sürümde opsiyonel external JSON okuyucu (`quality_metric_file`). | ✅ | 2026-03-28 |
| TASK-004 | `summary_rows` nesnesine alan ekle: `tokens_per_s`, `peak_gpu_mem_mb`, `quality_metric`, `quality_metric_name`, `quality_metric_source`. | ✅ | 2026-03-28 |
| TASK-005 | `summary` root nesnesine `metrics_schema_version` ve `comparison_axes` ekle (`["tokens_per_s","peak_gpu_mem_mb","quality_metric"]`). | ✅ | 2026-03-28 |

### Implementation Phase 2

- GOAL-002: Config ve rapor üretimini yeni metrikleri zorunlu/denetlenebilir hale getirmek.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-006 | `configs/llamacpp_mvp_compare.json` ve `configs/llamacpp_mvp_compare_fast.json` dosyalarına opsiyonel metrik anahtarları ekle: `vram_probe_mode`, `quality_metric_file`, `quality_metric_name`, `quality_metric_key`. | ✅ | 2026-03-28 |
| TASK-007 | `scripts/generate_reproducibility_report.py` içinde (veya yeni `scripts/generate_llamacpp_compare_report.py` dosyasında) Markdown tablo üret: `variant | tokens/s | peak_gpu_mem_mb | quality_metric`. | ✅ | 2026-03-28 |
| TASK-008 | `README.md` llama.cpp bölümüne yeni metrik alanlarının anlamı ve fallback davranışı dokümante et. | ✅ | 2026-03-28 |

### Implementation Phase 3

- GOAL-003: Strict gate ile paper-faithful hedefine hizalama ve regresyon güvenliği.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-009 | `scripts/run_llamacpp_mvp_benchmark.py` strict çıktısına ilave gerekçe ekle: alias/proxy veya kalite/VRAM metriği eksikliği nedeniyle “paper-proof incomplete”. | ✅ | 2026-03-28 |
| TASK-010 | `tests/test_phase4_validation.py` veya yeni `tests/test_llamacpp_mvp_metrics_schema.py` içinde JSON şema testi yaz: her satırda üç metrik anahtarı bulunmalı (değer `null` olabilir, ama anahtar zorunlu). | ✅ | 2026-03-28 |
| TASK-011 | Yeni test: strict compare run’ında proxy alias varsa exit code 3 + `strict_violations` dolu kalmalı (mevcut davranış korunur). | ✅ | 2026-03-28 |
| TASK-012 | Yeni test: metrics raporu üretildiğinde markdown tablosunda `tokens/s`, `peak_gpu_mem_mb`, `quality_metric` sütunları görünmeli. | ✅ | 2026-03-28 |

### Implementation Phase 4

- GOAL-004: Dış bağımlı gerçek codec entegrasyonu için handoff kontratı oluşturmak (llama.cpp fork).

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-013 | `docs/llama_cpp_integration_notes.md` içine “paper-faithful codec contract” bölümü ekle: gerekli CLI/telemetry çıktıları (`--list-kv-cache-types` real status, memory peak report formatı). | ✅ | 2026-03-28 |
| TASK-014 | `plan/feature-llamacpp-turboquant-fused-backend-1.md` ile çapraz referans ekle: “proxy-mode’den çıkış koşulları” ve kabul kriteri (`turbo_real_available == true`). | ✅ | 2026-03-28 |
| TASK-015 | Karar kapısı tanımı ekle: “Done only if baseline vs turbo compare JSON + markdown + strict gate pass (no proxy) + quality metric present”. | ✅ | 2026-03-28 |

## 3. Alternatives

- **ALT-001**: VRAM ölçümünü tamamen manuel almak (nvidia-smi ekran görüntüsü). Reddedildi: tekrarlanabilir ve makinece doğrulanabilir değil.
- **ALT-002**: `quality_metric` alanını sonraya bırakmak. Reddedildi: paper-uyumlu “done” tanımı kapanmıyor.
- **ALT-003**: Tüm metrikleri sadece raw text’e yazmak. Reddedildi: otomasyon ve CI karşılaştırması zorlaşıyor.

## 4. Dependencies

- **DEP-001**: Yerel GPU sürücüsü + `nvidia-smi` erişimi (NVIDIA ortamında).
- **DEP-002**: `llama.cpp` binary’nin `--list-kv-cache-types` probe çıktısı.
- **DEP-003**: Kalite metrik kaynağı (ör. ayrı JSON üreten validation script).

## 5. Files

- **FILE-001**: `scripts/run_llamacpp_mvp_benchmark.py` — metrik toplama ve strict raporlama genişletme.
- **FILE-002**: `configs/llamacpp_mvp_compare.json` — metrik config alanları.
- **FILE-003**: `configs/llamacpp_mvp_compare_fast.json` — metrik config alanları.
- **FILE-004**: `scripts/generate_reproducibility_report.py` (veya yeni rapor scripti) — compare markdown tablosu.
- **FILE-005**: `tests/test_phase4_validation.py` (veya yeni test dosyası) — metrics schema ve strict davranış testleri.
- **FILE-006**: `README.md` — usage + metric semantics.
- **FILE-007**: `docs/llama_cpp_integration_notes.md` — external codec kontratı.

## 6. Testing

- **TEST-001**: Unit test: `_detect_proxy_aliases` mevcut davranışını korur.
- **TEST-002**: Unit test: summary row her zaman üç metrik alanını taşır.
- **TEST-003**: Integration-like test: strict alias violation durumunda exit code 3.
- **TEST-004**: Report test: markdown tablosu zorunlu sütunları içerir.
- **TEST-005**: Config parse test: yeni opsiyonel metrik alanları backward-compatible.

## 7. Risks & Assumptions

- **RISK-001**: `nvidia-smi` parse formatı sürüme göre farklı olabilir.
- **RISK-002**: Kalite metriği farklı scriptlerden geldiği için anahtar adları heterojen olabilir.
- **RISK-003**: Gerçek codec implementasyonu bu repo dışında olduğundan strict-pass dış bağımlıdır.
- **ASSUMPTION-001**: `quality_metric` ilk sprintte external JSON adaptörü ile beslenebilir.
- **ASSUMPTION-002**: `tokens_per_s` için `mean_of_means` kısa vadede yeterli proxy metriktir.

## 8. Related Specifications / Further Reading

- `plan/feature-llamacpp-turboquant-fused-backend-1.md`
- `docs/llama_cpp_integration_notes.md`
- `reports/llamacpp_mvp_fast/*-summary.json`
- TurboQuant: https://arxiv.org/abs/2504.19874
- PolarQuant: https://arxiv.org/abs/2502.02617
- QJL-style background: https://arxiv.org/abs/2406.03482
