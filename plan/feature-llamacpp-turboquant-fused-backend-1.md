---
goal: TurboQuant KV Cache için llama.cpp Fused/Native Backend Entegrasyonu
version: 1.0
date_created: 2026-03-28
last_updated: 2026-03-28
owner: TurboQuant Project
status: 'Planned'
tags: [feature, architecture, inference, kv-cache, llama.cpp, cuda, metal]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

Bu plan, TurboQuant araştırma/prototip kodunu `llama.cpp` tabanlı production inference hattına taşımak için adım adım uygulanabilir bir yol haritası sunar. Hedef; önce güvenli MVP (dequant-then-attention), ardından fused kernel optimizasyonları ile kaliteyi koruyup bellek tüketimini düşürmek ve decode/prefill performansını artırmaktır.

## 1. Requirements & Constraints

- **REQ-001**: `llama.cpp` içinde KV cache için en az iki yeni quant type tanımlanmalı (`turbo3`, `turbo4` veya eşdeğer).
- **REQ-002**: K/V cache yazım ve okuma yolunda quantize/dequantize akışı deterministik olmalı (aynı seed/ayar ile aynı çıktı).
- **REQ-003**: Uzun context senaryolarında kalite kaybı ölçülmeli (PPL, NIAH, uzun prompt stabilitesi).
- **REQ-004**: İlk fazda fused kernel zorunlu değildir; correctness-first yaklaşımı uygulanmalıdır.
- **REQ-005**: İkinci fazda CUDA ve/veya Metal fused path eklenerek dequant overhead azaltılmalıdır.
- **REQ-006**: K ve V için asimetrik bit dağıtımı desteklenmelidir (K için daha yüksek bit bütçesi opsiyonu).
- **REQ-007**: KV formatı bellek hesabı bit-accurate olmalı (packed bit accounting).
- **SEC-001**: Yeni kernel/path eklemeleri out-of-bounds erişim ve UB risklerine karşı guard/check içermeli.
- **SEC-002**: Input model/flag kombinasyonları için fail-fast hata mesajları üretmelidir (sessiz fallback yasak).
- **CON-001**: Upstream `llama.cpp` hızlı değiştiği için patch setleri küçük ve bağımsız tutulmalıdır.
- **CON-002**: Donanım farklılıkları (NVIDIA/Apple/CPU) nedeniyle benchmark sonuçları tek cihazla genellenmemelidir.
- **GUD-001**: Önce correctness, sonra perf; her perf değişikliğinde kalite regresyon testi zorunlu.
- **PAT-001**: Incremental rollout: non-fused MVP → hybrid path → fused path.
- **REQ-008**: Proxy-mode’den çıkış koşulu zorunlu: `turbo_real_available == true` ve strict run’da alias fallback olmamalı.
- **REQ-009**: Bu planın production-ready kabulü, paper-faithful kanıt planındaki kapı ile uyumlu olmalı (JSON + Markdown + strict no-proxy + quality metric present).

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: `llama.cpp` içinde non-fused TurboQuant KV cache MVP’sini çalışır hale getirmek.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | `llama.cpp` fork oluştur ve branch aç: `feature/turboquant-kv-mvp` |  |  |
| TASK-002 | Yeni KV quant type tanımları ekle (`ggml` type registry + metadata) |  |  |
| TASK-003 | KV write path’ine TurboQuant quantize ekle (K/V ayrı bit desteği) |  |  |
| TASK-004 | KV read path’ine dequant ekle (non-fused, mevcut attention path’e FP16/F32 buffer ile bağla) |  |  |
| TASK-005 | CLI flag ekle: `--cache-type-k turbo3|turbo4`, `--cache-type-v turbo3|turbo4` |  |  |
| TASK-006 | Runtime doğrulama logları ekle (aktif cache type, bit budget, packed bytes/token) |  |  |

### Implementation Phase 2

- GOAL-002: Kalite ve uzun context güvenilirliğini sayısal olarak kanıtlamak.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-007 | PPL benchmark harness’i ekle (baseline: f16/q8_0, karşılaştırma: turbo3/turbo4) |  |  |
| TASK-008 | NIAH tarzı retrieval testi ekle (4K→128K context aralığı) |  |  |
| TASK-009 | K/V asimetrik bit sweep script’i ekle (`K=4,V=3`, `K=5,V=3` vb.) |  |  |
| TASK-010 | Outlier-aware kanal stratejisi prototipi ekle (K’de yüksek RMS kanallara ekstra bit) |  |  |
| TASK-011 | Kabul kriterlerini netleştir: kalite düşüş eşiği + bellek kazanç eşiği |  |  |

### Implementation Phase 3

- GOAL-003: CUDA/Metal fused path ile performans darboğazını azaltmak.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-012 | Prefill için fused KQ/dequant kernel tasarımı (packed loads + vectorized unpack) |  |  |
| TASK-013 | Decode için fused V path tasarımı (sparse/thresholded dequant opsiyonu) |  |  |
| TASK-014 | Flash-attention entegrasyon noktalarında turbo cache type dispatch ekle |  |  |
| TASK-015 | Kernel profiler çıktıları ile darboğaz analizi (global mem, L2, occupancy) |  |  |
| TASK-016 | `dequant-then-cublas` fallback yolunu koru (fused başarısızsa güvenli fallback) |  |  |

### Implementation Phase 4

- GOAL-004: Production readiness, CI ve upstream’e hazırlanma.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-017 | Çoklu GPU/OS matrix benchmark CI job ekle (Linux CUDA, macOS Metal, CPU) |  |  |
| TASK-018 | OOM/invalid-flag/fallback senaryoları için e2e test ekle |  |  |
| TASK-019 | Dokümantasyon: kullanım, sınırlamalar, tuning rehberi, known issues |  |  |
| TASK-020 | PR setlerini böl: type infra, mvp path, tests, kernels, docs |  |  |
| TASK-021 | Upstream review için benchmark raporu + reproducer paketini hazırla |  |  |

## 3. Alternatives

- **ALT-001**: Sadece Python/HF yolunda kalmak. Reddedildi: production latency/throughput kazanımı sınırlı.
- **ALT-002**: Direkt fused kernel ile başlamak. Reddedildi: correctness doğrulanmadan optimizasyon riski yüksek.
- **ALT-003**: QJL stage tamamen kaldırmak. Kısmen değerlendirilebilir; fakat önce model/head_dim bazlı benchmark ile karar verilmeli.
- **ALT-004**: Sadece tek backend (CUDA) hedeflemek. Reddedildi: Apple ekosistemi ve CPU fallback için kapsayıcılık azalır.

## 4. Dependencies

- **DEP-001**: `llama.cpp` aktif fork ve derleme toolchain (CMake, CUDA toolkit / Xcode Metal toolchain).
- **DEP-002**: Benchmark datasetleri (WikiText-2, NIAH test prompt seti, opsiyonel LongBench türevleri).
- **DEP-003**: Model seti (küçük/orta/büyük; farklı head_dim içeren en az 3 model).
- **DEP-004**: Profiling araçları (Nsight Systems/Compute, Metal System Trace).

## 5. Files

- **FILE-001**: `llama.cpp` fork içinde `ggml` type tanım dosyaları (yeni turbo quant types).
- **FILE-002**: KV cache write/read path dosyaları (cache encode/decode).
- **FILE-003**: Attention / flash-attention dispatch dosyaları.
- **FILE-004**: Backend kernel dosyaları (CUDA `.cu`, Metal `.metal`).
- **FILE-005**: CLI parametre/parsing dosyaları.
- **FILE-006**: Benchmark scriptleri ve sonuç raporlayıcıları.
- **FILE-007**: Proje dokümantasyonu (`README`, tuning guide, limitations).

## 6. Testing

- **TEST-001**: Determinism test: aynı seed + aynı prompt ile KV encode/decode çıktısı aynı mı?
- **TEST-002**: Functional parity: turbo cache açık/kapalı durumunda inference crash olmadan tamamlanıyor mu?
- **TEST-003**: Quality regression: PPL farkı kabul eşiği içinde mi? (ör. <= %5 hedef, model bazlı).
- **TEST-004**: Long-context retrieval: NIAH başarı oranı baseline’a yakın mı?
- **TEST-005**: Performance benchmark: prefill/decode tok/s; fused vs non-fused karşılaştırması.
- **TEST-006**: Memory accounting: bytes/token ölçümü teorik packed hesapla uyumlu mu?
- **TEST-007**: Stress test: yüksek context + multi-GPU + OOM fallback senaryoları.

## 7. Risks & Assumptions

- **RISK-001**: Fused kernel karmaşıklığı kalite regresyonu veya sessiz hesap hatası üretebilir.
- **RISK-002**: Upstream `llama.cpp` değişiklikleri patch çakışmalarını artırabilir.
- **RISK-003**: Model bazlı dağılım farkları tek bir bit config’i evrensel kılmayabilir.
- **RISK-004**: QJL stage bazı düşük head_dim rejimlerinde variance kaynaklı kalite düşüşü yapabilir.
- **ASSUMPTION-001**: İlk production etkisi, bellek kazanımı üzerinden gelir; hız kazanımı fused fazdan sonra belirginleşir.
- **ASSUMPTION-002**: K/V asimetrik bit tahsisi, uniform bite göre daha iyi kalite/maliyet dengesi verir.

## 8. Related Specifications / Further Reading

- Paper-faithful sprint lock plan (cross-gate):
  - `plan/feature-llamacpp-paper-faithful-codec-and-vram-proof-1.md`
- Integration contract notes:
  - `docs/llama_cpp_integration_notes.md`
- TurboQuant paper: https://arxiv.org/abs/2504.19874
- PolarQuant paper: https://arxiv.org/abs/2502.02617
- QJL paper: https://dl.acm.org/doi/10.1609/aaai.v39i24.34773
- llama.cpp discussion thread: https://github.com/ggml-org/llama.cpp/discussions/20969
- Current project validation outputs:
  - `reports/hf_attention_asymmetric_validation_apples_to_apples.json`
  - `reports/hf_attention_asymmetric_validation_apples_to_apples.md`

## 9. Proxy-mode exit conditions & decision gate

Fused backend workstream “done” sayılmadan önce aşağıdaki kapı birlikte geçilmelidir:

1. `--list-kv-cache-types` çıktısında `turbo3 : real` ve `turbo4 : real`
2. `--require-real-turbo` ile compare run proxy alias üretmeden tamamlanır
3. Aynı run için compare summary JSON + compare markdown üretilir
4. Compare satırlarında `tokens_per_s`, `peak_gpu_mem_mb`, `quality_metric` alanları mevcut olur

Bu kapı, `feature-llamacpp-paper-faithful-codec-and-vram-proof-1.md` ile ortak kabul kriteridir.
