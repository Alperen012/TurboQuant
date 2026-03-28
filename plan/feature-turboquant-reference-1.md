---
goal: Complete reference implementation of TurboQuant (PolarQuant + optional QJL residual) with validation harness
version: 1.0
date_created: 2026-03-28
last_updated: 2026-03-28
owner: TurboQuant Workspace
status: Planned
tags: [feature, algorithm, quantization, llm, research]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

This plan defines a deterministic path to build a complete, research-grade **reference implementation** of TurboQuant from scratch in this repository, including reproducible evaluation artifacts and optional acceleration paths.

## 1. Requirements & Constraints

- **REQ-001**: Implement PolarQuant core path for vector/KV compression and decompression.
- **REQ-002**: Implement optional QJL residual correction path as a second stage.
- **REQ-003**: Support configurable bit-widths and block/group sizes.
- **REQ-004**: Include deterministic random rotation/preconditioning with fixed seed support.
- **REQ-005**: Include offline codebook/centroid generation and persistent storage.
- **REQ-006**: Provide benchmark scripts for distortion, memory ratio, and runtime.
- **REQ-007**: Provide long-context quality validation scripts for model-side experiments.
- **SEC-001**: No remote code execution from downloaded artifacts.
- **CON-001**: Current repository has no source code; all components must be created from scratch.
- **CON-002**: Hardware-specific speed claims are out of scope unless measured on target devices.
- **CON-003**: Exact paper parity requires target-model/dataset/hardware replication.
- **GUD-001**: Keep algorithm modules framework-agnostic (NumPy-first).
- **PAT-001**: Separate algorithm correctness from backend optimization (reference-first design).

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Bootstrap repository and deterministic reproducibility foundations.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Create package layout: `src/turboquant`, `tests`, `benchmarks`, `scripts`, `configs` |  |  |
| TASK-002 | Add `pyproject.toml`, lock dependencies (NumPy/SciPy/pytest/matplotlib) |  |  |
| TASK-003 | Add deterministic utilities: seed manager, dtype policy, precision guards |  |  |
| TASK-004 | Add CI workflow for lint + tests + benchmark smoke checks |  |  |

### Implementation Phase 2

- GOAL-002: Implement PolarQuant reference path end-to-end.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-005 | Implement rotation module (`rotation.py`): dense orthogonal + fast transform interface |  |  |
| TASK-006 | Implement codebook module (`codebook.py`): Lloyd-Max centroid generation and caching |  |  |
| TASK-007 | Implement PolarQuant encode/decode (`polar_quant.py`) with packed bitstream support |  |  |
| TASK-008 | Implement quantization utilities (`packing.py`, `metrics.py`) for distortion/memory stats |  |  |

### Implementation Phase 3

- GOAL-003: Implement QJL residual path and full TurboQuant composition.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-009 | Implement QJL projection + sign-bit sketch (`qjl.py`) with unbiased estimator APIs | ✅ | 2026-03-28 |
| TASK-010 | Implement two-stage composer (`turboquant.py`): PolarQuant + optional QJL residual | ✅ | 2026-03-28 |
| TASK-011 | Add API layer (`api.py`) for `quantize`, `dequantize`, `dot_estimate` | ✅ | 2026-03-28 |
| TASK-012 | Add serialization format (`io.py`) for compressed blocks and metadata | ✅ | 2026-03-28 |

### Implementation Phase 4

- GOAL-004: Validate correctness and match expected theoretical behavior.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-013 | Unit tests for each module (`tests/test_*.py`) including edge cases and shape/dtype checks | ✅ | 2026-03-28 |
| TASK-014 | Statistical tests: coordinate concentration after rotation and distribution sanity checks | ✅ | 2026-03-28 |
| TASK-015 | Distortion tests vs bit-width table and baseline quantizers | ✅ | 2026-03-28 |
| TASK-016 | Determinism tests across seeds/platforms with tolerances | ✅ | 2026-03-28 |

### Implementation Phase 5

- GOAL-005: Integrate model-side KV cache pathway and benchmarking harness.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-017 | Add framework adapter (`kv_adapter.py`) for mock attention/KV pipeline | ✅ | 2026-03-28 |
| TASK-018 | Add benchmark suite (`benchmarks/run_benchmarks.py`) for memory/runtime/distortion | ✅ | 2026-03-28 |
| TASK-019 | Add long-context validation scripts (`benchmarks/validate_long_context.py`) | ✅ | 2026-03-28 |
| TASK-020 | Produce reproducibility report (`reports/baseline_report.md`) with environment fingerprint | ✅ | 2026-03-28 |
| TASK-025 | Add compatibility benchmark (`benchmarks/compat_turboquant_pytorch.py`) to compare distortion/inner-product metrics against `tonbistudio/turboquant-pytorch` | ✅ | 2026-03-28 |

### Implementation Phase 6

- GOAL-006: Optional acceleration and production hardening.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-021 | Add optional C/CUDA extension interfaces behind feature flags | ✅ | 2026-03-28 |
| TASK-022 | Add profiling hooks and hot-path microbenchmarks | ✅ | 2026-03-28 |
| TASK-023 | Add failure-mode tests: saturation, outliers, high-context drift | ✅ | 2026-03-28 |
| TASK-024 | Prepare integration notes for `llama.cpp`/other inference stacks | ✅ | 2026-03-28 |

## 3. Alternatives

- **ALT-001**: Implement GPU kernels first. Rejected because correctness-first is lower risk.
- **ALT-002**: Implement only PolarQuant and skip QJL. Rejected for completeness relative to two-stage algorithm.
- **ALT-003**: Build directly in `llama.cpp` fork. Rejected due to high iteration cost during early debugging.

## 4. Dependencies

- **DEP-001**: Python 3.10+
- **DEP-002**: NumPy, SciPy
- **DEP-003**: pytest
- **DEP-004**: Optional PyTorch/Transformers for model-side validation
- **DEP-005**: Optional CUDA toolkit for acceleration phase

## 5. Files

- **FILE-001**: `src/turboquant/rotation.py` — Rotation/preconditioning logic
- **FILE-002**: `src/turboquant/codebook.py` — Lloyd-Max centroid generation
- **FILE-003**: `src/turboquant/polar_quant.py` — PolarQuant encode/decode
- **FILE-004**: `src/turboquant/qjl.py` — QJL residual sketch and estimators
- **FILE-005**: `src/turboquant/turboquant.py` — Two-stage composition
- **FILE-006**: `src/turboquant/api.py` — Public API
- **FILE-007**: `src/turboquant/io.py` — Serialization/deserialization
- **FILE-008**: `tests/test_rotation.py` — Rotation tests
- **FILE-009**: `tests/test_polar_quant.py` — PolarQuant tests
- **FILE-010**: `tests/test_qjl.py` — QJL tests
- **FILE-011**: `tests/test_turboquant.py` — End-to-end tests
- **FILE-012**: `benchmarks/run_benchmarks.py` — Benchmark runner
- **FILE-013**: `benchmarks/validate_long_context.py` — Long-context validation harness

## 6. Testing

- **TEST-001**: Unit test coverage >= 90% for `src/turboquant/*`
- **TEST-002**: Bit-pack roundtrip exactness tests
- **TEST-003**: Distortion trend monotonicity across bit-widths
- **TEST-004**: Determinism checks with fixed seeds
- **TEST-005**: Runtime smoke benchmarks in CI
- **TEST-006**: Integration test on synthetic KV attention pipeline

## 7. Risks & Assumptions

- **RISK-001**: Mismatch between paper notation and implementation details may cause subtle metric gaps.
- **RISK-002**: Hardware backend variance can alter observed speedups.
- **RISK-003**: Long-context quality behavior may differ across model architectures.
- **ASSUMPTION-001**: Paper-provided method descriptions are sufficient for faithful reference implementation.
- **ASSUMPTION-002**: Initial target is correctness and reproducibility, not maximal throughput.

## 8. Related Specifications / Further Reading

- https://arxiv.org/abs/2504.19874
- https://arxiv.org/abs/2502.02617
- https://arxiv.org/abs/2406.03482
- https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
