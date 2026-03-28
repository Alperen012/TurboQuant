---
goal: Integrate Hugging Face open-source LLM loading and KV-cache TurboQuant emulation workflow
version: 1.0
date_created: 2026-03-28
last_updated: 2026-03-28
owner: TurboQuant Workspace
status: Planned
tags: [feature, integration, huggingface, transformers, kv-cache, inference]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

This plan defines the implementation required to download/load open-source Hugging Face LLMs, apply TurboQuant KV-cache quantization emulation, and run comparable baseline vs quantized-cache generation experiments.

## 1. Requirements & Constraints

- **REQ-001**: Support loading Hugging Face CausalLM models by model ID.
- **REQ-002**: Support tokenizer loading and prompt-to-generation workflow.
- **REQ-003**: Support KV-cache quantize/dequantize emulation using current TurboQuant APIs.
- **REQ-004**: Provide baseline vs quantized-cache run outputs and comparison metrics.
- **REQ-005**: Provide per-layer cache distortion and approximate compression metrics.
- **REQ-006**: Keep existing NumPy-first core unchanged; integration layer must be optional.
- **SEC-001**: No execution of untrusted remote code (`trust_remote_code=False` by default).
- **CON-001**: Full native compressed-cache runtime is out of scope for first integration pass.
- **CON-002**: Initial implementation targets CausalLM-compatible architectures in `transformers`.
- **GUD-001**: Fail gracefully when optional deps (`torch`, `transformers`) are missing.
- **PAT-001**: Keep HF-specific code isolated from core algorithm modules.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Add optional HF integration module and dependency wiring.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add `src/turboquant/hf_integration.py` utilities for KV flatten/restore + quantization helpers | ✅ | 2026-03-28 |
| TASK-002 | Add optional `hf` dependency set in `pyproject.toml` (`torch`, `transformers`, `accelerate`) | ✅ | 2026-03-28 |
| TASK-003 | Export HF integration entry points from package root (safe optional import) | ✅ | 2026-03-28 |

### Implementation Phase 2

- GOAL-002: Implement executable script for baseline vs quantized-cache run.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-004 | Add `scripts/run_hf_turboquant_demo.py` with model download/load by model ID | ✅ | 2026-03-28 |
| TASK-005 | Add quantized-cache emulation generation loop (quantize->dequantize cache each step) | ✅ | 2026-03-28 |
| TASK-006 | Add metrics output: logits deltas, top-1 agreement, cache MSE, compression estimate | ✅ | 2026-03-28 |

### Implementation Phase 3

- GOAL-003: Validation and user workflow documentation.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-007 | Add lightweight tests for helper utilities (shape/dtype/roundtrip invariants) | ✅ | 2026-03-28 |
| TASK-008 | Update `README.md` with install and run instructions for HF path | ✅ | 2026-03-28 |
| TASK-009 | Run `pytest` + script smoke validation and record report in `reports/` | ✅ | 2026-03-28 |

## 3. Alternatives

- **ALT-001**: Patch `transformers` internals directly. Rejected due maintenance risk.
- **ALT-002**: Implement full compressed-cache kernel runtime immediately. Rejected for complexity-first risk.
- **ALT-003**: Limit to offline cache analysis only. Rejected because user asked to run model too.

## 4. Dependencies

- **DEP-001**: `torch`
- **DEP-002**: `transformers`
- **DEP-003**: `accelerate` (optional runtime helper)

## 5. Files

- **FILE-001**: `src/turboquant/hf_integration.py` — HF KV quantization/emulation helpers
- **FILE-002**: `scripts/run_hf_turboquant_demo.py` — runnable integration script
- **FILE-003**: `pyproject.toml` — optional HF dependencies
- **FILE-004**: `README.md` — user instructions for HF run path
- **FILE-005**: `tests/test_hf_integration_helpers.py` — helper-level tests
- **FILE-006**: `reports/hf_demo_report.md` — execution summary

## 6. Testing

- **TEST-001**: Helper-level tensor shape roundtrip and finite-value checks.
- **TEST-002**: Existing suite remains green after integration changes.
- **TEST-003**: Script argument parsing and dry-run behavior validation.
- **TEST-004**: End-to-end smoke run on a small model (user hardware permitting).

## 7. Risks & Assumptions

- **RISK-001**: Larger HF models may exceed local VRAM/RAM.
- **RISK-002**: Architecture-specific cache formats may vary.
- **RISK-003**: Quantized-cache emulation may add runtime overhead in Python loops.
- **ASSUMPTION-001**: User can access Hugging Face model downloads.
- **ASSUMPTION-002**: CausalLM outputs include `past_key_values` in expected format.

## 8. Related Specifications / Further Reading

- https://huggingface.co/docs/transformers/main_classes/model
- https://huggingface.co/docs/transformers/generation_strategies
- https://arxiv.org/abs/2504.19874
