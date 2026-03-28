# Decision Report: Real TurboQuant Codec Gate

**Run ID**: `<pending>`
**Date**: `<pending>`

## Gate Checklist

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1 | Proxy aliases removed | ⬜ pending | `turbo_implementation_mode` field in precheck |
| 2 | `turbo_real_available == true` | ⬜ pending | KV type probe output |
| 3 | `--require-real-turbo` gate passed | ⬜ pending | Exit code 0, no strict violations |
| 4 | Telemetry `effective == requested` | ⬜ pending | `turbo_telemetry` in summary JSON |
| 5 | Quality metric within bound | ⬜ pending | `quality_metric` per variant row |
| 6 | VRAM delta observed | ⬜ pending | `peak_gpu_mem_mb` per variant row |
| 7 | tokens/s regression acceptable | ⬜ pending | `tokens_per_s` per variant vs baseline |

## Metrics Summary

| variant | tokens/s | peak_gpu_mem_mb | quality_metric | effective_type |
|---------|----------|-----------------|----------------|----------------|
| baseline_q8 | — | — | — | q8_0 |
| turbo3 | — | — | — | — |
| turbo4 | — | — | — | — |

## Decision

⬜ **PASS** — All gates met. Real TurboQuant codec is paper-faithful.
⬜ **FAIL** — One or more gates not met. See details above.

## Notes

_Fill in after running `python scripts/run_llamacpp_mvp_benchmark.py --config configs/llamacpp_mvp_compare.json --compare --require-real-turbo --emit-compare-md`_
