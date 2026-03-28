# TurboQuant Reproducibility Report

Generated: 2026-03-28T08:06:20.221884+00:00

## Environment

- OS: Windows-10-10.0.26200-SP0
- Python: 3.11.2
- Processor: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel

## Benchmark Smoke (`benchmarks/run_benchmarks.py --smoke`)

- Exit code: 0

```text
bits=2 mse=19.053171 compression=14.22x elapsed=68.68ms
bits=3 mse=4.265454 compression=9.85x elapsed=77.87ms
bits=4 mse=0.735626 compression=7.53x elapsed=72.49ms
```

## Compatibility Benchmark (`benchmarks/compat_turboquant_pytorch.py`)

- Exit code: 0

```text
[ours] mse=4.199546 cosine=0.773019
[compat] external implementation path not provided; skipped
```

## Long-Context Validation (`benchmarks/validate_long_context.py`)

- Exit code: 0

```text
seq_len	cosine_mean	top1	top5	compression
512	0.350401	0.023	0.148	2.78x
2048	0.350508	0.016	0.070	2.78x
8192	0.355520	0.008	0.039	2.78x
```

## Long-Context JSON Snapshot

```json
{
  "config": {
    "seq_lens": [
      512,
      2048,
      8192
    ],
    "dim": 128,
    "layers": 8,
    "heads": 2,
    "bits": 3,
    "qjl": true,
    "qjl_sketch_dim": 128,
    "queries": 8,
    "seed": 0
  },
  "results": [
    {
      "seq_len": 512,
      "cosine_mean": 0.35040121559693516,
      "top1_match": 0.0234375,
      "top5_match": 0.1484375,
      "compression_ratio": 2.782608695652174
    },
    {
      "seq_len": 2048,
      "cosine_mean": 0.3505084017521378,
      "top1_match": 0.015625,
      "top5_match": 0.0703125,
      "compression_ratio": 2.782608695652174
    },
    {
      "seq_len": 8192,
      "cosine_mean": 0.35551969033846376,
      "top1_match": 0.0078125,
      "top5_match": 0.0390625,
      "compression_ratio": 2.782608695652174
    }
  ]
}
```
