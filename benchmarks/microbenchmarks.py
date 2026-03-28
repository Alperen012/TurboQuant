"""Phase 6 microbenchmarks for quantization/dequantization/score estimation paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from turboquant.turboquant import TurboQuant


def run_case(seq_len: int, dim: int, bits: int, use_qjl: bool, seed: int) -> dict[str, float | int | bool]:
    rng = np.random.default_rng(seed + seq_len + dim)
    keys = rng.standard_normal((seq_len, dim), dtype=np.float32)
    queries = rng.standard_normal((16, dim), dtype=np.float32)

    tq = TurboQuant(
        dim=dim,
        bits=bits,
        use_qjl=use_qjl,
        qjl_sketch_dim=128,
        rotation_seed=seed,
        codebook_seed=seed,
        qjl_seed=seed,
    )

    block, qstats = tq.quantize_profiled(keys)
    _, sstats = tq.estimate_inner_products_profiled(queries, block)

    total_ms = qstats["total_ms"] + sstats["total_ms"]

    return {
        "seq_len": seq_len,
        "dim": dim,
        "bits": bits,
        "use_qjl": use_qjl,
        "quant_total_ms": qstats["total_ms"],
        "score_total_ms": sstats["total_ms"],
        "end_to_end_ms": total_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lens", default="512,2048,8192")
    parser.add_argument("--dims", default="64,128")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", default="reports/microbenchmarks.json")
    args = parser.parse_args()

    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]

    rows: list[dict[str, float | int | bool]] = []
    for d in dims:
        for s in seq_lens:
            rows.append(run_case(s, d, args.bits, False, args.seed))
            rows.append(run_case(s, d, args.bits, True, args.seed))

    print("seq_len\tdim\tqjl\tquant_ms\tscore_ms\te2e_ms")
    for r in rows:
        print(
            f"{r['seq_len']}\t{r['dim']}\t{int(bool(r['use_qjl']))}\t"
            f"{r['quant_total_ms']:.2f}\t{r['score_total_ms']:.2f}\t{r['end_to_end_ms']:.2f}"
        )

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
