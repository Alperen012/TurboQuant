"""Long-context validation harness for TurboQuant using the mock KV adapter."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from turboquant.kv_adapter import MockKVCacheAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lens", default="512,2048,8192")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--qjl", action="store_true", default=True)
    parser.add_argument("--qjl-sketch-dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-json",
        default="reports/long_context_validation.json",
    )
    args = parser.parse_args()

    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]

    adapter = MockKVCacheAdapter(
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        bits=args.bits,
        use_qjl=args.qjl,
        qjl_sketch_dim=args.qjl_sketch_dim,
        seed=args.seed,
    )

    results = adapter.validate_long_context(seq_lens, n_queries=args.queries)

    print("seq_len\tcosine_mean\ttop1\ttop5\tcompression")
    for r in results:
        print(
            f"{r.seq_len}\t{r.cosine_mean:.6f}\t{r.top1_match:.3f}\t{r.top5_match:.3f}\t{r.compression_ratio:.2f}x"
        )

    payload = {
        "config": {
            "seq_lens": seq_lens,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "bits": args.bits,
            "qjl": args.qjl,
            "qjl_sketch_dim": args.qjl_sketch_dim,
            "queries": args.queries,
            "seed": args.seed,
        },
        "results": [asdict(r) for r in results],
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
