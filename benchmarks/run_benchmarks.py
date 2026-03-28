"""Basic reference benchmarks for Phase 1/2."""

from __future__ import annotations

import argparse
import time

import numpy as np

from turboquant.metrics import mse
from turboquant.polar_quant import PolarQuantizer


def run(smoke: bool = False) -> None:
    dim = 128
    n = 512 if smoke else 4096
    x = np.random.default_rng(123).standard_normal((n, dim)).astype(np.float32)

    for bits in (2, 3, 4):
        q = PolarQuantizer(dim=dim, bits=bits, rotation_seed=42, codebook_seed=42)

        t0 = time.perf_counter()
        block = q.quantize(x)
        x_hat = q.dequantize(block)
        elapsed_ms = (time.perf_counter() - t0) * 1_000

        ratio = (x.nbytes / (block.packed_indices.nbytes + block.norms.nbytes))
        err = mse(x, x_hat)
        print(
            f"bits={bits} mse={err:.6f} compression={ratio:.2f}x elapsed={elapsed_ms:.2f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(smoke=args.smoke)


if __name__ == "__main__":
    main()
