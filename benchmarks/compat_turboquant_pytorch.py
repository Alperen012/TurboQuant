"""Compatibility benchmark against tonbistudio/turboquant-pytorch when available."""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np

from turboquant.metrics import cosine_similarity, mse
from turboquant.polar_quant import PolarQuantizer


def _load_external_module(path: str):
    spec = importlib.util.spec_from_file_location("external_turboquant", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external-path",
        default="",
        help="Path to turboquant-pytorch turboquant.py file for optional comparison",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    x = rng.standard_normal((512, 128)).astype(np.float32)

    ours = PolarQuantizer(dim=128, bits=3, rotation_seed=7, codebook_seed=7)
    block = ours.quantize(x)
    x_hat = ours.dequantize(block)

    print("[ours] mse=%.6f cosine=%.6f" % (mse(x, x_hat), cosine_similarity(x, x_hat)))

    if not args.external_path:
        print("[compat] external implementation path not provided; skipped")
        return

    ext = _load_external_module(args.external_path)
    if not hasattr(ext, "TurboQuantMSE"):
        print("[compat] TurboQuantMSE not found in external module; skipped")
        return

    print("[compat] external module loaded; adapter wiring pending in Phase 5")


if __name__ == "__main__":
    main()
