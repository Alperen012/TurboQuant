import numpy as np

from turboquant.polar_quant import PolarQuantizer
from turboquant.turboquant import TurboQuant


def test_polar_quant_profiled_methods_return_timings():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 64)).astype(np.float32)

    q = PolarQuantizer(dim=64, bits=3, rotation_seed=1, codebook_seed=1)
    block, qstats = q.quantize_profiled(x)
    x_hat, dstats = q.dequantize_profiled(block)

    assert x_hat.shape == x.shape
    assert "total_ms" in qstats and qstats["total_ms"] >= 0.0
    assert "total_ms" in dstats and dstats["total_ms"] >= 0.0


def test_turboquant_profiled_methods_return_timings():
    rng = np.random.default_rng(1)
    keys = rng.standard_normal((256, 64)).astype(np.float32)
    queries = rng.standard_normal((16, 64)).astype(np.float32)

    tq = TurboQuant(dim=64, bits=3, use_qjl=True, qjl_sketch_dim=128, rotation_seed=3, codebook_seed=3, qjl_seed=3)
    block, qstats = tq.quantize_profiled(keys)
    scores, sstats = tq.estimate_inner_products_profiled(queries, block)

    assert scores.shape == (16, 256)
    assert "total_ms" in qstats and qstats["total_ms"] >= 0.0
    assert "total_ms" in sstats and sstats["total_ms"] >= 0.0
