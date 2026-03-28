import numpy as np

from turboquant.kv_adapter import MockKVCacheAdapter
from turboquant.turboquant import TurboQuant


def test_saturation_stress_no_nan_or_inf():
    rng = np.random.default_rng(0)
    keys = (rng.standard_normal((256, 64)) * 1e6).astype(np.float32)
    queries = (rng.standard_normal((32, 64)) * 1e6).astype(np.float32)

    tq = TurboQuant(dim=64, bits=3, use_qjl=True, qjl_sketch_dim=128, rotation_seed=1, codebook_seed=1, qjl_seed=1)
    block = tq.quantize(keys)
    scores = tq.estimate_inner_products(queries, block)

    assert np.isfinite(scores).all()


def test_outlier_channel_stress_stable_outputs():
    rng = np.random.default_rng(1)
    keys = rng.standard_normal((512, 64)).astype(np.float32)
    keys[:, 0] *= 1e4  # severe outlier channel
    queries = rng.standard_normal((32, 64)).astype(np.float32)

    tq = TurboQuant(dim=64, bits=3, use_qjl=True, qjl_sketch_dim=256, rotation_seed=2, codebook_seed=2, qjl_seed=2)
    block = tq.quantize(keys)
    mse_recon = tq.dequantize_mse(block)
    scores = tq.estimate_inner_products(queries, block)

    assert np.isfinite(mse_recon).all()
    assert np.isfinite(scores).all()


def test_high_context_drift_within_guardrail():
    adapter = MockKVCacheAdapter(dim=128, n_layers=6, n_heads=2, bits=3, use_qjl=True, qjl_sketch_dim=128, seed=5)
    results = adapter.validate_long_context([512, 2048, 8192], n_queries=8)

    cos_vals = [r.cosine_mean for r in results]

    assert min(cos_vals) > 0.20
    assert (max(cos_vals) - min(cos_vals)) < 0.10
