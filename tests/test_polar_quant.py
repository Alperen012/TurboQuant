import numpy as np

from turboquant.metrics import mse
from turboquant.polar_quant import PolarQuantizer


def test_polar_quant_roundtrip_shapes():
    x = np.random.default_rng(0).standard_normal((64, 32)).astype(np.float32)
    q = PolarQuantizer(dim=32, bits=3, rotation_seed=10, codebook_seed=10)
    block = q.quantize(x)
    x_hat = q.dequantize(block)
    assert x_hat.shape == x.shape


def test_polar_quant_error_not_nan():
    x = np.random.default_rng(1).standard_normal((128, 64)).astype(np.float32)
    q = PolarQuantizer(dim=64, bits=3, rotation_seed=3, codebook_seed=3)
    x_hat = q.dequantize(q.quantize(x))
    err = mse(x, x_hat)
    assert np.isfinite(err)
    assert err > 0.0


def test_higher_bits_tends_to_better_mse():
    x = np.random.default_rng(2).standard_normal((256, 64)).astype(np.float32)
    q2 = PolarQuantizer(dim=64, bits=2, rotation_seed=5, codebook_seed=5)
    q4 = PolarQuantizer(dim=64, bits=4, rotation_seed=5, codebook_seed=5)

    mse2 = mse(x, q2.dequantize(q2.quantize(x)))
    mse4 = mse(x, q4.dequantize(q4.quantize(x)))

    assert mse4 < mse2
