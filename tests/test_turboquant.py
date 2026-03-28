import numpy as np

from turboquant.api import quantize
from turboquant.io import load_block, save_block
from turboquant.turboquant import TurboQuant


def test_two_stage_shapes_and_api():
    rng = np.random.default_rng(2)
    keys = rng.standard_normal((128, 64)).astype(np.float32)
    queries = rng.standard_normal((16, 64)).astype(np.float32)

    engine, block = quantize(keys, bits=3, use_qjl=True, qjl_sketch_dim=128)
    scores = engine.estimate_inner_products(queries, block)

    assert scores.shape == (16, 128)


def test_qjl_reduces_dot_bias_vs_stage1_mse():
    rng = np.random.default_rng(3)
    keys = rng.standard_normal((220, 64)).astype(np.float32)
    queries = rng.standard_normal((220, 64)).astype(np.float32)

    tq_mse = TurboQuant(dim=64, bits=3, use_qjl=False, rotation_seed=5, codebook_seed=5)
    tq_qjl = TurboQuant(
        dim=64,
        bits=3,
        use_qjl=True,
        qjl_sketch_dim=256,
        rotation_seed=5,
        codebook_seed=5,
        qjl_seed=5,
    )

    b_mse = tq_mse.quantize(keys)
    b_qjl = tq_qjl.quantize(keys)

    true_diag = np.sum(queries * keys, axis=1)
    mse_diag = np.diag(tq_mse.estimate_inner_products(queries, b_mse))
    qjl_diag = np.diag(tq_qjl.estimate_inner_products(queries, b_qjl))

    bias_mse = abs(float(np.mean(mse_diag - true_diag)))
    bias_qjl = abs(float(np.mean(qjl_diag - true_diag)))

    assert bias_qjl < bias_mse


def test_io_roundtrip(tmp_path):
    rng = np.random.default_rng(4)
    keys = rng.standard_normal((32, 32)).astype(np.float32)

    engine = TurboQuant(dim=32, bits=3, use_qjl=True, qjl_sketch_dim=64)
    block = engine.quantize(keys)

    p = tmp_path / "block.npz"
    save_block(p, block)
    loaded = load_block(p)

    x1 = engine.dequantize_mse(block)
    x2 = engine.dequantize_mse(loaded)
    assert np.allclose(x1, x2)
