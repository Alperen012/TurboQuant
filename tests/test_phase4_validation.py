import numpy as np

from turboquant.metrics import mse
from turboquant.polar_quant import PolarQuantizer
from turboquant.turboquant import TurboQuant


def _random_unit_vectors(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x


def test_distortion_bound_checks_for_unit_vectors():
    """Phase 4: verify empirical distortion is near theoretical regime."""
    x = _random_unit_vectors(n=2000, d=128, seed=0)

    measured = []
    for bits in (2, 3, 4):
        q = PolarQuantizer(dim=128, bits=bits, rotation_seed=11, codebook_seed=11)
        x_hat = q.dequantize(q.quantize(x))
        err = mse(x, x_hat)
        measured.append(err)

        lower_bound = 1.0 / (4**bits)
        ratio = err / lower_bound

        # Lower bound should not be violated beyond tiny numerical slack.
        assert err >= lower_bound * 0.9
        # Near-optimal constant-factor regime from reference implementation.
        assert ratio <= 3.5

    # Distortion should decrease as bit-width increases.
    assert measured[2] < measured[1] < measured[0]


def test_seed_determinism_matrix_for_two_stage_pipeline():
    """Phase 4: deterministic outputs for identical seed tuples."""
    rng = np.random.default_rng(21)
    keys = rng.standard_normal((256, 32)).astype(np.float32)
    queries = rng.standard_normal((64, 32)).astype(np.float32)

    seed_matrix = [(0, 0, 0), (1, 2, 3), (7, 7, 7)]

    signatures = []
    for rotation_seed, codebook_seed, qjl_seed in seed_matrix:
        tq1 = TurboQuant(
            dim=32,
            bits=3,
            use_qjl=True,
            qjl_sketch_dim=64,
            rotation_seed=rotation_seed,
            codebook_seed=codebook_seed,
            qjl_seed=qjl_seed,
        )
        tq2 = TurboQuant(
            dim=32,
            bits=3,
            use_qjl=True,
            qjl_sketch_dim=64,
            rotation_seed=rotation_seed,
            codebook_seed=codebook_seed,
            qjl_seed=qjl_seed,
        )

        b1 = tq1.quantize(keys)
        b2 = tq2.quantize(keys)

        d1 = tq1.dequantize_mse(b1)
        d2 = tq2.dequantize_mse(b2)
        s1 = tq1.estimate_inner_products(queries, b1)
        s2 = tq2.estimate_inner_products(queries, b2)

        assert np.allclose(d1, d2)
        assert np.allclose(s1, s2)

        signatures.append((float(np.mean(d1)), float(np.mean(s1))))

    # Different seed tuples should not all collapse to the same signature.
    unique_signatures = set((round(a, 6), round(b, 6)) for a, b in signatures)
    assert len(unique_signatures) > 1


def test_stronger_inner_product_fidelity_qjl_vs_stage1_mse():
    """Phase 4: QJL should consistently improve MAE of dot-product estimates."""
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((900, 64)).astype(np.float32)
    queries = rng.standard_normal((900, 64)).astype(np.float32)
    true_diag = np.sum(keys * queries, axis=1)

    mae_stage1 = []
    mae_qjl = []

    for seed in (1, 2, 3, 4, 5):
        t_stage1 = TurboQuant(
            dim=64,
            bits=3,
            use_qjl=False,
            rotation_seed=seed,
            codebook_seed=seed,
        )
        b_stage1 = t_stage1.quantize(keys)
        est_stage1 = np.diag(t_stage1.estimate_inner_products(queries, b_stage1))

        t_qjl = TurboQuant(
            dim=64,
            bits=3,
            use_qjl=True,
            qjl_sketch_dim=256,
            rotation_seed=seed,
            codebook_seed=seed,
            qjl_seed=seed,
        )
        b_qjl = t_qjl.quantize(keys)
        est_qjl = np.diag(t_qjl.estimate_inner_products(queries, b_qjl))

        mae_stage1.append(float(np.mean(np.abs(est_stage1 - true_diag))))
        mae_qjl.append(float(np.mean(np.abs(est_qjl - true_diag))))

    # Strong criterion: improvement holds for each tested seed.
    assert all(q < s for q, s in zip(mae_qjl, mae_stage1))

    # And average improvement is meaningful.
    assert float(np.mean(mae_qjl)) < float(np.mean(mae_stage1)) * 0.85
