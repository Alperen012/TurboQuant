import numpy as np

from turboquant.qjl import QJLResidualQuantizer


def test_qjl_correction_shape():
    rng = np.random.default_rng(42)
    residuals = rng.standard_normal((50, 32)).astype(np.float32)
    queries = rng.standard_normal((12, 32)).astype(np.float32)

    qjl = QJLResidualQuantizer(dim=32, sketch_dim=64, seed=9)
    block = qjl.quantize(residuals)
    corr = qjl.correction(queries, block)

    assert corr.shape == (12, 50)


def test_qjl_unbiased_in_expectation_small_mean_error():
    rng = np.random.default_rng(7)
    n = 400
    d = 64

    residuals = rng.standard_normal((n, d)).astype(np.float32)
    queries = rng.standard_normal((n, d)).astype(np.float32)

    qjl = QJLResidualQuantizer(dim=d, sketch_dim=256, seed=11)
    block = qjl.quantize(residuals)

    est = qjl.correction(queries, block)
    diag_est = np.diag(est)
    diag_true = np.sum(queries * residuals, axis=1)

    mean_err = float(np.mean(diag_est - diag_true))
    assert abs(mean_err) < 0.2
