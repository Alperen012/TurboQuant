import numpy as np

from turboquant.api import dot_estimate, quantize
from turboquant.extensions import resolve_backend


def test_resolve_backend_numpy_explicit():
    sel = resolve_backend("numpy")
    assert sel.name == "numpy"
    assert sel.is_fallback is False


def test_resolve_backend_cuda_graceful_fallback_or_native():
    sel = resolve_backend("cuda")
    # Accept either real native backend (if installed) or graceful fallback.
    assert sel.name in {"cuda", "numpy"}
    if sel.name == "numpy":
        assert sel.is_fallback is True
        assert "unavailable" in sel.reason


def test_api_quantize_requested_cuda_still_operates_with_fallback():
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((128, 64)).astype(np.float32)
    queries = rng.standard_normal((8, 64)).astype(np.float32)

    engine, block = quantize(keys, bits=3, backend="cuda", use_qjl=True, qjl_sketch_dim=64)

    # Must always be attached so dequant/dot route consistently.
    assert hasattr(engine, "_tq_backend")
    assert hasattr(engine, "_tq_backend_name")

    scores = dot_estimate(engine, queries, block)
    assert scores.shape == (8, 128)
    assert np.isfinite(scores).all()
