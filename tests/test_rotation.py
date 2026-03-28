import numpy as np

from turboquant.rotation import apply_rotation, random_orthogonal_matrix


def test_random_orthogonal_matrix_is_orthogonal():
    q = random_orthogonal_matrix(16, seed=123)
    ident = q.T @ q
    assert np.allclose(ident, np.eye(16), atol=1e-5)


def test_random_orthogonal_matrix_deterministic():
    q1 = random_orthogonal_matrix(8, seed=1)
    q2 = random_orthogonal_matrix(8, seed=1)
    assert np.allclose(q1, q2)


def test_apply_rotation_shape():
    x = np.random.randn(10, 8).astype(np.float32)
    q = random_orthogonal_matrix(8, seed=0)
    y = apply_rotation(x, q)
    assert y.shape == x.shape
