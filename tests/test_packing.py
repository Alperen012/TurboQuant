import numpy as np

from turboquant.packing import pack_indices, unpack_indices


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(42)
    bits = 3
    vals = rng.integers(0, 2**bits, size=257, dtype=np.uint16)
    buf = pack_indices(vals, bits)
    got = unpack_indices(buf, bits, vals.size)
    assert np.array_equal(vals, got)
