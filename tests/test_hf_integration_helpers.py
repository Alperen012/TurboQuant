import numpy as np

from turboquant.hf_integration import KVQuantStats, summarize_kv_stats


def test_summarize_kv_stats_empty():
    out = summarize_kv_stats([])
    assert out["layers"] == 0.0
    assert out["mean_key_mse"] == 0.0


def test_summarize_kv_stats_means():
    stats = [
        KVQuantStats(layer=0, key_mse=1.0, value_mse=2.0, key_compression=3.0, value_compression=4.0),
        KVQuantStats(layer=1, key_mse=3.0, value_mse=4.0, key_compression=5.0, value_compression=6.0),
    ]
    out = summarize_kv_stats(stats)

    assert out["layers"] == 2.0
    assert np.isclose(out["mean_key_mse"], 2.0)
    assert np.isclose(out["mean_value_mse"], 3.0)
    assert np.isclose(out["mean_key_compression"], 4.0)
    assert np.isclose(out["mean_value_compression"], 5.0)
