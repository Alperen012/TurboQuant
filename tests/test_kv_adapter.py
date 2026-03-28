from turboquant.kv_adapter import MockKVCacheAdapter


def test_kv_adapter_single_sequence_metrics_range():
    adapter = MockKVCacheAdapter(
        dim=64,
        n_layers=2,
        n_heads=2,
        bits=3,
        use_qjl=True,
        qjl_sketch_dim=64,
        seed=123,
    )

    result = adapter.validate_sequence(seq_len=512, n_queries=4)

    assert result.seq_len == 512
    assert 0.0 <= result.top1_match <= 1.0
    assert 0.0 <= result.top5_match <= 1.0
    assert result.top5_match >= result.top1_match
    assert result.cosine_mean <= 1.0
    assert result.compression_ratio > 1.0


def test_kv_adapter_long_context_returns_all_lengths():
    adapter = MockKVCacheAdapter(dim=32, n_layers=1, n_heads=1, seed=9)
    lengths = [128, 256, 512]
    out = adapter.validate_long_context(lengths, n_queries=2)

    assert [x.seq_len for x in out] == lengths
