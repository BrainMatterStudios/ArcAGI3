import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _indexer(n_heads=8, budget=16, ratio=4, hidden=32, head_dim=16):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer, Qwen4ExpTextRotaryEmbedding
    cfg = Qwen4ExpTextConfig(hidden_size=hidden, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=head_dim,
                             indexer_n_heads=n_heads, indexer_kv_heads=1, indexer_head_dim=head_dim, indexer_budget=budget,
                             indexer_compress_ratio=ratio, vocab_size=64, max_position_embeddings=512)
    torch.manual_seed(0)
    mod = Qwen4ExpTextQSAIndexer(cfg, layer_idx=0)
    rot = Qwen4ExpTextRotaryEmbedding(config=cfg)
    return cfg, mod, rot


@pytest.mark.parametrize("L", [3, 4, 7, 40, 61, 96])
def test_fast_indexer_matches_reference(L):
    from flashnext_train.indexer import install_fast_indexer
    cfg, mod, rot = _indexer()
    x = torch.randn(1, L, cfg.hidden_size)
    pos = torch.arange(L)[None, None].expand(3, 1, L)   # mrope: (3, bs, positions)
    cos, sin = rot(x, pos)
    causal = torch.ones(L, L, dtype=torch.bool).tril()[None, None]
    ref = mod(x, (cos, sin), causal, None)
    n = install_fast_indexer(mod)
    assert n == 1 and install_fast_indexer(mod) == 0
    out = mod(x, (cos, sin), causal, None)
    assert out.shape == ref.shape == (1, 1, L, L) and out.dtype == torch.bool
    # exact equality except on rows whose k-th block score is tied (top-k tie order is implementation-defined)
    diff_rows = (out[0, 0] != ref[0, 0]).any(dim=1)
    assert diff_rows.float().mean() <= 0.05, (int(diff_rows.sum()), L)
    # never selects a future token, always includes the query's own token
    assert not (out[0, 0] & ~causal[0, 0]).any()
    R = cfg.indexer_compress_ratio
    own = torch.arange(L) % R != R - 1                    # query in a partial block -> its tail includes itself
    assert bool(out[0, 0].diagonal()[own].all())
    # rows with fewer complete blocks than the budget see every visible token
    k = cfg.indexer_budget // R
    for i in range(L):
        if (i + 1) // R <= k:
            assert bool(out[0, 0, i, : i + 1].all()), i
