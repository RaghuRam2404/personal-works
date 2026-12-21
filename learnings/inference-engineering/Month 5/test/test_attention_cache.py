"""Session 6: cached CausalSelfAttention must match full-prefix recomputation.

Every test uses a standalone CausalSelfAttention with tiny random weights, float64,
eval mode and torch.inference_mode(). The reference is always the no-cache call on
the whole prefix, which is the path we already trust.

Test 1 compares the no-cache path with a frozen copy of the pre-Session-6 forward
(Month4Attention below), because the "before" fixture was not saved before the edit.
"""
import pytest
import torch
from torch import nn

from gpt.config import GPTConfig
from gpt.model import CausalSelfAttention

DT = torch.float64
ATOL = 1e-12
B, N = 2, 10          # batch > 1 on purpose; N = length of the test sequence
SEEDS = [0, 1, 2]


def make_config(block_size=16):
    # dropout > 0 on purpose: the tests only pass if eval() really disables it
    return GPTConfig(vocab_size=50, block_size=block_size, n_embd=24, n_head=3,
                     n_layer=1, dtype=DT, dropout=0.1)


@pytest.fixture(params=SEEDS, ids=lambda s: f"seed{s}")
def setup(request):
    torch.manual_seed(request.param)
    cfg = make_config()
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(B, N, cfg.n_embd, dtype=DT)
    with torch.inference_mode():
        full = attn(x)                      # [B, N, C], the trusted reference
    return cfg, attn, x, full


def head_dim(cfg):
    return cfg.n_embd // cfg.n_head


# --------------------------------------------------------------------------------------
# Frozen copy of the forward() that was in gpt/model.py before Session 6 (Month 4 code).
# Do not edit: it is the "before" snapshot for test 1.
# --------------------------------------------------------------------------------------
class Month4Attention(CausalSelfAttention):
    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(dim=0)
        B, T, C = x.shape
        assert T <= self.block_size
        H = self.n_head
        Dq, Dk, Dv = self.D, self.D, self.D
        Qh = self.Wq(x).view(B, T, H, Dq).transpose(1, 2)
        Kh = self.Wk(x).view(B, T, H, Dk).transpose(1, 2)
        Vh = self.Wv(x).view(B, T, H, Dv).transpose(1, 2)
        scores = Qh @ Kh.transpose(2, 3)
        scaled_scores = scores / Dk ** 0.5
        mask = ~self.get_buffer("mask")[:T, :T]
        masked_scores = torch.masked_fill(scaled_scores, mask, value=float("-inf"))
        weights = torch.softmax(masked_scores, dim=3)
        attention_weights = self.attn_dropout(weights)
        pre_out = attention_weights @ Vh
        concat = pre_out.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(concat)
        return self.residual_dropout(y)


# 1 -------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1, 5, 16])
def test_no_cache_path_unchanged(setup, T):
    """Rules out: the rewrite changing training and the Session 5 checkpoints."""
    cfg, attn, _, _ = setup
    old = Month4Attention(cfg).eval()
    old.load_state_dict(attn.state_dict())
    x = torch.randn(B, T, cfg.n_embd, dtype=DT)
    with torch.inference_mode():
        assert torch.allclose(attn(x), old(x), atol=ATOL, rtol=0)
        assert torch.allclose(attn(x, kv_cache=None, layer_id=3), old(x), atol=ATOL, rtol=0)


# 2 -------------------------------------------------------------------------------------
def test_stepwise_from_empty_matches_full_and_cache_grows(setup):
    """Rules out: drift as the cache grows, the empty-dict falsy bug,
    appending twice / never / on the wrong axis."""
    cfg, attn, x, full = setup
    cache = {}
    with torch.inference_mode():
        for t in range(N):
            out = attn(x[:, t:t + 1], kv_cache=cache, layer_id=0)
            assert out.shape == (B, 1, cfg.n_embd)
            assert torch.allclose(out, full[:, t:t + 1], atol=ATOL, rtol=0), f"step {t}"
            k, v = cache[0]
            assert k.shape == v.shape == (B, cfg.n_head, t + 1, head_dim(cfg))


def test_empty_dict_stores_an_entry(setup):
    """Rules out: `if kv_cache:` treating {} as caching off."""
    _, attn, x, _ = setup
    cache = {}
    with torch.inference_mode():
        attn(x[:, :4], kv_cache=cache, layer_id=0)
    assert list(cache) == [0]
    assert cache[0][0].shape[2] == 4


# 3 -------------------------------------------------------------------------------------
@pytest.mark.parametrize("P", [1, 5, 9])
def test_prefill_then_one_token(setup, P):
    """Rules out: bugs in the prompt-then-decode pattern used by generation."""
    _, attn, x, full = setup
    cache = {}
    with torch.inference_mode():
        pre = attn(x[:, :P], kv_cache=cache, layer_id=0)
        dec = attn(x[:, P:P + 1], kv_cache=cache, layer_id=0)
    assert torch.allclose(pre, full[:, :P], atol=ATOL, rtol=0)
    assert torch.allclose(dec, full[:, P:P + 1], atol=ATOL, rtol=0)
    assert cache[0][0].shape[2] == P + 1


# 4 -------------------------------------------------------------------------------------
@pytest.mark.parametrize("P,T_new", [(3, 2), (1, 4), (5, 5)])
def test_prefix_then_chunk(setup, P, T_new):
    """Rules out: a wrong offset mask. Only case where the [T_new, S] mask has 0s and 1s."""
    _, attn, x, full = setup
    cache = {}
    with torch.inference_mode():
        pre = attn(x[:, :P], kv_cache=cache, layer_id=0)
        chunk = attn(x[:, P:P + T_new], kv_cache=cache, layer_id=0)
    assert torch.allclose(pre, full[:, :P], atol=ATOL, rtol=0)
    assert torch.allclose(chunk, full[:, P:P + T_new], atol=ATOL, rtol=0)
    assert cache[0][0].shape[2] == P + T_new


# 5 -------------------------------------------------------------------------------------
def test_decode_weights_cover_all_keys(setup):
    """Rules out: the naive mask[:T_new, :S] slice, where the new token sees only key 0."""
    cfg, attn, x, _ = setup
    attn.use_sdpa = False                                  # SDPA does not expose weights
    cache = {}
    with torch.inference_mode():
        attn(x[:, :5], kv_cache=cache, layer_id=0)
        attn(x[:, 5:6], kv_cache=cache, layer_id=0)
    w = attn.last_weights
    assert w.shape == (B, cfg.n_head, 1, 6)
    assert (w[..., 0, :] > 0).all()
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=ATOL)


def test_chunk_weights_are_offset_causal(setup):
    """The chunk's weights must be zero exactly where j > P + i."""
    _, attn, x, _ = setup
    P, T_new = 3, 2
    attn.use_sdpa = False                                  # SDPA does not expose weights
    cache = {}
    with torch.inference_mode():
        attn(x[:, :P], kv_cache=cache, layer_id=0)
        attn(x[:, P:P + T_new], kv_cache=cache, layer_id=0)
    w = attn.last_weights                                  # [B, H, 2, 5]
    expected_visible = torch.tensor([[1, 1, 1, 1, 0],
                                     [1, 1, 1, 1, 1]], dtype=torch.bool)
    assert ((w > 0) == expected_visible).all()


# 6 -------------------------------------------------------------------------------------
def test_overflow_raises():
    """Rules out: silently indexing past the end of the mask buffer."""
    torch.manual_seed(0)
    cfg = make_config(block_size=8)
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(B, 9, cfg.n_embd, dtype=DT)
    cache = {}
    with torch.inference_mode():
        attn(x[:, :8], kv_cache=cache, layer_id=0)        # exactly full: allowed
        with pytest.raises(AssertionError):
            attn(x[:, 8:9], kv_cache=cache, layer_id=0)   # S = 9 > block_size


# Guards (Part 4 contract) ---------------------------------------------------------------
def test_cache_without_layer_id_raises(setup):
    _, attn, x, _ = setup
    with torch.inference_mode(), pytest.raises(AssertionError):
        attn(x[:, :2], kv_cache={})


def test_cache_in_training_mode_raises(setup):
    _, attn, x, _ = setup
    attn.train()
    with torch.inference_mode(), pytest.raises(AssertionError):
        attn(x[:, :2], kv_cache={}, layer_id=0)


def test_layer_entries_are_independent(setup):
    """Two layer ids in one dict must not read or grow each other's entry (Session 7 relies on it)."""
    _, attn, x, full = setup
    cache = {}
    with torch.inference_mode():
        attn(x[:, :4], kv_cache=cache, layer_id=0)
        attn(x[:, :2], kv_cache=cache, layer_id=1)
        out0 = attn(x[:, 4:5], kv_cache=cache, layer_id=0)
        out1 = attn(x[:, 2:3], kv_cache=cache, layer_id=1)
    assert cache[0][0].shape[2] == 5 and cache[1][0].shape[2] == 3
    assert torch.allclose(out0, full[:, 4:5], atol=ATOL, rtol=0)
    assert torch.allclose(out1, full[:, 2:3], atol=ATOL, rtol=0)


# 7 -------------------------------------------------------------------------------------
# SDPA vs manual: the two branches of forward() must give the same numbers on the same
# input. Every other test checks one branch against a reference; these check the branches
# against each other, so a change to only one of them fails here.
# --------------------------------------------------------------------------------------
def manual_twin(cfg, attn):
    """A use_sdpa=False copy of attn with identical weights."""
    twin = CausalSelfAttention(cfg, use_sdpa=False).eval()
    twin.load_state_dict(attn.state_dict())
    return twin


@pytest.mark.parametrize("T", [1, 5, 16])
def test_sdpa_matches_manual_no_cache(setup, T):
    """The no-cache path, which training uses. T=1 and T=block_size are the edges."""
    cfg, attn, _, _ = setup
    assert attn.use_sdpa                                   # the default really is SDPA
    twin = manual_twin(cfg, attn)
    x = torch.randn(B, T, cfg.n_embd, dtype=DT)
    with torch.inference_mode():
        assert torch.allclose(attn(x), twin(x), atol=ATOL, rtol=0)


@pytest.mark.parametrize("chunks", [
    (5, 1, 1, 1),        # prefill, then decode steps    -> is_causal path, then no mask
    (3, 2, 4, 1),        # prefill, then multi-token chunks -> explicit offset mask
    (1,) * N,            # decode from an empty cache, one token at a time
], ids=["prefill+decode", "chunks", "stepwise"])
def test_sdpa_matches_manual_cached(setup, chunks):
    """Every call pattern the cache dispatch can take, run through both branches."""
    cfg, attn, x, _ = setup
    twin = manual_twin(cfg, attn)
    cache_sdpa, cache_manual = {}, {}
    start = 0
    with torch.inference_mode():
        for T in chunks:
            xs = x[:, start:start + T]
            out_sdpa = attn(xs, kv_cache=cache_sdpa, layer_id=0)
            out_manual = twin(xs, kv_cache=cache_manual, layer_id=0)
            assert torch.allclose(out_sdpa, out_manual, atol=ATOL, rtol=0), \
                f"call at start={start}, T={T}"
            start += T
    # the branches share the cache code, so the stored K/V must be identical
    for i in (0, 1):
        assert torch.equal(cache_sdpa[0][i], cache_manual[0][i])
