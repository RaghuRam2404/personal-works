import pytest
import torch
from gpt.config import GPTConfig
from gpt.model import TransformerDecoder
from gpt.generate import generate_cached, generate_uncached
from test_attention_cache import Month4Attention   # frozen pre-Session-6 attention

# Part 1 Step A tolerance policy: one place, decided before any test ran
TOL = {
    torch.float64: dict(atol=1e-8, rtol=1e-6),
    torch.float32: dict(atol=1e-5, rtol=1e-4),
}

def tiny_model(seed: int, dtype=torch.float64):
    config = GPTConfig(vocab_size=37, block_size=32, n_embd=24, n_head=3, n_layer=3, dropout=0.1, dtype=dtype)
    torch.manual_seed(seed); 
    model = TransformerDecoder(config).eval()
    return model

SEEDS = [0, 1, 2]
PREFIX_LENS = [1, 2, 7, 16]

def make_ids(seed, length, vocab_size):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, size=(1,length), generator=generator)


# ---------------------------------------------------------------------------
# Part 2 — Parity tests: cached logits == full recomputation
# ---------------------------------------------------------------------------

def full_logits(model, ids):
    """Uncached reference logits, computed ONCE for the whole sequence.

    ids:     [1, T] token ids
    returns: [T, V] logits (batch dim dropped); row t is the reference for position t
    """
    with torch.no_grad():
        logits = model(ids, kv_cache=None)   # [1, T, V]: all positions, no cache
    return logits[0]                         # [T, V]


def pre_cache_reference(model, ids):
    """The whole forward pass as it was BEFORE Sessions 6-7, rebuilt from the model's
    own weights. Independent of today's cache code: positions are hardcoded 0..T-1
    and attention runs the frozen Month 4 forward.

    ids:     [1, T]
    returns: [T, V]
    """
    T = ids.shape[1]
    emb = model.embedding
    x = emb.emb_table(ids) + emb.position_emb_table(torch.arange(T))
    for block in model.repeated_attention.attn_blocks:
        ln, csa = block.masked_attn_block[0], block.masked_attn_block[1]
        x = x + Month4Attention.forward(csa, ln(x))   # frozen code, this layer's weights
        x = x + block.feed_forward_block(x)
    return model.last_linear(x)[0]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("T", [1, 16, 32])
def test_no_cache_preservation(seed, T):
    """kv_cache=None path is unchanged: it is the reference every other test trusts.

    Also rerun test_attention_cache.py, test_generate.py, and your Session 4 /
    Month 4 tests: those are the rest of this test's evidence.
    """
    model = tiny_model(seed)
    ids = make_ids(seed, T, model.config.vocab_size)

    with torch.no_grad():
        out_default = model(ids)                 # how train.py / generate call it
        out_none = model(ids, kv_cache=None)     # explicit None
        expected = pre_cache_reference(model, ids)

    assert out_default.shape == (1, T, model.config.vocab_size)
    torch.testing.assert_close(out_default, out_none, atol=0, rtol=0)   # same code path: exact
    torch.testing.assert_close(full_logits(model, ids), expected, **TOL[torch.float64])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
def test_prefill_parity(seed, P):
    """model(ids[:, :P])  vs  model(ids[:, :P], kv_cache={}): logits close.

    Cannot catch offset bugs (cache is empty, so P_cached = 0).
    """
    model = tiny_model(seed)
    ids = make_ids(seed, P, model.config.vocab_size)
    cache = {}

    with torch.no_grad():
        uncached = model(ids)                    # [1, P, V]
        cached = model(ids, kv_cache=cache)      # [1, P, V], fills `cache`

    torch.testing.assert_close(cached, uncached, **TOL[torch.float64])
    # Logits alone can't see the `if kv_cache:` bug: an empty {} treated as
    # "caching off" runs the uncached path and still matches. The cache must be filled.
    assert len(cache) == model.config.n_layer
    assert model.cache_length(cache) == P


# Every sequence is P + N_SUFFIX long. At the largest P this fills block_size exactly.
N_SUFFIX = 32 - max(PREFIX_LENS)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
def test_stepwise_parity(seed, P):
    """Empty cache, feed a fixed sequence ONE token at a time.

    At every step t, the cached logits must match row t of full_logits.
    Here P only sets the sequence length (P + N_SUFFIX); nothing is prefilled.
    """
    model = tiny_model(seed)
    N = P + N_SUFFIX
    ids = make_ids(seed, N, model.config.vocab_size)
    expected = full_logits(model, ids)           # [N, V], computed once
    cache = {}

    with torch.no_grad():
        for t in range(N):
            # fixed continuation: token t comes from ids, never from the model's prediction
            out = model(ids[:, t:t + 1], kv_cache=cache)   # [1, 1, V]
            torch.testing.assert_close(out[0, 0], expected[t], **TOL[torch.float64],
                                       msg=lambda m: f"step t={t}: {m}")
            assert model.cache_length(cache) == t + 1, f"cache did not grow by 1 at t={t}"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
def test_prefix_plus_suffix_parity(seed, P):
    """Prefill P tokens in one call, then feed suffix tokens one at a time.

    Every suffix position must match its row of full_logits.
    """
    model = tiny_model(seed)
    N = P + N_SUFFIX
    ids = make_ids(seed, N, model.config.vocab_size)
    expected = full_logits(model, ids)           # [N, V]
    cache = {}

    with torch.no_grad():
        prefill_out = model(ids[:, :P], kv_cache=cache)    # one multi-token call
        torch.testing.assert_close(prefill_out[0], expected[:P], **TOL[torch.float64])
        assert model.cache_length(cache) == P

        for t in range(P, N):
            out = model(ids[:, t:t + 1], kv_cache=cache)
            torch.testing.assert_close(out[0, 0], expected[t], **TOL[torch.float64],
                                       msg=lambda m: f"suffix step t={t} (P={P}): {m}")
            assert model.cache_length(cache) == t + 1



# ---------------------------------------------------------------------------
# Part 3 — Regression tests: one per known bug, so the failing name says where to look
# ---------------------------------------------------------------------------

def prefill_then_decode(model, ids, P):
    """Prefill ids[:, :P] into a fresh cache, then decode token P.

    returns: (cache, decode logits [V]) where cache now holds P + 1 positions
    """
    cache = {}
    with torch.no_grad():
        model(ids[:, :P], kv_cache=cache)
        out = model(ids[:, P:P + 1], kv_cache=cache)    # [1, 1, V]
    return cache, out[0, 0]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)              # any P >= 1 catches it; larger P = larger offsets
def test_position_offset_regression(seed, P):
    """Must fail if positions restart at 0 on each call (Embedding ignoring start_pos)."""
    model = tiny_model(seed)
    ids = make_ids(seed, P + 1, model.config.vocab_size)
    expected = full_logits(model, ids)[P]

    # Spy on the start_pos the decoder hands to Embedding, without changing the model
    seen = []
    hook = model.embedding.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.append(kwargs.get("start_pos", 0)), with_kwargs=True)
    try:
        _, decoded = prefill_then_decode(model, ids, P)
    finally:
        hook.remove()

    assert seen == [0, P], f"start_pos per call was {seen}, expected [0, {P}]"
    torch.testing.assert_close(decoded, expected, **TOL[torch.float64],
                               msg=lambda m: f"decode at position {P}: {m}")


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", [p for p in PREFIX_LENS if p >= 2])
def test_mask_regression(seed, P):
    """Must fail if the decode mask is sliced mask[:T_new, :S] (new token sees only key 0)."""
    model = tiny_model(seed)
    for block in model.repeated_attention.attn_blocks:
        block.masked_attn_block[1].use_sdpa = False      # SDPA does not expose weights
    ids = make_ids(seed, P + 1, model.config.vocab_size)
    expected = full_logits(model, ids)[P]

    _, decoded = prefill_then_decode(model, ids, P)

    for layer_id, block in enumerate(model.repeated_attention.attn_blocks):
        w = block.masked_attn_block[1].last_weights      # [1, H, T_new=1, S=P+1]
        assert w.shape == (1, model.config.n_head, 1, P + 1), f"layer {layer_id}: {w.shape=}"
        # softmax over finite scores is never exactly 0, so a 0 means "masked out"
        hidden = (w == 0).nonzero()[:, -1].unique().tolist()
        assert (w > 0).all(), f"layer {layer_id}: decode token cannot see keys {hidden}"

    # positivity says every key is visible; the logits say they were used correctly
    torch.testing.assert_close(decoded, expected, **TOL[torch.float64])


def manual_model(seed, dtype=torch.float64):
    """Same weights as tiny_model(seed, dtype), but every layer uses the manual path."""
    model = tiny_model(seed, dtype)
    for block in model.repeated_attention.attn_blocks:
        block.masked_attn_block[1].use_sdpa = False
    return model


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
def test_sdpa_matches_manual(seed, P, dtype):
    """Whole model, SDPA vs manual attention, same weights. float32 is where a different
    kernel's rounding would show first, so it is checked at its own tolerance."""
    sdpa, manual = tiny_model(seed, dtype), manual_model(seed, dtype)
    ids = make_ids(seed, P + 1, sdpa.config.vocab_size)

    # no cache: the path training and full recomputation use
    torch.testing.assert_close(full_logits(sdpa, ids), full_logits(manual, ids), **TOL[dtype])

    # prefill then decode: the path generation uses
    _, decoded_sdpa = prefill_then_decode(sdpa, ids, P)
    _, decoded_manual = prefill_then_decode(manual, ids, P)
    torch.testing.assert_close(decoded_sdpa, decoded_manual, **TOL[dtype])


def assert_layers_isolated(model, cache, expected_len):
    n_layer = model.config.n_layer
    assert sorted(cache) == list(range(n_layer)), f"cache keys {sorted(cache)}"

    for i in range(n_layer):
        K, V = cache[i]
        assert K.shape[2] == V.shape[2] == expected_len, \
            f"layer {i}: K len {K.shape[2]}, V len {V.shape[2]}, expected {expected_len}"
    assert model.cache_length(cache) == expected_len    # decoder's past_length agrees

    for i in range(n_layer):
        for j in range(i + 1, n_layer):
            for name, idx in (("K", 0), ("V", 1)):
                a, b = cache[i][idx], cache[j][idx]
                assert a.data_ptr() != b.data_ptr(), f"layers {i},{j} share one {name} tensor"
                assert not torch.allclose(a, b), f"layers {i},{j} hold equal {name}: one overwrote the other"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
def test_layer_isolation(seed, P):
    """Must fail if layers share one tensor, write to the wrong layer_id, or have different lengths."""
    model = tiny_model(seed)
    ids = make_ids(seed, P + 1, model.config.vocab_size)

    cache = {}
    with torch.no_grad():
        model(ids[:, :P], kv_cache=cache)
    assert_layers_isolated(model, cache, expected_len=P)          # after prefill

    with torch.no_grad():
        model(ids[:, P:P + 1], kv_cache=cache)
    assert_layers_isolated(model, cache, expected_len=P + 1)      # after a decode (catches appending twice / not at all)


# ---------------------------------------------------------------------------
# Part 4 — Generator tests: isolation, boundaries, call counts, agreement
# ---------------------------------------------------------------------------

class CountForwardCalls:
    """Context manager: counts top-level model(...) calls via a forward hook."""
    def __init__(self, model):
        self.model, self.n = model, 0

    def __enter__(self):
        self.handle = self.model.register_forward_hook(lambda *_: self._inc())
        return self

    def _inc(self):
        self.n += 1

    def __exit__(self, *exc):
        self.handle.remove()


def make_prompt(seed, P, vocab_size):
    return make_ids(seed, P, vocab_size)[0]               # generators take 1-D [P]


@pytest.mark.parametrize("seed", SEEDS)
def test_request_isolation(seed):
    """Request A must leave no trace in request B: no shared/mutable-default cache, nothing stored on the model."""
    N = 8
    model = tiny_model(seed)
    V = model.config.vocab_size
    prompt_a = make_prompt(seed + 100, 7, V)
    prompt_b = make_prompt(seed + 200, 5, V)
    keys_before = set(model.state_dict().keys())

    generate_cached(model, prompt_a, N, greedy=True)                 # request A
    b_after_a = generate_cached(model, prompt_b, N, greedy=True)     # request B, same model

    fresh = tiny_model(seed)                                         # never saw request A
    b_fresh = generate_cached(fresh, prompt_b, N, greedy=True)

    assert torch.equal(b_after_a, b_fresh), f"B after A: {b_after_a.tolist()} vs fresh: {b_fresh.tolist()}"
    assert set(model.state_dict().keys()) == keys_before, \
        f"new state_dict keys: {set(model.state_dict().keys()) - keys_before}"


@pytest.mark.parametrize("generate", [generate_cached, generate_uncached], ids=["cached", "uncached"])
def test_boundary_handling(generate):
    """P + N == block_size succeeds; P + N == block_size + 1 raises ValueError before any forward pass."""
    model = tiny_model(0)
    block_size, V = model.config.block_size, model.config.vocab_size
    P = 4
    prompt = make_prompt(0, P, V)

    # exactly at the limit: must succeed
    with CountForwardCalls(model) as calls:
        out = generate(model, prompt, block_size - P, greedy=True)
    assert out.shape == (block_size - P,)
    assert calls.n == block_size - P

    # one past the limit: must be rejected with ValueError, and with zero compute
    err = None
    with CountForwardCalls(model) as calls:
        try:
            generate(model, prompt, block_size - P + 1, greedy=True)
        except Exception as e:
            err = e
    got = type(err).__name__ if err else "no error"
    assert isinstance(err, ValueError) and calls.n == 0, \
        f"P + N = {block_size + 1}: got {got} after {calls.n} forward calls (want ValueError after 0)"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
@pytest.mark.parametrize("N, expected_calls, expected_len", [
    (1, 1, lambda P: P),            # prefill only; decode loop runs zero times
    (5, 5, lambda P: P + 4),        # last token is returned, never fed back
], ids=["N1", "N5"])
def test_generator_accounting(seed, P, N, expected_calls, expected_len):
    """Session 7 Part 1 contract: N calls, final cache length P + N - 1."""
    model = tiny_model(seed)
    prompt = make_prompt(seed, P, model.config.vocab_size)
    trace = []

    with CountForwardCalls(model) as calls:
        out = generate_cached(model, prompt, N, greedy=True, trace=trace)

    assert out.shape == (N,)
    assert calls.n == expected_calls, f"{calls.n} forward calls, expected {expected_calls}"
    final_lengths = trace[-1][3]                  # {layer_id: cache length after the last call}
    assert len(final_lengths) == model.config.n_layer
    assert all(L == expected_len(P) for L in final_lengths.values()), \
        f"final cache lengths {final_lengths}, expected {expected_len(P)} in every layer"


NEAR_TIE = 1e-6


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("P", PREFIX_LENS)
def test_greedy_agreement(seed, P):
    """generate_cached and generate_uncached pick identical IDs, unless a step is a genuine near tie."""
    N = 8
    model = tiny_model(seed)
    prompt = make_prompt(seed + 300, P, model.config.vocab_size)

    uncached = generate_uncached(model, prompt, N, greedy=True)
    cached = generate_cached(model, prompt, N, greedy=True)

    # Top-2 gap at every generation step, from the UNCACHED path (the reference).
    # Step i's logits are row P - 1 + i of one full forward over prompt + uncached IDs.
    seq = torch.cat([prompt, uncached]).unsqueeze(0)
    step_logits = full_logits(model, seq)[P - 1 : P - 1 + N]            # [N, V]
    top2 = step_logits.topk(2, dim=-1).values
    gaps = top2[:, 0] - top2[:, 1]
    if gaps.min() < NEAR_TIE:
        pytest.skip(f"near tie at step {int(gaps.argmin())}: top-2 gap {gaps.min().item():.2e}")

    assert torch.equal(cached, uncached), \
        f"cached {cached.tolist()} != uncached {uncached.tolist()} (min top-2 gap {gaps.min().item():.2e}: not a tie)"


# ---------------------------------------------------------------------------
# Part 5 — Why eval() matters inside inference_mode()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_eval_matters_inside_inference_mode(seed):
    """Prediction 3: inference_mode() does NOT make a model safe to cache; eval() does.

    - torch.inference_mode() turns off gradient tracking: no autograd graph, less memory.
      It does not touch layer behavior.
    - model.eval() changes layer behavior: dropout becomes the identity (and BatchNorm
      would use running statistics). It does not touch gradient tracking.
    Neither implies the other. In train mode under inference_mode(), dropout still draws a
    new random mask on every call, so the same input does not even reproduce itself, and
    cached K/V can never match a recomputation. That is why the generators (and the
    attention layer) assert `not model.training` instead of silently switching modes.

    Two separate checks, so the guard cannot hide the reason for it:
      1. The guard fires: a cached call in train mode raises the eval-mode AssertionError.
      2. The reason: two UNCACHED passes on the same input disagree (dropout is live in
         the fixture). If this ever passes, the suite can no longer detect a missing eval().
    """
    model = tiny_model(seed).train()
    ids = make_ids(seed, 16, model.config.vocab_size)

    with torch.inference_mode():
        # 1. the guard
        with pytest.raises(AssertionError, match="eval mode"):
            model(ids[:, :1], kv_cache={})

        # 2. the reason for the guard
        first = model(ids)
        second = model(ids)

    with pytest.raises(AssertionError):
        torch.testing.assert_close(first, second, **TOL[torch.float64])
    gap = (first - second).abs().max().item()
    assert gap > 1e-3, f"train-mode passes differ by only {gap:.2e}: is dropout active in the fixture?"
