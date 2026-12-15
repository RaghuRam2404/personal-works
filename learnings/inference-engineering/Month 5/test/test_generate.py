"""Behavioural tests for gpt/generate.py.

Convention: prompts are 1-D [P]; generate_uncached returns a 1-D [N] tensor of new ids only.
Most tests compare the implementation against an independent reference computed in
the test itself, so they check what the code *does*, not just what a spec says.
"""
import pytest
import torch

from gpt.config import GPTConfig
from gpt.model import TransformerDecoder
from gpt.generate import generate_uncached, select_next

V, BLOCK = 37, 16


# ---------------------------------------------------------------- fixtures / helpers

@pytest.fixture
def model():
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=V, block_size=BLOCK, n_embd=24, n_head=3,
                       n_layer=2, dtype=torch.float32, dropout=0.2)
    m = TransformerDecoder(config)
    m.eval()
    return m


def make_prompt(p, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (p,), generator=g, dtype=torch.long)


def reference_greedy(model, prompt, n):
    """Independent greedy loop: full forward over the whole prefix, argmax of last position."""
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(n):
            logits = model(seq[None])[0, -1, :]              # [V], uses the full-logits path
            seq = torch.cat([seq, logits.argmax(dim=-1, keepdim=True)], dim=0)
    return seq[prompt.shape[0]:]


def reference_sampled(model, prompt, n, seed, temperature=1.0):
    """Independent sampling loop: one multinomial draw per step from a seeded generator."""
    g = torch.Generator().manual_seed(seed)
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(n):
            logits = model(seq[None])[0, -1, :] / temperature
            tok = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g)
            seq = torch.cat([seq, tok.view(1)], dim=0)
    return seq[prompt.shape[0]:]


# ---------------------------------------------------------------- select_next

def test_select_greedy_picks_argmax():
    logits = torch.tensor([0.1, 3.0, -2.0, 2.9])
    tok = select_next(logits, greedy=True)
    assert tok.dtype == torch.long and tok.numel() == 1
    assert int(tok) == 1


def test_select_greedy_ignores_temperature():
    logits = torch.tensor([0.1, 3.0, -2.0, 2.9])
    assert int(select_next(logits, greedy=True, temperature=0.3)) == 1
    assert int(select_next(logits, greedy=True, temperature=5.0)) == 1


def test_select_sampling_matches_softmax_distribution():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    expected = torch.softmax(logits, dim=0)
    g = torch.Generator().manual_seed(0)
    n = 20000
    draws = torch.stack([select_next(logits, greedy=False, generator=g).reshape(()) for _ in range(n)])
    freq = torch.bincount(draws, minlength=4).float() / n
    assert torch.allclose(freq, expected, atol=0.015), (freq, expected)


def test_select_temperature_reshapes_distribution():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    n = 5000

    def freq(temp):
        g = torch.Generator().manual_seed(0)
        d = torch.stack([select_next(logits, greedy=False, temperature=temp, generator=g).reshape(())
                         for _ in range(n)])
        return torch.bincount(d, minlength=4).float() / n

    cold, base, hot = freq(0.5), freq(1.0), freq(2.0)
    assert cold[0] > base[0] > hot[0]          # lower T concentrates on the top token
    assert hot.min() > cold.min()              # higher T gives the rare tokens more mass
    # and each one matches its own softmax(logits / T)
    for f, t in ((cold, 0.5), (hot, 2.0)):
        assert torch.allclose(f, torch.softmax(logits / t, dim=0), atol=0.03)


def test_select_very_low_temperature_is_effectively_greedy():
    logits = torch.tensor([0.0, 1.0, 0.5, 0.9])
    g = torch.Generator().manual_seed(0)
    toks = {int(select_next(logits, greedy=False, temperature=0.01, generator=g)) for _ in range(200)}
    assert toks == {1}


def test_select_never_samples_masked_tokens():
    logits = torch.tensor([0.0, float("-inf"), 0.0, float("-inf")])
    g = torch.Generator().manual_seed(0)
    toks = {int(select_next(logits, greedy=False, generator=g)) for _ in range(300)}
    assert toks <= {0, 2} and toks == {0, 2}


def test_select_same_generator_seed_same_result_and_global_rng_untouched():
    logits = torch.randn(V, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(111)
    a = [int(select_next(logits, greedy=False, generator=torch.Generator().manual_seed(7)))
         for _ in range(5)]
    torch.manual_seed(222)  # a different global seed must not matter
    b = [int(select_next(logits, greedy=False, generator=torch.Generator().manual_seed(7)))
         for _ in range(5)]
    assert a == b


def test_select_advances_the_generator_state():
    logits = torch.zeros(V)  # uniform, so repeated draws from one generator should vary
    g = torch.Generator().manual_seed(0)
    draws = [int(select_next(logits, greedy=False, generator=g)) for _ in range(30)]
    assert len(set(draws)) > 1


@pytest.mark.parametrize("bad_temp", [0.0, -1.0])
def test_select_rejects_non_positive_temperature_when_sampling(bad_temp):
    with pytest.raises((ValueError, AssertionError)):
        select_next(torch.randn(V), greedy=False, temperature=bad_temp)


def test_select_temperature_above_one_is_valid():
    # T > 1 is a legitimate "flatter distribution" setting, not an error.
    tok = select_next(torch.randn(V), greedy=False, temperature=1.5,
                      generator=torch.Generator().manual_seed(0))
    assert 0 <= int(tok) < V


# ---------------------------------------------------------------- generate_uncached: correctness

def test_greedy_matches_independent_reference(model):
    prompt = make_prompt(5)
    out = generate_uncached(model, prompt, 8, greedy=True)
    assert torch.equal(out, reference_greedy(model, prompt, 8))


def test_sampled_matches_independent_reference(model):
    prompt = make_prompt(5)
    out = generate_uncached(model, prompt, 8, greedy=False,
                            generator=torch.Generator().manual_seed(42))
    assert torch.equal(out, reference_sampled(model, prompt, 8, seed=42))


def test_sampled_with_temperature_matches_reference(model):
    prompt = make_prompt(4)
    out = generate_uncached(model, prompt, 6, greedy=False, temperature=0.7,
                            generator=torch.Generator().manual_seed(5))
    assert torch.equal(out, reference_sampled(model, prompt, 6, seed=5, temperature=0.7))


def test_greedy_prefix_consistency(model):
    # Generating 3 tokens must equal the first 3 of generating 9: each step only
    # depends on the prefix, not on how many tokens are requested in total.
    prompt = make_prompt(4)
    short = generate_uncached(model, prompt, 3, greedy=True)
    long = generate_uncached(model, prompt, 9, greedy=True)
    assert torch.equal(short, long[:3])


def test_each_new_token_is_conditioned_on_previous_new_tokens(model):
    # Feeding prompt+generated back through the model must reproduce each generated token.
    prompt = make_prompt(3)
    out = generate_uncached(model, prompt, 6, greedy=True)
    full = torch.cat([prompt, out], dim=0)
    with torch.no_grad():
        preds = model(full[None, :-1])[0].argmax(dim=-1)        # prediction at every position
    assert torch.equal(preds[prompt.shape[0] - 1:], out)


def test_output_depends_on_prompt(model):
    outs = {tuple(generate_uncached(model, make_prompt(5, seed=s), 6, greedy=True).tolist())
            for s in range(8)}
    assert len(outs) > 1


def test_prompt_of_length_one_works(model):
    out = generate_uncached(model, make_prompt(1), 4, greedy=True)
    assert out.shape == (4,)
    assert torch.equal(out, reference_greedy(model, make_prompt(1), 4))


def test_can_fill_context_exactly(model):
    p = 5
    prompt = make_prompt(p)
    out = generate_uncached(model, prompt, BLOCK - p, greedy=True)
    assert torch.equal(out, reference_greedy(model, prompt, BLOCK - p))


# ---------------------------------------------------------------- generate_uncached: output contract

@pytest.mark.parametrize("n", [1, 5])
def test_returns_exactly_n_new_ids_in_vocab(model, n):
    out = generate_uncached(model, make_prompt(4), n)
    assert out.shape == (n,)
    assert out.dtype == torch.long
    assert 0 <= int(out.min()) and int(out.max()) < V


def test_output_has_no_autograd_graph(model):
    out = generate_uncached(model, make_prompt(4), 3)
    assert not out.requires_grad and out.grad_fn is None


def test_prompt_is_not_mutated(model):
    prompt = make_prompt(6)
    before = prompt.clone()
    generate_uncached(model, prompt, 5)
    assert torch.equal(prompt, before)
    assert prompt.shape == (6,)


def test_model_weights_and_mode_unchanged(model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    generate_uncached(model, make_prompt(4), 4)
    assert not model.training
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_global_rng_untouched_when_generator_supplied(model):
    prompt = make_prompt(4)
    state = torch.get_rng_state()
    generate_uncached(model, prompt, 5, greedy=False, generator=torch.Generator().manual_seed(1))
    assert torch.equal(state, torch.get_rng_state())


# ---------------------------------------------------------------- generate_uncached: determinism

def test_greedy_is_deterministic(model):
    prompt = make_prompt(5)
    assert torch.equal(generate_uncached(model, prompt, 6, greedy=True),
                       generate_uncached(model, prompt, 6, greedy=True))


def test_same_generator_seed_same_output_regardless_of_global_seed(model):
    prompt = make_prompt(5)
    torch.manual_seed(1)
    a = generate_uncached(model, prompt, 8, greedy=False, generator=torch.Generator().manual_seed(123))
    torch.manual_seed(2)
    b = generate_uncached(model, prompt, 8, greedy=False, generator=torch.Generator().manual_seed(123))
    assert torch.equal(a, b)


def test_different_generator_seeds_give_different_samples(model):
    # Guards against a caller's generator being ignored or replaced inside the function.
    prompt = make_prompt(5)
    outs = [generate_uncached(model, prompt, 10, greedy=False,
                              generator=torch.Generator().manual_seed(s)) for s in range(6)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


# ---------------------------------------------------------------- generate_uncached: what the model sees

def test_model_sees_full_uncropped_prefix_and_only_last_logits(model):
    p, n = 4, 5
    seen = []

    def pre(module, args, kwargs):
        seen.append((args[0].shape, kwargs.get("last_logits_only", False)))

    out_shapes = []
    h1 = model.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = model.register_forward_hook(lambda m, a, o: out_shapes.append(o.numel()))
    try:
        generate_uncached(model, make_prompt(p), n)
    finally:
        h1.remove(); h2.remove()

    # full-prefix recomputation: lengths P, P+1, ..., P+N-1, batch dim 1, never cropped
    assert [tuple(s) for s, _ in seen] == [(1, p + i) for i in range(n)]
    # only the last position is projected through the vocabulary head
    assert all(flag for _, flag in seen)
    assert out_shapes == [V] * n


def test_last_logits_only_equals_last_row_of_full_logits(model):
    idx = make_prompt(BLOCK)[None]
    with torch.no_grad():
        full = model(idx)[:, -1, :]
        last = model(idx, last_logits_only=True)
    assert last.numel() == V
    assert torch.allclose(last.reshape(1, V), full, atol=1e-5)


# ---------------------------------------------------------------- generate_uncached: input validation

def reference_sliding_greedy(model, prompt, n):
    """Independent sliding-window loop: feed at most the last block_size tokens each step."""
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(n):
            window = seq[-BLOCK:]
            logits = model(window[None])[0, -1, :]
            seq = torch.cat([seq, logits.argmax(dim=-1, keepdim=True)], dim=0)
    return seq[prompt.shape[0]:]


def record_input_lengths(model, fn):
    lengths = []
    h = model.register_forward_pre_hook(lambda m, args: lengths.append(args[0].shape[1]))
    try:
        out = fn()
    finally:
        h.remove()
    return out, lengths


def test_generation_past_block_size_slides_window(model):
    # P + N = 11 + 12 = 23 > BLOCK (16): generation must continue, not raise.
    p, n = 11, 12
    prompt = make_prompt(p)
    out, lengths = record_input_lengths(
        model, lambda: generate_uncached(model, prompt, n, greedy=True))

    assert out.shape == (n,)
    assert torch.equal(out, reference_sliding_greedy(model, prompt, n))
    # full prefix while it fits, then capped at block_size
    assert lengths == [min(p + i, BLOCK) for i in range(n)]
    assert max(lengths) <= BLOCK


def test_prompt_longer_than_block_size_uses_last_block(model):
    p, n = BLOCK + 7, 5
    prompt = make_prompt(p)
    out, lengths = record_input_lengths(
        model, lambda: generate_uncached(model, prompt, n, greedy=True))

    assert torch.equal(out, reference_sliding_greedy(model, prompt, n))
    assert lengths == [BLOCK] * n
    # only the last BLOCK prompt tokens matter: changing an earlier one must not change the output
    altered = prompt.clone()
    altered[0] = (altered[0] + 1) % V
    assert torch.equal(out, generate_uncached(model, altered, n, greedy=True))


def test_tokens_before_window_starts_sliding_are_unaffected(model):
    # The first (BLOCK - P) tokens are generated with the full prefix, so they must be
    # identical whether or not generation later continues past block_size.
    p = 11
    prompt = make_prompt(p)
    within = generate_uncached(model, prompt, BLOCK - p, greedy=True)
    beyond = generate_uncached(model, prompt, BLOCK - p + 8, greedy=True)
    assert torch.equal(within, beyond[:BLOCK - p])
    assert torch.equal(within, reference_greedy(model, prompt, BLOCK - p))


def test_empty_prompt_raises(model):
    with pytest.raises(ValueError, match="empty prompt"):
        generate_uncached(model, torch.empty(0, dtype=torch.long), 3)


@pytest.mark.parametrize("bad_n", [0, -1])
def test_non_positive_max_new_tokens_rejected(model, bad_n):
    with pytest.raises((ValueError, AssertionError)):
        generate_uncached(model, make_prompt(4), bad_n)


def test_wrong_prompt_shape_rejected(model):
    with pytest.raises((ValueError, AssertionError)):
        generate_uncached(model, make_prompt(4)[None], 3)          # 2-D [1, P]
    with pytest.raises((ValueError, AssertionError)):
        generate_uncached(model, make_prompt(4).repeat(2, 1), 3)   # 2-D batch of 2


def test_training_mode_model_is_refused_not_silently_switched(model):
    model.train()
    with pytest.raises(AssertionError):
        generate_uncached(model, make_prompt(4), 3)
    assert model.training  # the function must not have flipped the mode behind the caller's back
