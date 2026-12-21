# %%
# Session 8, Part 7: rerun parity on the TRAINED checkpoint, on the benchmark device and dtype.
#   1. Prefill parity        (prompt in one cached call vs the uncached forward)
#   2. Stepwise parity       (64 FIXED continuation tokens, fed to both paths; no path picks its own tokens)
#   3. Greedy agreement      (200 tokens, generate_cached vs generate_uncached, near-tie aware)
import torch
from gpt.model import TransformerDecoder
from bpe.tokenizer import BasicBPETokenizer
from gpt.generate import generate_cached, generate_uncached
from gpt.checkpoint import load_checkpoint, config_from_checkpoint

# Set this to the device Session 9 will time on. None = pick cuda > mps > cpu.
DEVICE = None
if DEVICE is None:
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
device = DEVICE

tokenizer = BasicBPETokenizer()
tokenizer.load("./artifacts/bpe.json")

# %%
# Load the trained weights (strict=True: Session 7 kept every state_dict key unchanged)
model_path = "./artifacts/best_checkpoint.pt"
ckpt = load_checkpoint(model_path, device)
config = config_from_checkpoint(ckpt, device)
model = TransformerDecoder(config).to(device)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()
dtype = next(model.parameters()).dtype

# Tolerance policy from Part 1, fixed BEFORE looking at any result
TOL = {torch.float64: dict(atol=1e-8, rtol=1e-6),
       torch.float32: dict(atol=1e-5, rtol=1e-4)}[dtype]

print(f"device={device}  dtype={dtype}  block_size={config.block_size}  tol={TOL}")

# %%
prompt = "Romeo:\n"          # Session 5 sample prompt
prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device)
P = len(prompt_ids)

# 64 fixed continuation tokens from a seeded generator (on CPU so they are identical on any device)
N_FIXED = 64
g = torch.Generator("cpu").manual_seed(0)
continuation = torch.randint(0, config.vocab_size, (N_FIXED,), generator=g).to(device)
ids = torch.cat([prompt_ids, continuation]).unsqueeze(0)      # [1, P + 64]
assert ids.shape[1] <= config.block_size
print(f"P={P}  fixed sequence length={ids.shape[1]}")


# %%
def full_logits(model, ids):
    """Uncached reference, computed once: [1, T] -> [T, V]. Row t depends only on tokens 0..t (causal)."""
    with torch.no_grad():
        return model(ids, kv_cache=None)[0]


def diff_stats(ref, got):
    """Elementwise comparison of two logit tensors of the same shape.

    max_abs : max |got - ref|
    max_rel : max |got - ref| / |ref|, elementwise (blows up where a logit is near 0,
              which is why assert_close uses atol + rtol*|ref| instead of rtol alone)
    ratio   : max |got - ref| / (atol + rtol*|ref|); <= 1 means assert_close passes
    """
    ref, got = ref.cpu().double(), got.cpu().double()   # MPS has no float64
    d = (got - ref).abs()
    rel = d / ref.abs().clamp_min(torch.finfo(torch.float64).tiny)
    ratio = d / (TOL["atol"] + TOL["rtol"] * ref.abs())
    return dict(max_abs=d.max().item(), max_rel=rel.max().item(), ratio=ratio.max().item())


def merge(a, b):
    return {k: max(a[k], b[k]) for k in a}


results = {}

# %%
# 1. Prefill parity: the whole prompt in one cached call vs the uncached forward, ALL positions
ref = full_logits(model, prompt_ids.unsqueeze(0))                     # [P, V]
with torch.no_grad():
    got = model(prompt_ids.unsqueeze(0), kv_cache={})[0]              # [P, V]
torch.testing.assert_close(got, ref, **TOL)
results["prefill"] = diff_stats(ref, got)
print("prefill parity OK      ", results["prefill"])


# %%
# 2. Stepwise parity on the fixed sequence. Both paths see exactly the same tokens.
def cached_parity(model, ids, prefill_len):
    """Prefill ids[:, :prefill_len] in one call, then feed the rest ONE token at a time.
    Compare every cached logit row with the matching row of the uncached reference."""
    ref = full_logits(model, ids)                                     # [T, V]
    cache = {}
    with torch.no_grad():
        out = model(ids[:, :prefill_len], kv_cache=cache)[0]          # [prefill_len, V]
        torch.testing.assert_close(out, ref[:prefill_len], **TOL)
        stats = diff_stats(ref[:prefill_len], out)
        for t in range(prefill_len, ids.shape[1]):
            out = model(ids[:, t:t + 1], kv_cache=cache)[0, -1]       # [V], position t
            torch.testing.assert_close(out, ref[t], **TOL,
                                       msg=lambda m: f"step at position {t}: {m}")
            stats = merge(stats, diff_stats(ref[t], out))
    assert model.cache_length(cache) == ids.shape[1]
    return stats

# a) from an empty cache, one token at a time over prompt + 64 tokens (Part 2 "stepwise")
results["stepwise"] = cached_parity(model, ids, prefill_len=1)
print("stepwise parity OK     ", results["stepwise"])

# b) prefill the prompt, then the 64 fixed tokens one at a time (the generate_cached pattern)
results["prefix_suffix"] = cached_parity(model, ids, prefill_len=P)
print("prefix+suffix parity OK", results["prefix_suffix"])


# %%
# 3. Greedy agreement for 200 tokens, with the near-tie rule from Part 4
N_GREEDY = 200
NEAR_TIE = 1e-6
assert P + N_GREEDY <= config.block_size

ids_uc, logits_uc = generate_uncached(model, prompt_ids, N_GREEDY, greedy=True, return_logits=True)
ids_c, logits_c = generate_cached(model, prompt_ids, N_GREEDY, greedy=True, return_logits=True)

L_uc = torch.stack(logits_uc)                       # [N, V]  (uncached returns [V] per step)
L_c = torch.stack([l[0] for l in logits_c])         # [N, V]  (cached returns [1, V] per step)

# Top-2 gap from the UNCACHED logits: the reference decides what counts as a near tie
top2 = L_uc.cpu().double().topk(2, dim=-1).values
gaps = top2[:, 0] - top2[:, 1]
print(f"smallest top-2 gap over {N_GREEDY} steps: {gaps.min().item():.3e} (step {gaps.argmin().item()})")

mismatch = (ids_uc != ids_c).nonzero()
if len(mismatch) == 0:
    # Same tokens at every step, so every logit row was computed on the same input: compare them all
    torch.testing.assert_close(L_c, L_uc, **TOL)
    results["greedy_200"] = diff_stats(L_uc, L_c)
    print(f"greedy agreement OK: all {N_GREEDY} IDs identical", results["greedy_200"])
else:
    k = mismatch[0].item()
    print(f"IDs diverge first at step {k}: uncached={ids_uc[k].item()} cached={ids_c[k].item()}, "
          f"top-2 gap there = {gaps[k].item():.3e}")
    # Rows after k saw different inputs, so only rows 0..k are a fair logit comparison
    results["greedy_200_until_divergence"] = diff_stats(L_uc[:k + 1], L_c[:k + 1])
    print("logit diffs up to divergence:", results["greedy_200_until_divergence"])
    if gaps[k] < NEAR_TIE:
        print("-> near tie: log it and skip this prompt (not a bug)")
    else:
        raise AssertionError("greedy IDs diverge WITHOUT a near tie: this is a bug")


# %%
# Summary to copy into Notes/Month5Notes/session 8.md
print(f"\nPart 7 results  device={device}  dtype={dtype}  tol={TOL}")
print(f"{'check':<28}{'max_abs':>12}{'max_rel':>12}{'ratio':>10}")
for name, s in results.items():
    print(f"{name:<28}{s['max_abs']:>12.3e}{s['max_rel']:>12.3e}{s['ratio']:>10.3f}")
