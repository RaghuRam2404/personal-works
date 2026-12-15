
# Part 2 — Extend the proof to the whole model (25 min, notes only)

Builds on the single-layer proof in [why kv cache.md](session6%20-%20why%20kv%20cache.md).

Naming: $h^0_j$ = embedding of token $j$ (token + position). $h^\ell_j$ = output of block $\ell$ at position $j$. Positions are 0-indexed.

---

## 1. Two layers: dependency graph and induction

### The graph (2 layers, 3 tokens)

What each node is computed from (arrows point from input to node):

```text
Layer 1
  k¹_j, v¹_j  ←  LN(h⁰_j)                          same position only
  h¹_j        ←  h⁰_j (residual) , q¹_j , k¹_0..j , v¹_0..j , then LN + FFN + residual on row j

Layer 2
  k²_j, v²_j  ←  LN(h¹_j)                          same position only
  h²_j        ←  h¹_j (residual) , q²_j , k²_0..j , v²_0..j , then LN + FFN + residual on row j
```

Expanded per position:

```text
            pos 0            pos 1                 pos 2
h⁰          h⁰_0             h⁰_1                  h⁰_2
k¹,v¹       ← h⁰_0           ← h⁰_1                ← h⁰_2
h¹          ← k¹v¹_0         ← k¹v¹_0,1            ← k¹v¹_0,1,2
k²,v²       ← h¹_0           ← h¹_1                ← h¹_2
h²          ← k²v²_0         ← k²v²_0,1            ← k²v²_0,1,2
```

Every arrow goes **straight down or down-left**, never down-right. Position 2 has no arrow into any node at position 0 or 1.

### The induction

1. $k^\ell_j, v^\ell_j$ are linear projections of $LN(h^{\ell-1}_j)$. LayerNorm normalizes each row on its own, so only position $j$ enters.
2. $h^\ell_j$ attends only to keys and values at positions $\le j$ (causal mask). Everything else in the block works on each row separately:
   - the **residual** add ($x_j + \text{attn}_j$),
   - **LayerNorm**,
   - the **FFN** (Linear → GELU → Linear).
3. Base case: $h^0_j$ is the embedding of token $j$ at position $j$, so it depends only on token $j$.
   Step: if $h^{\ell-1}_i$ depends only on tokens $0..i$ for every $i$, then by 1 and 2, $h^\ell_j$ depends only on tokens $0..j$.
4. So for every layer, $k^{\ell+1}_j$ and $v^{\ell+1}_j$ depend only on tokens $0..j$. Appending token $j+1$ **cannot change** any stored $k^\ell_{\le j}, v^\ell_{\le j}$, as long as the computation is deterministic (see §2).

> Note on direction: $h^1_n$ **does** depend on the earlier tokens $0..n-1$, through attention. What matters is that it does **not** depend on any **later** token. That's why it can be computed once and stored.

### Why every layer needs its own cache

$k^2_j = LN(h^1_j)\,W^2_k$, and $h^1_j$ already mixes in tokens $0..j$ through layer-1 attention. So $k^2_j$ is a **different tensor** from $k^1_j$, with different weights and a different input. Caching only layer 1 would leave layer 2 with nothing to reuse: to get $k^2_{0..j}$ you would have to recompute $h^1_{0..j}$, which means running layer 1 over the whole prefix again.

→ Each layer stores its own $(K, V)$: `kv_cache[layer_id]`.

---

## 2. Determinism: dropout, `eval()` and `inference_mode()`

**Dropout breaks step 4.** In train mode, every call to `nn.Dropout` draws a **new random mask**. Run the same prefix twice and $h^\ell_j$ comes out different each time, and so do $k^{\ell+1}_j$ and $v^{\ell+1}_j$. A stored $k_j$ would no longer equal the recomputed $k_j$, so the cache would return numbers the full computation never produces.

In my model:
- The embedding has no dropout, so $k^1, v^1$ are not affected.
- `attn_dropout`, `residual_dropout` and the FFN dropout all act on $h^1$, so $k^2, v^2$ and every later layer are affected.

→ Cache only under `model.eval()`, which turns dropout into the identity.

**Why `inference_mode()` too.** `eval()` changes only how layers behave. It does **not** turn off autograd. Without `torch.inference_mode()` (or `no_grad`), every cached K/V tensor keeps its computation graph alive, so memory grows with every generated token. Two switches, two problems:

| Switch | Fixes |
|---|---|
| `model.eval()` | Randomness (dropout), so stored = recomputed |
| `torch.inference_mode()` | Memory: no autograd graph attached to cached tensors |

(Aside: during training a cache is pointless anyway. The weights change after every optimizer step, so yesterday's K/V are stale. Training doesn't need one either, because teacher forcing processes the whole sequence in one parallel pass.)

---

## 3. BatchNorm vs LayerNorm

- **LayerNorm:** the mean and variance come from **one row** (one token's `n_embd` features). Per-token, so step 1 holds.
- **BatchNorm, train mode:** the mean and variance are computed **across the batch and all time positions**, including later ones. $LN(h_j)$ would then depend on $h_{j+1}, h_{j+2}, \dots$ through the shared statistics. That breaks **step 1** ("only the same position enters"), and also causality. Appending a token would change the statistics, and so change every earlier $k_j, v_j$.
- **BatchNorm, eval mode:** it uses fixed **running** mean and variance, which are constants. Each row is then normalized on its own, so it **is** per-token again and the argument holds. It still needs `eval()`, which is the same rule as for dropout.

---

## 4. Chunk mask: `P = 3`, `T_new = 2`

Rule: new query `i` sits at absolute position `P + i`, and key `j` is visible ⇔ `j ≤ P + i`. `S = P + T_new = 5`.

```text
keys:                0 1 2 3 4
query at abs pos 3:  1 1 1 1 0
query at abs pos 4:  1 1 1 1 1
```

This is rows `3..4` and columns `0..4` of `tril(ones)`:

```python
torch.tril(torch.ones(8, 8, dtype=torch.bool))[3:5, :5]
# tensor([[ True,  True,  True,  True, False],
#         [ True,  True,  True,  True,  True]])
```

→ `mask[P:S, :S]`. With `P = 0`, this becomes Month 4's `mask[:T, :T]`.

**Why this case matters:** it's the only one where the `[T_new, S]` mask has both 0s and 1s. With `T_new = 1`, the row is all ones and hides slicing mistakes. The naive slice `mask[:2, :5]` gives

```text
1 0 0 0 0
1 1 0 0 0
```

That's the right shape and the wrong values. Query 3 would see only key 0, and query 4 would see keys 0–1. Only a test comparing values against the full computation catches it (Part 5, test 4).

**SDPA trap:** `scaled_dot_product_attention(..., is_causal=True)` aligns non-square masks to the upper left, which is exactly this naive slice. Keep SDPA off on the cached path.

---

# Part 6 — Explain without notes

Code references are to [model.py](../../Month%205/gpt/model.py).

## 1. Why causal masking **and** eval mode are both needed

Reuse needs two things to hold at once: old K/V must **not depend on later tokens** (causal mask), and they must **come out the same every time** (eval mode).

- **Causal mask only, dropout on (train mode).** My model has three dropouts:
  - `attn_dropout(weights)` (line 110),
  - `residual_dropout(y)` (line 131),
  - `nn.Dropout` at the end of `FeedForward` (line 26).

  In train mode, each one draws a new random mask on every call. The mask `[P:P+T, :P+T]` (line 104) keeps $k_j$ independent of later tokens, but $h^1_j$, and so $k^2_j$, would differ from one call to the next. The stored K would no longer equal the recomputed K. My `forward` refuses this case: `assert not self.training` (line 64).
- **Eval mode only, no causal mask.** Everything is deterministic, but without line 104 the query at $j$ would also see later keys. Appending token $j+1$ then changes $h^1_j$, so it also changes $k^2_j, v^2_j$ and every layer above. The stored K/V are stale.

So causality makes old K/V **independent of the future**, and eval mode makes them **repeatable**. Reuse needs both.

## 2. Bidirectional encoder

**Step 2 of the induction fails:** "$h^\ell_j$ attends only to positions $\le j$". An encoder has no `mask` buffer: every position sees all keys, including later ones. Adding a token changes $h^1_j$ for **every** earlier $j$. In `AttentionBlock.forward` (lines 148–149) that new $h^1_j$ is the input to the next block, so every cached $k^\ell, v^\ell$ for $\ell \ge 2$ becomes wrong.

Layer-1 K/V would survive, since they come from `Wk(LN(x_j))` alone, but layer 2 onwards would not. Even the earlier tokens' **outputs** change, so nothing is reusable and the whole sequence must be recomputed. That's why KV caching is a decoder (causal) technique.

## 3. What layer 2's key at position $j$ depends on

Follow `AttentionBlock.forward`:

```python
out = x + self.masked_attn_block(x)          # line 148: LN -> CausalSelfAttention, + residual
ffn = out + self.feed_forward_block(out)     # line 149: LN -> FFN, + residual
```

`ffn[:, j]` is $h^1_j$. Block 2 then computes $k^2_j$ = `Wk(LN(h¹_j))`. Within block 1:
- row $j$ of the attention output uses only keys and values $0..j$ (mask line 104),
- the residual, LayerNorm (lines 139/143) and FFN (Linear → GELU → Linear, lines 20–27) all work on row $j$ alone.

So $k^2_j$ depends on **tokens $0..j$** (their embeddings, line 14) and the weights of blocks 1 and 2, and **not** on token $j+1$ or later. It isn't the same tensor as $k^1_j$, which is why each layer has its own `kv_cache[layer_id]`.

## 4. Which axis grows

**Dim 2, the sequence axis**, of both cached tensors. In my `forward`:

```python
P = kv_cache[layer_id][0].shape[2]           # line 72: read the cached length from dim 2
Kh = torch.cat([K_cache, Kh], dim=2)         # line 98
Vh = torch.cat([V_cache, Vh], dim=2)         # line 114
kv_cache[layer_id] = (Kh, Vh)                # line 116 (line 92 on prefill)
```

`Kh` and `Vh` are `[B, H, S, D]`, and each call grows `S` by `T_new` (= `T` in my code). `Qh` is never stored. `scores` (`[B, H, T, P+T]`) also gets wider each step, but it's thrown away after every call.

Checked by `test_stepwise_from_empty_matches_full_and_cache_grows`: after step `t`, `cache[0][0].shape == (B, H, t+1, D)`.
