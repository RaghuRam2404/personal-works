[← Month 5 overview](<../Month5.md>) · [← Session 5](<Month5CurrSession5.md>) · [Session 7 →](<Month5CurrSession7.md>)

## Session 6 — Cache inside attention (2–3 hours, one sitting)

### The story of this session

In Session 5, `generate_uncached` pushed the **whole** sequence through the model for every new token. Almost all of that work repeats something already computed. A KV cache removes the repetition. But you shouldn't take "cache K and V" on trust. **Prove it to yourself on paper first.**

Take one attention head and 3 tokens, and write every matrix out row by row. Then add a 4th token and ask which numbers are actually new. The derivation answers three questions:

- Why old keys and values never change.
- Why the new token needs its own query but no old queries.
- Why its mask row has to start at position `P`, not 0.

That proof is Part 1. Everything after it applies the proof:

- extend it from one layer to the whole model,
- turn it into code in `CausalSelfAttention.forward` in [Month 5/gpt/model.py](<../../../Month 5/gpt/model.py>),
- show with tests that the cached path gives the same numbers as full recomputation.

All of this happens on **one** attention module with tiny random weights. Session 7 threads the cache through the whole GPT.

**What you leave with:** a hand derivation of why a KV cache is needed and legal, an attention module that remembers its own past, and tests showing it matches recomputing everything.

### Targets for today (from Month5.md's KV-cache checklist)

- [ ] The reuse argument is written from the dependency graph, covering multiple layers and determinism.
- [ ] The offset mask is derived by hand and implemented as the buffer slice `[P:S, :S]`.
- [ ] Attention-level cached output matches the full prefix within `1e-12` (float64).
- [ ] The cache length grows by exactly `T_new` on every call.

All written answers go in [Notes/Month5Notes/session6 - why kv cache.md](<../../../Notes/Month5Notes/session6 - why kv cache.md>).

### Time plan

| Part | What | Time |
|---|---|---|
| 1 | Prove on paper that only K and V need caching | 15 min |
| 2 | Extend the proof to the whole model | 25 min |
| 3 | Save the module's current output before editing | 15 min |
| 4 | Implement the cached `forward` | 50–60 min |
| 5 | Tests | 45–60 min |
| 6 | Explain without notes | 10 min |

If you're short on time, cut Part 6 to its first two questions. Don't cut Part 3: once you edit the code, you can't create that snapshot any more.

---

### Part 1 — Prove on paper that only K and V need caching

**Why:** "Cache K and V" is easy to repeat and easy to get subtly wrong. If you derive it by hand, with every row written out, you *see* which numbers depend on which tokens. Then the cache stops being a trick you were told about: it's the only sensible thing to do. Every later step (the mask slice, the shape ledger, the tests) comes from this derivation.

**What to do:** On paper, with one head, 3 tokens, and embedding size `d`:

1. **Projections.** Write $X = [x_1; x_2; x_3]$ and compute $Q = XW_q$, $K = XW_k$, $V = XW_v$ **row by row**. Show that $k_j$ and $v_j$ depend only on $x_j$.
2. **Scores and mask.** Expand $QK^\top$ into its 3×3 entries $q_i k_j$. Add the causal mask $M$ (0 on and below the diagonal, $-\infty$ above it).
3. **Attention matrix.** Apply softmax to get a lower-triangular $A$ with entries $p_{ij}$, each row summing to 1.
4. **Output.** Expand $AV$ row by row. Make a table of which query, keys, and values each output row $o_i$ needs.
5. **Add token 4.** Write $o_4$ in full. Mark every quantity it uses as **new** (from $x_4$), **old and unchanged**, or **not used**. What size is the score matrix for this step?
6. **Conclude.** Why cache K and V, and why not Q? Why does that make it a "KV cache" and not a "QKV cache"?
7. **The mask row for token 4.** With `P = 3` cached tokens, which keys can the new query see? Show it's row `P` of `tril(ones)`, which is `mask[3:4, :4]`. Then show that the naive `mask[:1, :4]` gives `1 0 0 0`: right shape, wrong values.

Write the derivation in your notes. The rest of the session builds on it.

---

### Part 2 — Extend the proof to the whole model (25 min, notes only)

**Why:** Part 1 proves "old K/V don't change" for **one** layer whose input is the raw $x_j$, with nothing random in it. In your model, layer 2's keys come from layer 1's **output**, and every block contains dropout and LayerNorm. If any of these mixes positions, or gives different numbers on each call, the cache silently returns stale values. Each answer below becomes a rule the code or the tests enforce.

Add a new section to your notes and answer:

1. **Two layers (the dependency graph).** Sketch a 2-layer decoder on 3 tokens with nodes $h^0_j, k^1_j, v^1_j, h^1_j, k^2_j, v^2_j, h^2_j$. Draw an arrow from every input each node uses. Then write the induction in 3–4 lines:
   - $h^1_j$ uses attention over positions $\le j$, plus per-token LayerNorm, FFN, and residual (see `AttentionBlock.forward` in your model.py).
   - So $h^1_j$ depends only on tokens $0..j$.
   - So $k^2_j$ and $v^2_j$, which come from $LN(h^1_j)$, also depend only on tokens $0..j$.

   Conclude why **every layer needs its own cache entry**, and why caching only layer 1 is not enough.
2. **Determinism.** Your module has `attn_dropout`, `residual_dropout`, and FFN dropout. Why does train-mode dropout break "stored $k_j$ = recomputed $k_j$"? That's why the cache runs only under `model.eval()`. Also add one line on why you need `torch.inference_mode()` as well: without it, autograd keeps the computation graph of every cached tensor alive, so memory grows with every token. `eval()` and `inference_mode()` are two separate switches.
3. **BatchNorm vs LayerNorm.** In train mode, BatchNorm computes statistics across batch **and time** positions. Which step of the argument would that break? In eval mode it uses fixed running statistics. Is it per-token then?

Then do the **chunk mask**, the case where the mask row is not all ones. By hand, for `P = 3`, `T_new = 2`, using the rule `key j visible ⇔ j ≤ P + i`:

```text
query at abs pos 3:  ? ? ? ? ?
query at abs pos 4:  ? ? ? ? ?
```

Check it in a Python shell: `torch.tril(torch.ones(8, 8, dtype=torch.bool))[3:5, :5]`. This is the only case where a wrong slice changes some values but not others. Part 5's chunk test exists because of it.

> One more warning: PyTorch's SDPA `is_causal=True` aligns non-square masks to the **upper left**. That's exactly the naive-slice bug from Part 1, step 7. The commented-out SDPA block in your `forward` must stay commented out on the cached path.

---

### Part 3 — Save the module's current output before editing (15 min)

**Why:** `train.py` and your Session 5 checkpoints rely on today's `forward(x)`. If the rewrite changes the no-cache path even slightly, your trained model quietly becomes a different model. A saved "before" output is the only way to prove later that it didn't change.

Write a small script, for example `Month 5/scripts/make_attn_fixture.py`:

1. Build a config: `GPTConfig(vocab_size=50, block_size=32, n_embd=24, n_head=3, n_layer=1, dtype=torch.float64, dropout=0.1)`. Keep dropout **non-zero** on purpose, so the tests show that `eval()` really disables it.
2. `torch.manual_seed(0)`, then build a standalone `CausalSelfAttention(cfg).eval()`.
3. Make `x = torch.randn(2, 10, 24, dtype=torch.float64)`, and under `torch.inference_mode()` compute `y = attn(x)`.
4. Check Part 1 on your real module:
   - Prefix invariance: `attn(x[:, :8])[:, :7]` equals `attn(x[:, :7])`.
   - The first 7 rows of `attn.Wk(x[:, :8])` equal `attn.Wk(x[:, :7])`. Do the same for `Wv`.
5. Save `{"seed": 0, "config": ..., "state_dict": attn.state_dict(), "x": x, "y": y}` to `Month 5/test/fixtures/attn_before.pt`.

Saving the `state_dict` means the test doesn't depend on the module creating its weights in the same order after your edit.

---

### Part 4 — Implement the cached `forward` (50–60 min)

**Why:** You already know why reuse is legal (Parts 1–2) and which mask to use (Part 1, step 7, and the Part 2 chunk mask). What's left is bookkeeping. The main risk is putting `T_new` where `S` belongs, or the other way round. Shapes still broadcast, so you'd get no error, only wrong numbers. Check each line against the ledger.

**The contract.** Session 7 depends on this, so write it in your notes:

```python
# kv_cache is None -> caching off (training, generate_uncached)
# kv_cache == {}   -> caching on, nothing stored yet (first call of a request)
# kv_cache[layer_id] == (Kh_all, Vh_all), each [B, H, S, D]
```

Rules, each preventing a specific bug that Session 8 injects:

- Check `if kv_cache is not None`, **never** `if kv_cache`. An empty `{}` is falsy, so `if kv_cache` would treat the first cached call as "caching off".
- Never use `kv_cache={}` as a default argument. Python creates a default once and shares it, so one request's cache would leak into the next.
- Use only layer indices as dict keys.

**Shape ledger, using the variable names in your model.py:**

```text
x               [B, T_new, C]
Qh, Kh, Vh      [B, H, T_new, D]       from Wq/Wk/Wv of the new positions only
P               = Kh_past.shape[2] if layer_id in kv_cache else 0
S               = P + T_new            assert S <= self.block_size
Kh_all, Vh_all  [B, H, S, D]           torch.cat([past, new], dim=2)
scores          [B, H, T_new, S]       Qh @ Kh_all.transpose(2, 3) / D**0.5
mask            [T_new, S]             ~self.get_buffer("mask")[P:S, :S]
weights         [B, H, T_new, S]       softmax(dim=3); self.last_weights = weights
pre_out         [B, H, T_new, D]       dropout(weights) @ Vh_all
concat, y       [B, T_new, C]          transpose(1,2).contiguous().view(B, T_new, C)
```

**Steps:**

1. Change the signature to `forward(self, x, *, kv_cache=None, layer_id=None)`. The `*` keeps every existing `attn(x)` call working.
2. If `kv_cache is not None`, `assert layer_id is not None`. Without a layer ID, every layer would overwrite the same entry.
3. Think of `T` as `T_new` from here on. Q/K/V projection and the `view`/`transpose` stay exactly as they are.
4. Read `P`, compute `S`, assert `S <= self.block_size`. Move your existing `T <= block_size` assert here, because `S` is what indexes the mask.
5. If there's a past entry, concatenate along `dim=2`. Then store `kv_cache[layer_id] = (Kh_all, Vh_all)`.
6. Score, mask with `[P:S, :S]`, softmax, dropout, `@ Vh_all`, merge heads, `c_proj`, residual dropout. This is your existing code with the ledger's shapes.
7. Return only the `T_new` new rows.

**Desk-check before running:** with `kv_cache=None`, you get `P = 0` and `S = T_new = T`, the slice becomes `[0:T, :T]`, and `Kh_all` is `Kh`. That is your current code exactly. Read through the function once with those values.

---

### Part 5 — Tests (45–60 min)

**Why:** "Matches full recomputation" is the only proof that counts. Each test below catches a **different** way the cache can be wrong. Testing only one pattern lets the other bugs through.

Create `Month 5/test/test_attention_cache.py`. Load the module and `x` from the fixture, set `B = 2` everywhere (this catches code that assumes a single sequence), use `.eval()`, and run everything inside `torch.inference_mode()`. Let `full = attn(x[:, :n])` be the reference.

| # | Test | What it rules out |
|---|---|---|
| 1 | `attn(x)` with `kv_cache=None` equals the fixture's `y` (atol `1e-12`) | The rewrite changing training and the Session 5 checkpoints |
| 2 | **Stepwise from empty:** a fresh `{}`, feed `x[:, t:t+1]` for t = 0..9. Each output equals `full[:, t]`. After each call, `kv_cache[0][0].shape == (2, 3, t+1, 8)` and `kv_cache[0][1]` has the same shape | Drift as the cache grows; the empty-dict falsy bug; appending twice, or on the wrong axis |
| 3 | **Prefill then one token:** call on `x[:, :5]`, then on `x[:, 5:6]`. Both outputs match `full` | Bugs in the prompt-then-decode pattern that generation uses |
| 4 | **Prefix then a 2-token chunk:** `x[:, :3]`, then `x[:, 3:5]`. Both match | A wrong offset mask; the only test where the `[T_new, S]` mask has both 0s and 1s (Part 2's chunk mask) |
| 5 | **Weights over all keys:** after test 3's decode, `attn.last_weights[..., 0, :]` is `> 0` at all 6 key positions | The naive `[:T_new, :S]` slice from Part 1, step 7, where the new token sees only key 0 |
| 6 | **Overflow:** fill the cache to `block_size`, then one more call raises | Silently indexing past the end of the mask buffer |

Then run `pytest Month\ 5/test/` so that `test_generate.py`, which goes through the full model with no cache, still passes. That's your regression check that the old behaviour is untouched.

**Deliberate break (5 min, optional but worth it):** temporarily change the slice to `[:T_new, :S]`. Which tests fail? Write the answer in your notes, then revert. Session 8 does this formally.

---

### Part 6 — Explain without notes (10 min)

**Why:** Passing tests shows the code works. Explaining it from memory shows *you* understand why. Sessions 7 and 8, and any real serving engine you read later, depend on that.

Answer out loud, then write one line for each in your notes:

1. Causal masking and eval mode **together** justify reuse. What goes wrong with only one of them?
2. In a bidirectional encoder, which step of the argument fails, and why can't it use a KV cache like this?
3. What does layer 2's key at position `j` depend on?
4. Which axis of which tensor grows by `T_new` on each call?

---

### Deliverable

- Notes: the Part 1 derivation, the Part 2 extension (two-layer graph and induction, dropout and `inference_mode`, BatchNorm, the `P=3, T_new=2` mask), the cache contract, and the Part 6 answers.
- `test/fixtures/attn_before.pt`, created **before** the edit.
- Cached `CausalSelfAttention.forward(x, *, kv_cache=None, layer_id=None)`.
- `test/test_attention_cache.py` passing, plus `test/test_generate.py` still passing.

### Bridge to Session 7

Two things in your model.py will block threading the cache through the full GPT:

- In `AttentionBlock`, attention lives inside `nn.Sequential(LayerNorm, CausalSelfAttention)`, and `Sequential` can't pass `kv_cache=` or `layer_id=` through.
- `Embedding.forward` always uses positions `arange(0, T)`, so a decoded token would get position 0 instead of `P`.

Session 7 fixes both and writes the prefill-then-decode generator.
