[← Month 5 overview](<../Month5.md>) · [← Session 6](<Month5CurrSession6.md>) · [Session 8 →](<Month5CurrSession8.md>)

## Session 7 — Cache through GPT (2–3 hours, two sittings)

### The story of this session

Session 6 left you with one `CausalSelfAttention` module that remembers its own past. You proved it on a single layer with 10 tokens: fed one at a time, each output matched full recomputation to `1e-12`. But nothing in the real model uses it yet. Generation still goes through `generate_uncached`, which pushes the whole sequence through every layer for every new token. For a 4-token prompt and 5 new tokens, that is `4 + 5 + 6 + 7 + 8 = 30` positions per layer. A cache needs only `4 + 1 + 1 + 1 + 1 = 8`: the prompt once, then one new token per step. At Session 9's longest length, 800 tokens from a 10-token prompt, it is `800 × 10 + (799 × 800) / 2 = 327,600` positions per layer against `10 + 799 = 809`.

This session connects the cache to the whole GPT, so that `generate_cached` really does only that small amount of work. Two things in your model block the way, both named in Session 6's Bridge. `AttentionBlock` wraps attention in an `nn.Sequential`, which can't pass `kv_cache=` through. And `Embedding` always numbers positions from 0, so a decoded token would get position 0 instead of its true position. The plan has two phases. **Prefill** runs the whole prompt once and fills the cache. **Decode** then feeds one token per call.

The trap is that almost every mistake here is silent. A decoded token at position 0 instead of `P` still produces plausible logits, so there is no crash and the text may even look fine. If `past_length` is read *after* layer 0 has extended its cache, it is `T_new` too large and every later offset is wrong. A cache stored on the model leaks one request's tokens into the next. Feeding the last generated token back in costs one wasted forward call. None of these raises an error. That is why the session starts with a paper trace that fixes the exact numbers, and checks parity at the model level before writing the generator.

The session has two sittings. **Sitting 1** makes the model cache-aware: predict the call sequence on paper (Part 1), make three small edits to the model (Part 2), and check one prefill and one decode against the full model (Part 3). **Sitting 2** builds the generator (Part 4), then checks its real trace against your paper trace and explains it from memory (Part 5).

**What you leave with:** a GPT whose forward pass accepts a layer-keyed cache and true position offsets while loading the Month 4 checkpoint unchanged, a `generate_cached` that makes exactly `N` forward calls, and an annotated trace that matches your paper prediction.

### What you should have working at the end

- The layer-keyed cache passed through every `AttentionBlock`, with the same `state_dict` keys as before, so the Month 4 checkpoint still loads.
- `Embedding.forward(idx, start_pos=0)` assigning positions `start_pos .. start_pos + T - 1`.
- `TransformerDecoder.forward(idx, *, kv_cache=None, last_logits_only=False)`, which computes `past_length` once per call, before any layer updates its cache.
- `generate_cached(...)`: one prefill of the full prompt, then `N - 1` one-token decode calls, returning exactly `N` new IDs.
- One generation annotated by hand with input lengths, position IDs, and cache lengths.

Budget: 2–3 hours in two sittings. Checkpoint: stop after Part 3 (model-level single-step parity).

### Time plan

| Sitting | Part | What | Time |
|---|---|---|---|
| 1 | 1 | Predict, reread, and fix the generation contract on paper | 20 min |
| 1 | 2 | Make the model cache-aware: blocks, positions, `past_length` | 40–50 min |
| 1 | 3 | Check one prefill and one decode against the full model | 15 min |
| 2 | 4 | Write `generate_cached` | 40 min |
| 2 | 5 | Compare the real trace with the paper trace, then explain | 30–35 min |

Sitting 1 is about 75–85 minutes and Sitting 2 about 70–75 minutes. If you run short, shorten the explanations at the end of Part 5 to one line each. Don't skip Part 3: it is the only check that separates model bugs from generator bugs.

### What carries over and what is new

| From Sessions 4 and 6 | New in this session |
|---|---|
| Cached `CausalSelfAttention(x, *, kv_cache, layer_id)` | Every block passes the cache down, with its own `layer_id` |
| `AttentionBlock` uses `nn.Sequential(LN, attention)`, which can only pass one argument | Call the two Sequential children separately; keys unchanged |
| `Embedding` numbers positions from 0 | Numbers them from `start_pos` |
| `forward(idx, *, last_logits_only)` | Adds `kv_cache=`; reads `past_length` once |
| `generate_uncached` and `select_next` | `generate_cached` with the same validation rules and the same `select_next` |

---

## Sitting 1 — Make the model cache-aware (about 75–85 min)

### Part 1 — Predict, then fix the generation contract on paper (20 min)

**Why:** Generation has three counters that move at different times: what you feed in, what the cache holds, and what you have selected. Mixing them up gives off-by-one bugs that raise no error. Two examples: feeding the last generated token back in (one wasted forward call, and a cache one token longer than needed), or giving the first decoded token position `P - 1` instead of `P`. This Part fixes the correct numbers before any code exists. Part 5 compares your real trace against this table, and Session 8's generator-accounting test asserts the same contract (`N = 1` gives 1 call and cache length `P`; `N = 5` gives 5 calls and cache length `P + 4`).

**Step A — Predict (5 min).** If you write your guesses down first, you can see afterwards what you actually learned. Step C answers all four questions exactly. In `notes/session-07.md`:

1. If the prompt has `P` tokens, which position's logits predict the first generated token?
2. What position ID should the first generated token receive when it is fed back into the model?
3. Why must every layer use the same past length at the start of a call?
4. For `N` new tokens, how many forward calls does the cached generator make, and what is the cache length after the last one?

**Step B — Reread how a cache tracks positions (5 min).** A cache stores K and V for old tokens, but it doesn't store *where the next token sits*. Real engines work that out from how many tokens are already cached, and your `past_length` will do the same job. Reread the cache-position part of [the caching explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation) from Session 6: how the position of each new token is tracked from the number of cached tokens. Your `past_length` plays that role. Do not import any library class. The point of this month is that you build the cache yourself, and a library class would hide the very bookkeeping this session is about.

**Step C — Trace a request (10 min).** For a prompt of `P = 4` tokens and `N = 3`, fill this table before writing code:

| Operation | Input IDs fed | Input length | Position IDs | Cache length afterward | Token selected |
|---|---|---:|---|---:|---|
| Prefill | `p0 p1 p2 p3` | 4 | `0 1 2 3` | 4 | `g0` (from the logits at position 3) |
| Decode 1 | `g0` | 1 | `4` | 5 | `g1` |
| Decode 2 | `g1` | 1 | `5` | 6 | `g2` |

`g2` is emitted but **never fed back**, because nothing needs its keys and values. So the final cache length is `P + N - 1 = 6`, not `P + N`. The generator makes `1 + (N - 1) = N` forward calls. Token selection runs one step ahead of what the cache has consumed. Your tests in Session 8 assert exactly this contract.

Read the table row by row. Each row's position IDs start at the cache length of the row above (0, then 4, then 5). That is the whole job of `start_pos` and `past_length` in Part 2. Now go back to your Step A guesses and mark which ones were wrong.

If you did Month 4's optional Session 17 (RoPE), this is the same `start_pos` idea. Here it indexes a learned position table instead of rotating Q and K.

### Part 2 — Make the model cache-aware: blocks, positions, `past_length` (40–50 min)

**Why:** For a decode call to be correct, three things must happen together. The cache must reach every layer under that layer's own ID (Step A). The new token must be embedded at its true position (Step B). And that position must come from the cache length *before* any layer extends it (Step C). Each step fixes one of these, and each one fails silently if done wrong: plausible logits, no error. You make all three edits now and check them together in Part 3. They are three small edits along one path through `forward`, so checking each on its own would cost time without isolating anything extra.

**Step A — Pass the cache through every block without changing the checkpoint.**

The cache has to reach every attention layer, each with its own `layer_id`. Session 6 proved that layer 2's keys depend on layer 1's output, so every layer needs its own entry. The tempting fix is to restructure the block into named attributes. But that renames the parameters (`ln.weight` instead of `masked_attn_block.0.weight`). Then neither the Month 4 checkpoint nor your Session 5 checkpoint loads with `strict=True`, and Session 8 Part 7 can't run its parity checks on the trained model.

Month 4's `AttentionBlock` is:

```python
self.masked_attn_block = nn.Sequential(nn.LayerNorm(...), CausalSelfAttention(config))
...
out = x + self.masked_attn_block(x)
```

`nn.Sequential` passes a single positional argument, so it cannot pass `kv_cache` and `layer_id`. Do not restructure the module. Call its two children directly:

```python
def forward(self, x, *, kv_cache=None, layer_id=None):
    ln, attn = self.masked_attn_block[0], self.masked_attn_block[1]
    out = x + attn(ln(x), kv_cache=kv_cache, layer_id=layer_id)
    return out + self.feed_forward_block(out)
```

This keeps every `state_dict` key (`masked_attn_block.0.weight`, `masked_attn_block.1.Wq.weight`, ...) identical. Rerun `scripts/month4_baseline.py` from Session 0. The Month 4 checkpoint must still load with `strict=True` and give the same validation loss. Session 6's fixture proved the attention module alone is unchanged. This rerun proves the whole model is. The feed-forward block needs no cache, because it is per-token: position `j`'s output depends only on position `j`'s input, so a new token's FFN never needs old positions.

In `RepeatedAttentionBlock`, pass the index: `for i, block in enumerate(self.attn_blocks): out = block(out, kv_cache=kv_cache, layer_id=i)`. The `enumerate` index is what keeps each layer's K and V in its own dict entry. If every block got the same `layer_id`, layer 1 would append its keys onto layer 0's tensors, and the numbers would be wrong with no error.

**Step B — Give new tokens their true positions.**

Your model uses learned absolute positions: each token's embedding is its token row plus row `pos` of the position table. Without an offset, a decode call with one token always builds `arange(0, 1)`, so every generated token is embedded as if it were the first token of the text. Nothing crashes, and the logits are still plausible, which is why this bug can hide behind decent-looking text. Session 8 injects exactly this bug ("`Embedding` ignores `start_pos`") and expects the position-offset regression test to catch it.

Change `Embedding.forward(idx, start_pos=0)`:

1. `B, T = idx.shape`, then assert `start_pos + T <= block_size` with a message that names both numbers. The position table has only `block_size` rows. Indexing past it fails with an unhelpful index error, or a device-side assert on GPU, that doesn't tell you which number was too big.
2. Positions are `torch.arange(start_pos, start_pos + T, device=idx.device)`. This is the line you already edited in Session 0.

Training passes nothing, so `start_pos = 0`, and the training computation is unchanged. That keeps `train.py` and every checkpoint valid: the default reproduces the old `arange(0, T)` exactly.

**Step C — Read `past_length` once, before any layer changes the cache.**

The decoder needs one number per call: how many tokens are already cached. That number sets the embedding's `start_pos`. The danger is *when* you read it. Session 8 lists "compute `past_length` after layer 0 has run" as its optional fourth injected bug.

```python
def forward(self, idx, *, kv_cache=None, last_logits_only=False):
    past_length = cache_length(kv_cache, self.config.n_layer)
    x = self.embedding(idx, start_pos=past_length)
    x = self.repeated_attention(x, kv_cache=kv_cache)
    ...
```

Write `cache_length(kv_cache, n_layer)`:

- `None` or `{}` returns 0. `None` means caching is off (training, `generate_uncached`). `{}` means caching is on with nothing stored yet (the prefill call). Both start at position 0.
- Otherwise, assert there is an entry for **every** layer `0..n_layer-1` and that all K and V tensors have the same length on axis 2, then return it. *Rules out:* a missing entry (a block that never got the cache or its `layer_id`) and layers of different lengths (one layer that appended twice or not at all). Either would otherwise give wrong offsets with no error.

Why compute it here, once, *before* the blocks run? Layer 0 extends its cache during the call. Any code that read the length from `kv_cache[0]` after layer 0 had run would see `past_length + T_new`, and would give later layers, or the positions, the wrong offset. Each attention layer reads its own `P` from its own entry before extending it, which agrees with the decoder's value at call boundaries. Session 8's layer-isolation test checks that they agree.

**Return contract.** This plan **mutates the caller-owned dict** and returns logits only. The caller creates `kv_cache = {}` per request and passes it on every call. (Returning a new cache each call is an equally valid contract. Pick one, write it in the docstring, and test it.) The reason to write it down: with the mutating contract, the dict *is* the request's state. Whoever creates it decides how long the request's cache lives, and Part 4 relies on that by creating it fresh inside the generator.

### Part 3 — Check one prefill and one decode against the full model (15 min)

**Why:** Part 2 changed three separate places (blocks, embedding, decoder). This check tests them together with the smallest possible case before you build a generator on top. If you skip it and `generate_cached` gives wrong tokens, you can't tell whether the bug is in the model path or in the generator loop. Here a failure can only come from Part 2. The full suite is Session 8. This check tells you whether the foundation holds.

**What to do:** On the tiny config from Session 4's generator tests (float64, `eval()`, `inference_mode()`). Float64 makes a real bug stand out against rounding noise. `eval()` turns dropout off so cached and recomputed K/V can match. `inference_mode()` stops autograd from keeping the graph of every cached tensor.

1. `full = model(ids[:, :P+1])`.
2. `cache = {}`; `a = model(ids[:, :P], kv_cache=cache)`; `b = model(ids[:, P:P+1], kv_cache=cache)`.
3. Check that `a[:, -1]` equals `full[:, P-1]` (prefill) and `b[:, -1]` equals `full[:, P]` (decode).
   - Prefill match. *Rules out:* the cached path changing how the prompt itself is processed (for example, an empty `{}` treated as "caching off", or blocks passing the cache incorrectly).
   - Decode match. *Rules out:* a wrong position offset (Step B), a wrong `past_length` (Step C), and the wrong mask slice from Session 6.
4. Check that `cache_length(cache, n_layer) == P + 1`, and that every layer has an entry. *Rules out:* a block that didn't receive the cache, or blocks sharing one `layer_id`. A matching decode logit alone doesn't prove every layer stored its own K and V.

The full suite is Session 8. This check tells you whether to continue.

**Sitting checkpoint.** Stop here if you are splitting the session.

---

## Sitting 2 — Build the generator and check it (about 70–75 min)

### Part 4 — Write `generate_cached`: one prefill, then one-token decodes (40 min)

**Why:** This is the function Session 8 proves correct and Session 9 times against `generate_uncached`. For that timing to mean anything, the two generators must differ **only** in the cache: same validation, same token selection, same output handling. Any other difference shows up as a speed difference that has nothing to do with caching. The steps also guard the generator-level bugs from Session 8. Creating the cache fresh inside the function prevents the cross-request leak ("cache reused across requests"). Checking capacity before any forward pass is what the boundary test counts with a hook.

**What to do:** Add to `gpt/generate.py`, with the same signature as `generate_uncached` plus an optional trace:

```python
def generate_cached(model, prompt_ids, max_new_tokens, *, greedy=True, temperature=1.0,
                    generator=None, trace: list | None = None) -> torch.Tensor:
```

1. Use the **same validation** as Session 4: 1-D nonempty prompt, `N >= 1`, `P + N <= block_size` before any forward pass, and `not model.training`. Put these checks in one shared helper used by both generators. *Why one helper:* if each generator had its own copy, the copies could drift apart, so one generator would accept a request the other rejects. The capacity check runs before any forward pass so an over-long request fails at once, with no wasted compute. Session 8's boundary test counts forward calls and expects 0.
2. Inside `torch.inference_mode()`:
   - `kv_cache = {}`, created fresh **inside** the function, so each request gets its own. *Rules out:* request A's tokens appearing in request B's cache. Session 8 injects this as a mutable default `kv_cache={}` or a module-level dict.
   - `out = torch.empty(N, dtype=torch.long, device=...)`.
   - **Prefill:** `logits = model(prompt_ids[None], kv_cache=kv_cache, last_logits_only=True)[0, -1]`; `out[0] = select_next(logits, ...)`.
   - **Decode:** for `i` in `1..N-1`: `logits = model(out[i-1:i][None], kv_cache=kv_cache, last_logits_only=True)[0, -1]`; `out[i] = select_next(...)`.

   Compare the loop with your Part 1 table. The decode feeds `out[i-1]`, the token selected on the *previous* call, and the loop stops at `N - 1`, so the final token is never fed back.
3. If `trace` is a list, append one record per call: operation, input length, start position, cache length after the call, selected ID. Use `.item()` only when tracing. Session 9 explains why `.item()` must stay out of the timed loop. (In short: each `.item()` forces a GPU synchronization and adds hidden waiting to every token.)
4. Return `out`.
5. Never store the cache on `self` or on the model. A cache stored on the model leaks between requests and can end up in a checkpoint. Session 8's request-isolation test also checks that `model.state_dict().keys()` is unchanged.

Output storage matches the uncached path: both write into a preallocated tensor. Neither generator should get an output-handling advantage over the other.

### Part 5 — Compare the real trace with your paper trace, then explain (30–35 min)

**Why:** Part 1 was your prediction. The trace is what the code actually does. Putting them side by side is the fastest way to catch an off-by-one: an extra forward call, a decode that starts at the wrong position, a final cache length of `P + N` instead of `P + N - 1`. The greedy agreement run is a quick smoke check before Session 8's proof. As the Bridge explains, matching token IDs are encouraging but don't prove that the logits match. The explanations close the session: passing checks shows the code works, and explaining it from memory shows you understand why. Session 9 needs that understanding when it asks why prefill and decode take different amounts of time per token.

**Step A — Annotate one generation (15 min).** On the tiny model, run `generate_cached` with a 4-token prompt, `N = 5`, and a trace. Copy the trace into `notes/session-07.md` next to your Part 1 table. Add a column with each layer's cache length from `{i: k.shape[2] for i, (k, v) in cache.items()}`. To inspect the cache, temporarily return it or use a debug flag. All layers must show the same length at every call boundary. This column checks what a single length can't show: that every layer grew together. With `P = 4` and `N = 5`, you should see 5 calls, start positions `0, 4, 5, 6, 7`, and cache lengths `4, 5, 6, 7, 8`.

**Step B — Greedy agreement (5 min).** Run a quick agreement check, before the full suite: with greedy selection and `N = 20` on three random prompts, `generate_cached` and `generate_uncached` return identical IDs.

Do not add timing yet. Speed is measured only after Session 8 proves correctness. A fast generator that computes the wrong thing tells you nothing, and timing code added now would be tuned to a generator that may still change.

**Step C — Explain (10 min).** Answer without notes:

- Why is prefill not the same workload as a one-token decode? Compare input shapes and the shapes of `scores` in each.
- Why is a "cached" generator that feeds the whole prompt again on every step still wrong, even if its outputs happen to match?
- Why does token selection run one step ahead of the inputs the cache has consumed?

### Deliverable

- Cache passed through `AttentionBlock` and `RepeatedAttentionBlock`, with unchanged `state_dict` keys and the Month 4 checkpoint still loading.
- `Embedding(start_pos=...)`, `cache_length`, and the new `TransformerDecoder.forward`.
- `generate_cached` sharing validation and `select_next` with `generate_uncached`.
- The Part 1 table, the annotated trace, and the greedy agreement check.

### Exit criteria

- [ ] One full-prompt prefill is followed only by one-token decode calls.
- [ ] Position offsets are correct.
- [ ] Every layer cache has the same valid length at call boundaries.
- [ ] A fresh request cannot see another request's cache.

### Bridge to Session 8

Agreement on 20 greedy tokens from three prompts is encouraging, but it is not a proof. A wrong position offset or mask can produce logits that are close enough to pick the same `argmax` most of the time. Session 8 replaces "the text looks the same" with logit-level parity at every step, and proves that each test catches the deliberately injected bug it targets.
