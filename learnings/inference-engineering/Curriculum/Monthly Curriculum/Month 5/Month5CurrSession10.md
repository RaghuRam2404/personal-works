[← Month 5 overview](<../Month5.md>) · [← Session 9](<Month5CurrSession9.md>) · [Session 11 →](<Month5CurrSession11.md>)

## Session 10 — Explain and diagnose the result

### What you should have working at the end

- A work-count model of both generators, evaluated for your actual `P`, `N`, and configuration, and compared with your measured speedups.
- The logical KV-cache size for your configuration, derived from the formula and checked against the real tensors.
- An evidence checklist confirming the benchmark measured what it claims: shapes, devices, dtypes, no hidden synchronization, no autograd graph.
- At most **one** evidence-driven correction within a 2-hour budget, with the correctness suite rerun and the affected benchmarks repeated.
- A 300–600 word analysis, which goes into the final report.

Budget: 2–3 hours, plus up to 2 hours if you make the optional correction.

### What carries over and what is new

| From Sessions 6–9 | New in this session |
|---|---|
| The headline table (`results.csv`) | An explanation of why it has those values |
| Optional `per_step.csv` | Read as "fixed cost per call" plus "cost that grows with length" |
| `torch.cat` cache growth (Session 6) | Its copy cost counted, and optionally replaced |
| `cache_length` and the cache dict | Memory measured from the real tensors |

### Before coding: predict

In `notes/session-10.md`:

1. What old-position work does the uncached generator repeat at every step?
2. Does caching stop the new query from reading old keys and values?
3. Why can a cache save compute while using more persistent memory?

### Part 1 — Count the work

Let the prompt have `P` tokens and the request generate `N`. Count **token-forwards**: one token passing through all layers' projections and FFNs.

| Generator | Calls | Token-forwards | Attention score entries (per layer, per head) |
|---|---|---|---|
| Uncached | `N` calls with inputs of length `P, P+1, ..., P+N-1` | $\sum_{k=0}^{N-1}(P+k) = NP + \tfrac{N(N-1)}{2}$ | $\sum_{k=0}^{N-1}(P+k)^2$ |
| Cached | 1 prefill of `P` + `N-1` decodes of 1 | $P + (N-1)$ | $P^2 + \sum_{k=1}^{N-1}(P+k)$ |

1. Evaluate both columns for your `P` and for `N = 50, 200, 800`. Compute the ratio uncached/cached for token-forwards.
2. Put that ratio next to your **measured** speedups. For a small model the FLOP ratio is usually far larger than the measured speedup. Write down the size of the gap at each `N`.
3. Answer prediction 2 with the table: a cached decode step still reads **all** `P + k` stored keys and values. Its attention cost is linear in `S` per step instead of quadratic, but it is not zero.

### Part 2 — Explain the gap between counted work and measured time

The work count assumes time is proportional to arithmetic. Two things break that assumption at your model's size:

1. **Fixed cost per call.** Each forward call launches roughly the same number of operations regardless of input length: projections, reshapes, softmax, LayerNorms, and so on, times 6 layers. Each operation has Python dispatch cost and (on GPU) a kernel-launch cost. A one-token decode does very little arithmetic per operation, so it is dominated by this fixed cost.
2. **Underused hardware.** Uncached steps with a few hundred tokens are still small matrix multiplies for a GPU. Up to some length, processing 300 tokens may take barely longer than processing 1.

Use your Session 9 `per_step.csv` (run it now if you skipped it):

- The cached curve is nearly flat. Its height is the **fixed cost per decode call**. Record it in milliseconds.
- The uncached curve starts near that same height and rises as the prefix grows. Find where it clearly departs from flat.
- Rebuild the speedup from these curves: total uncached time ≈ the sum of its per-step times, and total cached time ≈ prefill + `(N-1)` × flat height. Does this reproduce your headline speedup within reason?

Then explain the trend across 50 → 200 → 800 in two or three sentences using these curves, not the FLOP ratio alone.

If you benchmarked on CPU, the picture usually differs: arithmetic dominates sooner, so the measured speedup is closer to the work ratio. Note which regime your device is in.

### Part 3 — KV memory

For ordinary multi-head attention with `L` layers, batch `B`, `H` heads, cache length `T`, head dimension `D`, and `s` bytes per element:

$$
\text{KV bytes} = 2 \cdot L \cdot B \cdot H \cdot T \cdot D \cdot s
$$

The 2 counts keys and values. Since `H·D = C`, this equals `2·L·B·T·C·s`.

1. Evaluate it for your configuration at the largest tested cache length (`P + 800 - 1`) and at full capacity (`T = 1024`).
2. Check it against the real tensors after an 800-token cached request: `sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache.values())`.
3. Compare it with the model's weight memory (`parameters × s`). Which is larger at `B = 1`? At what batch size would the cache exceed the weights?

The formula excludes weights, activations, allocator overhead, and the temporary buffers created by concatenation (Part 5).

### Part 4 — Evidence checks

Before explaining a number, confirm it measures what you think. Record each check as pass or fail:

- [ ] **Input shapes:** a forward hook on the model shows one call of length `P`, then only length-1 calls. A repeated prefill would show length `P + k`.
- [ ] **Cache device and dtype:** every cached K and V tensor is on the benchmark device and in the benchmark dtype.
- [ ] **No autograd graph:** outputs have `requires_grad == False`, and `torch.is_inference_mode_enabled()` is true inside the generators.
- [ ] **No hidden synchronization:** no `.item()`, `.tolist()`, `print`, or `.cpu()` inside the per-token loop with `trace=None`.
- [ ] **Equal head work:** both generators use `last_logits_only=True`.
- [ ] **Equal precision:** both modes run in the same dtype, including any autocast.
- [ ] **Debug attributes:** `self.last_weights` and `self.last_y` are stored in both modes, so neither gets an advantage. Note them as a candidate cost, not a correctness problem.

If the 800-token speedup is below 3×, go through this list **first**. A missed target is often a measurement problem before it is a cache problem.

### Part 5 — The cost of `torch.cat` growth

Each decode step's `torch.cat` allocates a new tensor and copies the **whole** old cache into it, for both K and V, at every layer. Over one request, the bytes copied grow quadratically with `N`:

$$
\text{bytes copied} \approx \sum_{k=1}^{N-1} 2 \cdot L \cdot B \cdot (P+k) \cdot C \cdot s
$$

1. Evaluate this for `N = 800`, and compare it with the KV size from Part 3.
2. Divide by a rough memory bandwidth for your device. This gives an order-of-magnitude estimate of how much time the copying costs.
3. Compare that estimate with your total cached time. Is concatenation a plausible bottleneck, or negligible?

If you want direct evidence, run **one** short profiler capture (`torch.profiler`, cached generation, `N = 200`), separately from the benchmark. Look at the share of time in `aten::cat` and in kernel launches. Do not start an Nsight course.

### Part 6 — At most one bounded correction (optional, ≤ 2 hours)

Make a correction only if Parts 4–5 point to a specific cause. Candidates, in order of how often they matter:

1. A measurement fault from Part 4: fix it and rerun.
2. **Concatenation is significant.** Replace only the cache storage with fixed-capacity buffers:
   - On the first call, allocate `k_buf, v_buf` of shape `[B, H, block_size, D]` per layer.
   - Write new values into `[:, :, P : P+T_new]` and track each layer's valid length separately from the tensors (for example, a lengths dict passed alongside the cache).
   - Attention reads only `[:, :, :valid_length]`. Uninitialized future slots must **never** become visible: the slice, not the mask, is what guarantees this.
   - Keep the dynamic version. Parametrize your Session 8 suite over both implementations, and both must pass.
3. Debug attributes measurably cost time: disable `last_weights`/`last_y` storage behind a flag, in both modes.

After any change: rerun `tests/test_kv_cache.py` and `tests/test_attention_cache.py`, rerun the affected benchmark rows with the Session 9 script, and keep both result sets, labeled. Do not build a general allocator, a serving engine, or compilation support.

### Part 7 — Write the analysis (300–600 words)

Write `notes/session-10-analysis.md`. Session 11 copies it into the report. Cover:

1. **The bottleneck removed:** recomputing old positions' projections, FFNs, and quadratic attention at every step. Use your Part 1 numbers.
2. **The work that remains:** one prefill, `N - 1` decode calls, each reading all stored K/V, plus the fixed cost per call from Part 2.
3. **The memory trade-off:** your Part 3 numbers, and how they scale with batch and context.
4. **The observed length trend** at 50/200/800, explained using the per-step curves.
5. **The original target:** state plainly whether ≥ 3× at 800 tokens was met. If it was missed, give the evidence (Part 4 checks, Part 2 curves, Part 5 estimate), not an invented reason.

### Part 8 — Explain

You should now be able to distinguish, out loud and with numbers from your own runs: **prefill cost**, **repeated-prefix cost** (removed), **decode work** (remaining), and **cache memory traffic** (added).

### Deliverable

- The work-count table for your `P`, `N`, and measured speedups.
- Per-step curve interpretation.
- The KV memory derivation, with the measured check.
- The evidence checklist.
- The `torch.cat` cost estimate, and optionally the profiler capture.
- Optionally: one correction, with parity tests rerun and labeled benchmark rows.
- `notes/session-10-analysis.md`.

### Exit criteria

- [ ] You can distinguish prefill cost, repeated-prefix cost, decode work, and cache-memory traffic.
- [ ] Any optimization preserved correctness and benchmark fairness.
- [ ] The measured target status is reported honestly.

### Bridge to Session 11

Everything now exists: a tokenizer, a trained model, two proven-equal generators, measurements, and an explanation. Session 11 checks that someone else could reproduce all of it from the saved artifacts alone, writes the report, and tests whether you can rebuild and defend the core ideas without notes.
