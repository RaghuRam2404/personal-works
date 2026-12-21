[← Month 5 overview](<../Month5.md>) · [← Session 9](<Month5CurrSession9.md>) · [Session 11 →](<Month5CurrSession11.md>)

## Session 10 — Explain and diagnose the result (5 h 40 min, two sittings)

### The story of this session

Session 9 left you with a headline table built only from `raw_times.csv`: median times, throughput and speedup at 50, 200 and 800 new tokens. If you ran its Part 8, you also have `per_step.csv`, with one curve per mode. The table says *how much* faster the cache is. It doesn't say *why* you got that number and not a bigger or smaller one.

Counting the work gives a very different number. A **token-forward** is one token passing through every layer's projections and feed-forward network. With a 128-token prompt and `N = 800`, the uncached generator does 128 + 129 + … + 927 token-forwards, which is `NP + N(N-1)/2` = 102,400 + 319,600 = **422,000**. The cached generator does one prefill of 128 plus 799 one-token decodes: **927**. That is about 455× less work. Your measured speedup will almost certainly be far below 455×, and this session finds out where the difference goes.

Two things break "time is proportional to work" for a model your size. Every forward call pays a **fixed cost per call** (Python dispatch and, on a GPU or MPS device, kernel launches) for each of its operations, however short the input. And a few hundred tokens is a small job for most hardware, so a longer input may take barely longer than a short one. The cache also *adds* costs. In fp32 with your configuration (6 layers, `C = 384`), the stored keys and values at the longest tested length take `2·6·927·384·4` = 17,086,464 bytes, about 17 MB, next to 45.7 MB of weights (11,425,280 parameters × 4 bytes). And every decode step's `torch.cat` copies the whole cache into a new tensor.

The trap is explaining the wrong thing. A surprising number may be a measurement fault, not a property of the cache: a hidden `.item()`, a dtype mismatch, a vocabulary head computed over every position. If you explain a faulty number, you get a convincing story about something that didn't happen. The second trap is "fixing" the speed as soon as you see a gap. A change made without evidence may not touch the real cost, and any change to the cache can break the parity Session 8 proved. So the order is: count the work, read the curves, measure memory, check the evidence, estimate the copy cost, and only then change **at most one** thing, with the tests rerun.

**Sitting 1** builds the explanation from numbers: predict, count the work, read the per-step curves, derive and measure the KV memory, run the evidence checklist, and estimate the cost of `torch.cat`. **Sitting 2** acts on it: the optional bounded correction, the 300–600 word analysis that Session 11 copies into the report, and the explanation out loud.

**What you leave with:** a work-count table next to your measured speedups, a reading of the per-step curves with the fixed cost per call in milliseconds, the KV memory derived and checked against real tensors, a pass/fail evidence checklist, a `torch.cat` cost estimate, optionally one labeled correction, and `notes/session-10-analysis.md`.

### What you should have working at the end

- A work-count model of both generators, evaluated for your actual `P`, `N`, and configuration, and compared with your measured speedups.
- The logical KV-cache size for your configuration, derived from the formula and checked against the real tensors.
- An evidence checklist confirming the benchmark measured what it claims: shapes, devices, dtypes, no hidden synchronization, no autograd graph.
- At most **one** evidence-driven correction within a 2-hour budget, with the correctness suite rerun and the affected benchmarks repeated.
- A 300–600 word analysis, which goes into the final report.

### Time plan

| Sitting | Part | What | Type | Minutes |
|---|---|---|---|---|
| 1 | Predict | Write down three predictions before counting | Deep thinking | 10 |
| 1 | 1 | Count the work each generator does | Deep thinking | 25 |
| 1 | 2 | Explain the gap with the per-step curves | Deep thinking 25, Coding 15 | 40 |
| 1 | 3 | Derive the KV memory and check it on real tensors | Deep thinking 10, Coding 15 | 25 |
| 1 | 4 | Prove the benchmark measured what it claims | Coding 15, Testing 20 | 35 |
| 1 | 5 | Estimate what `torch.cat` growth costs | Deep thinking 15, Testing 20 | 35 |
| **1** | | **Sitting 1 total** | | **170** |
| 2 | 6 | At most one evidence-driven correction (optional) | Coding 75, Testing 45 | 120 |
| 2 | 7 | Write the analysis | Deep thinking | 40 |
| 2 | 8 | Explain out loud with your numbers | Deep thinking | 10 |
| **2** | | **Sitting 2 total** | | **170** |
| | | **Session total** | | **340** |

Part 6 is optional and capped at 2 hours. If Parts 4–5 point to no specific cause, skip it: Sitting 2 becomes 50 minutes and the session 220 minutes. That matches the Month 5 overview's budget of 2–3 hours plus up to 2 hours for the correction. Part 2 assumes `per_step.csv` exists. If you skipped Session 9 Part 8, add about 40 minutes to run it first.

### What carries over and what is new

| From Sessions 6–9 | New in this session |
|---|---|
| The headline table (`results.csv`) | An explanation of why it has those values |
| Optional `per_step.csv` | Read as "fixed cost per call" plus "cost that grows with length" |
| `torch.cat` cache growth (Session 6) | Its copy cost counted, and optionally replaced |
| `cache_length` and the cache dict | Memory measured from the real tensors |

---

#### Sitting 1 (Predict + Parts 1–5): explain the number before touching the code (170 min)

### Before coding: predict (10 min, Deep thinking)

**Why:** If you write your answers down before counting anything, Parts 1–3 show you which parts of the cache you actually understood and which you were repeating. Each question gets answered later with numbers: question 1 by Part 1's uncached column, question 2 by Part 1 step 3, and question 3 by Part 3. A wrong guess here is the most useful line in your notes.

**What to do:** In `notes/session-10.md`:

1. What old-position work does the uncached generator repeat at every step?
2. Does caching stop the new query from reading old keys and values?
3. Why can a cache save compute while using more persistent memory?

### Part 1 — Count the work each generator does (25 min, Deep thinking)

**Why:** "The cache is faster" needs a size before it means anything. Counting token-forwards gives you the largest speedup the cache could possibly deliver if time were proportional to arithmetic. Without that ceiling you can't tell whether a measured 8× is impressive or disappointing, and Part 2 has no gap to explain. The attention column matters for a different reason: it shows that the cache does not remove attention over old positions. It changes the attention cost per step from quadratic to linear in the sequence length. If you believe a decode step reads nothing old, you'll be puzzled later about why cached steps get slightly slower as the cache grows, and why Part 5's copy cost grows at all.

**What to do:** Let the prompt have `P` tokens and the request generate `N`. Count **token-forwards**: one token passing through all layers' projections and FFNs.

| Generator | Calls | Token-forwards | Attention score entries (per layer, per head) |
|---|---|---|---|
| Uncached | `N` calls with inputs of length `P, P+1, ..., P+N-1` | $\sum_{k=0}^{N-1}(P+k) = NP + \tfrac{N(N-1)}{2}$ | $\sum_{k=0}^{N-1}(P+k)^2$ |
| Cached | 1 prefill of `P` + `N-1` decodes of 1 | $P + (N-1)$ | $P^2 + \sum_{k=1}^{N-1}(P+k)$ |

Where the cached row comes from: the prefill pushes all `P` prompt tokens once and computes a `P × P` score matrix. Each of the `N - 1` decodes pushes 1 token whose single query scores against all `P + k` stored keys. The last generated token is never fed back, which is why there are `N - 1` decodes and not `N`.

1. Evaluate both columns for your `P` and for `N = 50, 200, 800`. Compute the ratio uncached/cached for token-forwards.
2. Put that ratio next to your **measured** speedups. For a small model the FLOP ratio is usually far larger than the measured speedup. Write down the size of the gap at each `N`. *Why:* this gap is the thing Part 2 must explain. Write it as a factor (for example "counted 455×, measured ___×").
3. Answer prediction 2 with the table: a cached decode step still reads **all** `P + k` stored keys and values. Its attention cost is linear in `S` per step instead of quadratic, but it is not zero.

### Part 2 — Explain the gap with the per-step curves (40 min: Deep thinking 25, Coding 15)

**Why:** Part 1's count assumes every token-forward costs the same time. The per-step curves show where that assumption fails, step by step, using your own data. The cached curve's height is the fixed cost per call: the time a forward call costs even when it does almost no arithmetic. Once you know that height, the speedup stops being a mystery: the cached generator can never beat `N` times that height, however little arithmetic it does. Rebuilding the headline speedup from the curves is the check that this explanation is right. If the rebuilt number doesn't come close to your table, something else is going on, and Part 4 is where you look for it. Without this Part, your analysis can only say "the measured speedup is lower than the work ratio," which describes the gap without explaining it.

**What to do:** The work count assumes time is proportional to arithmetic. Two things break that assumption at your model's size:

1. **Fixed cost per call.** Each forward call launches roughly the same number of operations regardless of input length: projections, reshapes, softmax, LayerNorms, and so on, times 6 layers. Each operation has Python dispatch cost and (on GPU) a kernel-launch cost. A one-token decode does very little arithmetic per operation, so it is dominated by this fixed cost.
2. **Underused hardware.** Uncached steps with a few hundred tokens are still small matrix multiplies for a GPU. Up to some length, processing 300 tokens may take barely longer than processing 1.

Use your Session 9 `per_step.csv` (run it now if you skipped it):

- The cached curve is nearly flat. Its height is the **fixed cost per decode call**. Record it in milliseconds.
- The uncached curve starts near that same height and rises as the prefix grows. Find where it clearly departs from flat. *Why:* below that length, the uncached step is also mostly fixed cost, so recomputing the prefix is nearly free and the cache saves little. Above it, recomputation starts to cost real time.
- Rebuild the speedup from these curves: total uncached time ≈ the sum of its per-step times, and total cached time ≈ prefill + `(N-1)` × flat height. Does this reproduce your headline speedup within reason? *Why:* a short script that sums `elapsed_s` per mode for the first 50, 200 and 800 steps is enough. The per-step run synchronizes after every step and the headline run does not, so expect some difference. A rebuilt speedup far from the headline one means one of the two runs is not measuring what you think.

Then explain the trend across 50 → 200 → 800 in two or three sentences using these curves, not the FLOP ratio alone.

If you benchmarked on CPU, the picture usually differs: arithmetic dominates sooner, so the measured speedup is closer to the work ratio. Note which regime your device is in.

### Part 3 — Derive the KV memory and check it on real tensors (25 min: Deep thinking 10, Coding 15)

**Why:** The cache is not free. It trades compute for memory that stays allocated for the whole request. At batch size 1 this cost is easy to ignore, but it grows linearly with both batch size and context length. That is why real serving engines run out of cache memory long before they run out of compute, and why techniques like paged caches exist. Checking the formula against the real tensors catches a cache that holds more than it should: an extra copy per layer, a stored query, or a wrong dtype all show up as a mismatch. Session 11 needs these numbers: its report has a section for the KV memory formula with your values, and oral-defense question 16 asks for the logical KV memory at your largest tested length, without notes.

**What to do:** For ordinary multi-head attention with `L` layers, batch `B`, `H` heads, cache length `T`, head dimension `D`, and `s` bytes per element:

$$
\text{KV bytes} = 2 \cdot L \cdot B \cdot H \cdot T \cdot D \cdot s
$$

The 2 counts keys and values. Since `H·D = C`, this equals `2·L·B·T·C·s`.

1. Evaluate it for your configuration at the largest tested cache length (`P + 800 - 1`) and at full capacity (`T = 1024`). *Why `P + 800 - 1`:* the last generated token is returned but never fed back, so its K and V are never stored.
2. Check it against the real tensors after an 800-token cached request: `sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache.values())`. *Rules out:* a cache that stores more (or less) than the formula says. The two numbers should agree exactly.
3. Compare it with the model's weight memory (`parameters × s`). Which is larger at `B = 1`? At what batch size would the cache exceed the weights?

The formula excludes weights, activations, allocator overhead, and the temporary buffers created by concatenation (Part 5).

### Part 4 — Prove the benchmark measured what it claims (35 min: Coding 15, Testing 20)

**Why:** Every explanation in Parts 1–3 assumes the benchmark timed the job described in Session 9's contract. Each check below catches a fault that would change the speedup **without raising an error**, and Session 9's rules were written to prevent exactly these faults. Running the checks costs half an hour. Skipping them can cost you the whole analysis: if, say, the cached path was re-running the prefill, Parts 1 and 2 explain a workload that never ran. This is also why a missed target sends you here first. A miss is more often a fault in the measurement than a slow cache.

**What to do:** Before explaining a number, confirm it measures what you think. Record each check as pass or fail:

- [ ] **Input shapes:** a forward hook on the model shows one call of length `P`, then only length-1 calls. A repeated prefill would show length `P + k`. *Rules out:* a cached generator that recomputes the prefix, so it does uncached work while still passing parity.
- [ ] **Cache device and dtype:** every cached K and V tensor is on the benchmark device and in the benchmark dtype. *Rules out:* a cache that silently moved to CPU or float64, which makes every decode step pay a transfer or slower arithmetic.
- [ ] **No autograd graph:** outputs have `requires_grad == False`, and `torch.is_inference_mode_enabled()` is true inside the generators. *Rules out:* autograd keeping a graph alive for every cached tensor, so memory and time grow with every token (Session 6, Part 2).
- [ ] **No hidden synchronization:** no `.item()`, `.tolist()`, `print`, or `.cpu()` inside the per-token loop with `trace=None`. *Rules out:* a per-token sync that charges one mode extra waiting. Your `trace` branch in `generate_cached` calls `.item()` at every step, so it must be off (Session 9, Part 4).
- [ ] **Equal head work:** both generators use `last_logits_only=True`. *Rules out:* the uncached path computing vocabulary logits for all `P + k` positions and throwing all but one away, which inflates the speedup.
- [ ] **Equal precision:** both modes run in the same dtype, including any autocast. *Rules out:* measuring the speed of lower precision and calling it the cache's effect.
- [ ] **Debug attributes:** `self.last_weights` and `self.last_y` are stored in both modes, so neither gets an advantage. Note them as a candidate cost, not a correctness problem. *Why it matters:* storing them keeps one extra tensor per layer alive after each call. That is a real cost, but an equal one, so it can't explain a gap between modes. Part 6 option 3 is where you remove it if it measurably costs time.

If the 800-token speedup is below 3×, go through this list **first**. A missed target is often a measurement problem before it is a cache problem.

### Part 5 — Estimate what `torch.cat` growth costs (35 min: Deep thinking 15, Testing 20)

**Why:** Part 3 counted the memory the cache *holds*. This Part counts the memory the cache *moves*. Each decode step's `torch.cat` builds a new tensor and copies the entire old cache into it. Notice that the series below sums `P + k` over the steps, the same series as the uncached token-forward count in Part 1. The quadratic growth hasn't disappeared, it has moved from recomputation into copying. Each unit is much cheaper (copying one position's K and V for every layer is `2·L·C·s` = 18,432 bytes in fp32, not a full forward), but it still grows with `N²`. This estimate is the only evidence that decides whether the fixed-capacity buffer in Part 6 is worth building. Without it, you'd be optimizing on a hunch.

**What to do:** Each decode step's `torch.cat` allocates a new tensor and copies the **whole** old cache into it, for both K and V, at every layer. Over one request, the bytes copied grow quadratically with `N`:

$$
\text{bytes copied} \approx \sum_{k=1}^{N-1} 2 \cdot L \cdot B \cdot (P+k) \cdot C \cdot s
$$

1. Evaluate this for `N = 800`, and compare it with the KV size from Part 3.
2. Divide by a rough memory bandwidth for your device. This gives an order-of-magnitude estimate of how much time the copying costs. (Look up your device's figure. Apple Silicon chips range from under 100 GB/s to several hundred, depending on the chip. A copy reads the old tensor and writes the new one, so the real traffic is about twice the bytes copied. At this level of precision, that factor won't change your conclusion.)
3. Compare that estimate with your total cached time. Is concatenation a plausible bottleneck, or negligible?

If you want direct evidence, run **one** short profiler capture (`torch.profiler`, cached generation, `N = 200`), separately from the benchmark. Look at the share of time in `aten::cat` and in kernel launches. Do not start an Nsight course. *Why separately:* a profiler adds overhead to every operation, which would distort the benchmark's numbers (Session 9, Part 4).

Sitting checkpoint: Sitting 1 ends here. Before you stop, write one line in your notes: which cause, if any, Parts 4–5 point to.

---

#### Sitting 2 (Parts 6–8): act on the evidence and write it up (170 min)

### Part 6 — At most one evidence-driven correction, optional and capped at 2 hours (120 min: Coding 75, Testing 45)

**Why:** If Parts 4–5 found a specific cause, fixing it shows the diagnosis was right: the number moves by roughly the amount your estimate predicted. The limits are there for good reasons. **One** change means you know which change moved the number. **Evidence first** means you don't spend two hours on a cost that Part 5 already showed is negligible. And rerunning the Session 8 suite on both implementations is non-negotiable: a faster cache that gives different logits is a bug, not an optimization. Keeping both result sets, labeled, keeps the original headline table honest. Session 11's report and target status are judged on what you measured, not on what you replaced.

**What to do:** Make a correction only if Parts 4–5 point to a specific cause. Candidates, in order of how often they matter:

1. A measurement fault from Part 4: fix it and rerun.
2. **Concatenation is significant.** Replace only the cache storage with fixed-capacity buffers:
   - On the first call, allocate `k_buf, v_buf` of shape `[B, H, block_size, D]` per layer. *Why:* one allocation per request instead of one per step, and no copying of the old cache.
   - Write new values into `[:, :, P : P+T_new]` and track each layer's valid length separately from the tensors (for example, a lengths dict passed alongside the cache). *Prevents:* your current code reads `P` from the cached tensor's shape. With a fixed buffer, that shape is always `block_size`, so `P` would be wrong on every call.
   - Attention reads only `[:, :, :valid_length]`. Uninitialized future slots must **never** become visible: the slice, not the mask, is what guarantees this. *Prevents:* a buffer from `torch.empty` can hold any bit pattern, including `NaN`. A masked score gives weight 0, but `0 × NaN = NaN`, so a mask alone would let garbage values poison the output. The slice never touches those slots.
   - Keep the dynamic version. Parametrize your Session 8 suite over both implementations, and both must pass. *Prevents:* losing your reference. The dynamic cache is the version you already proved correct.
3. Debug attributes measurably cost time: disable `last_weights`/`last_y` storage behind a flag, in both modes. *In both modes*, because disabling it in only one would give that mode an advantage the cache didn't earn.

After any change: rerun `tests/test_kv_cache.py` and `tests/test_attention_cache.py`, rerun the affected benchmark rows with the Session 9 script, and keep both result sets, labeled. Do not build a general allocator, a serving engine, or compilation support.

### Part 7 — Write the analysis (40 min, Deep thinking)

**Why:** This is the paragraph Session 11 copies into `report.md` under "Interpretation," and the 3× target's met/unmet line in Session 11's status table rests on point 5. Writing it now, while Parts 1–6 are fresh, forces every claim to point at a number you measured. If you postpone it, the explanation drifts toward what *usually* happens with KV caches rather than what happened on your machine. The five points below are also the structure of Part 8 and of several oral-defense questions in Session 11.

**What to do:** Write `notes/session-10-analysis.md`. Session 11 copies it into the report. Cover:

1. **The bottleneck removed:** recomputing old positions' projections, FFNs, and quadratic attention at every step. Use your Part 1 numbers.
2. **The work that remains:** one prefill, `N - 1` decode calls, each reading all stored K/V, plus the fixed cost per call from Part 2.
3. **The memory trade-off:** your Part 3 numbers, and how they scale with batch and context.
4. **The observed length trend** at 50/200/800, explained using the per-step curves.
5. **The original target:** state plainly whether ≥ 3× at 800 tokens was met. If it was missed, give the evidence (Part 4 checks, Part 2 curves, Part 5 estimate), not an invented reason.

### Part 8 — Explain out loud with your numbers (10 min, Deep thinking)

**Why:** A finished analysis shows you can write the explanation with your notes open. Saying it without notes shows you understand it. Session 11's oral defense asks how prefill and decode differ in input shape and work, why 3× is a measured goal and not a theorem, and how much KV memory your configuration needs. All three are this Part, out loud.

**What to do:** You should now be able to distinguish, out loud and with numbers from your own runs: **prefill cost**, **repeated-prefix cost** (removed), **decode work** (remaining), and **cache memory traffic** (added).

---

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
