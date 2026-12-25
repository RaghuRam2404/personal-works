[← Full version](<Month5CurrSession10.md>) · [← Session 9](<Month5CurrSession9.md>) · [Session 11 →](<Month5CurrSession11.md>)

# Session 10 (min): why you got the speedup you got

**About 2 hours. Five ideas, a few small tasks, one short write-up.**

Session 9 gave you the headline: the cache made generation **6.5×** faster on the Mac CPU, and **0.93×** on Colab CUDA, where it was actually *slower*. On paper the cache removes far more work than that. This session finds out where the rest of the speedup went.

Each idea below has:
- **Idea**: the thing to remember.
- **Task / Q**: do it or answer it *before* you open the answer.
- **Dig deeper**: only if you're curious. Skip it freely.

Your setup: `P = 5`, `L = 6` layers, `C = 384`, `H = 6`, `D = 64`, fp32, 11,425,280 params (45.7 MB).

Your inputs from Session 9: `benchmarks/results.csv` and `benchmarks/per_step.csv`.

---

## Idea 1: the work count is a ceiling, not a prediction

**Idea:** count **token-forwards**: one token passing through every layer's projections and FFN.

| Generator | Calls | Token-forwards |
|---|---|---|
| Uncached | `N` calls of length `P, P+1, …, P+N-1` | `NP + N(N-1)/2` |
| Cached | 1 prefill of `P` + `N-1` decodes of 1 | `P + N - 1` |

The ratio is the speedup you would get **if time were proportional to arithmetic**. For a small model it never is, and the gap between the two numbers is what the rest of this session explains.

**Task:** for `P = 5` and `N = 50, 200, 800`, compute the uncached/cached ratio. Put it next to your measured mac_cpu speedups (2.7×, 3.4×, 6.5×) and write the gap as a factor.

<details><summary>Answer</summary>

| N | Work ratio | Measured | Gap |
|---|---|---|---|
| 50 | 27× | 2.7× | 10× |
| 200 | 102× | 3.4× | 30× |
| 800 | 402× | 6.5× | 62× |
</details>

**Q:** Does a cached decode step still read old keys and values?

<details><summary>Answer</summary>

Yes, all `P + k` of them. The cache removes *recomputing* old K and V. It doesn't remove *reading* them. Per step, attention becomes linear in length instead of quadratic, not zero. Keep this in mind for Idea 5.
</details>

---

## Idea 2: every forward call has a floor (the fixed cost per call)

**Idea:** a forward call runs about 90 small operations (LayerNorm, linear, reshape, attention, add… × 6 layers, plus the head). Each one costs roughly **10 µs of Python/dispatch overhead** however little arithmetic it does. 90 × 10 µs ≈ **1 ms**. A 1-token decode is almost pure overhead.

So the real formula is not the work ratio. It's closer to:

```
speedup ≈ (average uncached step time) / (cached step time)
```

and the cached step time can't go below the floor.

The shape you should expect in `per_step.csv`:

```
time per step
    |                                          .... uncached (rises as the prefix grows)
    |                              .....
    |                  .....
    |  ..........                                   (starts near the floor)
    |=============================================== cached (nearly flat = the floor)
    +-----------------------------------------------
     0                                          N   step
```

**Task (15 min of code):** from `per_step.csv` (mac_cpu, N = 800):
1. Read the cached curve's height in ms. That's your floor.
2. Read the uncached time at step 0, 200 and 800.
3. Sum `elapsed_ns` per mode and divide uncached by cached. Does it match the 6.5× headline?

<details><summary>Answer</summary>

1. Cached: ~1.0 ms, rising slowly to ~1.5 ms by step 800.
2. Uncached: ~2.3 ms at step 0, ~6 ms at step 200, ~15 ms at step 800.
3. 7.7 s / 1.16 s ≈ **6.6×**, against a 6.5× headline. Close enough, so the explanation holds. (The per-step run syncs after every step and the headline run doesn't, so a small difference is expected.)
</details>

**Q:** At N = 50 the uncached step is only ~2.5–3.4 ms. What's the best speedup you could ever get at N = 50, even with a perfect cache?

<details><summary>Answer</summary>

About 3.4 / 1.0 ≈ 3×. You measured 2.7×. With short sequences the uncached step is *also* mostly overhead, so recomputing the prefix is nearly free and there's little left for the cache to save. The speedup grows with N because the uncached step grows and the cached step doesn't. That's your 50 → 200 → 800 trend in one sentence.
</details>

**Dig deeper:** a 5-token prefill takes longer than a 1-token decode, even though the arithmetic is tiny in both. Why? (Hint: does the same code path run? Think about the causal mask.)

---

## Idea 3: on a GPU, recomputing is free when the hardware is idle

This is the most important idea in the session.

**Task:** from `results.csv` (colab_cuda), divide each median time by N to get **ms per token** for both modes at N = 50 and N = 800. What do you notice?

<details><summary>Answer</summary>

| N | Uncached ms/token | Cached ms/token | Speedup |
|---|---|---|---|
| 50 | 3.2 | 3.4 | 0.92× |
| 800 | 3.2 | 3.4 | 0.93× |

The uncached time per token is **flat**: an 800-token forward costs the same as a 5-token one.
</details>

**Q:** Why doesn't an 800-token forward cost more than a 5-token forward on the GPU? And why would the cache be *slightly slower*?

<details><summary>Answer</summary>

A GPU can do thousands of multiply-adds in parallel. 800 rows × 384 columns barely uses it, so 5 rows and 800 rows take the same time. What you're actually timing is the **CPU launching about 90 kernels per call**. Colab's host CPU is slow (compare colab_cpu with mac_cpu), so each launch costs about 35 µs and the GPU sits waiting.

When the time is all launch overhead, removing arithmetic saves nothing. The cache *adds* operations instead: 2 `torch.cat` per layer = 12 extra kernels per call, plus dict handling. So it comes out slightly slower.

**Regime words to remember:**
- **Overhead-bound** (also called launch-bound): time ≈ number of ops × cost per op. Small models on a GPU live here.
- **Compute-bound**: time ≈ FLOPs / hardware speed. Only here does the full work ratio from Idea 1 show up.
- MPS sits in between: 1.07× at N=50, 3.65× at N=800, because long uncached steps finally start to cost real GPU time.
</details>

**Dig deeper:** this is exactly why production engines use **CUDA Graphs** and `torch.compile`: they launch the 90 kernels as one, which removes the floor. Note it for later months. Don't build it now.

---

## Idea 4: the cache trades compute for memory

**Idea:**

```
KV bytes = 2 · L · B · T · C · s        (2 = K and V,  C = H·D,  s = bytes per element)
```

The cache lives for the whole request and grows with **batch × context**. That's why real servers run out of cache memory before they run out of compute, and why paged caches (vLLM) exist.

**Q:** Compute it for `B = 1` at your longest run, `T = P + 800 - 1 = 804`. Then: at what batch size does the cache outgrow the 45.7 MB of weights?

<details><summary>Answer</summary>

`2 · 6 · 1 · 804 · 384 · 4 = 14,819,328 bytes ≈ 14.8 MB`. At full context (`T = 1024`): ≈ 18.9 MB.

45.7 / 14.8 ≈ 3.1, so at **B = 4** the cache is bigger than the model itself. Why `804` and not `805`? The last generated token is returned but never fed back, so its K and V are never stored.
</details>

**Task (5 min of code):** after an 800-token cached run, sum `k.numel() * k.element_size() + v.numel() * v.element_size()` over the cache. It should equal your formula **exactly**. If it doesn't, the cache holds something it shouldn't, like an extra copy or the wrong dtype.

---

## Idea 5: the quadratic didn't disappear, it moved into copying

**Idea:** every decode step, `torch.cat` allocates a new tensor and copies the **whole** old cache into it (K and V, every layer). The copied bytes grow as `Σ (P + k)`. That's the same series as the uncached work count in Idea 1. Each unit is just much cheaper: copying one position costs `2·L·C·s` bytes, not a full forward.

**Q:** First compute `2·L·C·s` for your model. Then: at the *last* step (cache ≈ 804 positions), how many MB does `cat` copy, and how long does that take at ~100 GB/s? Compare that with how much your cached curve rose in Idea 2.

<details><summary>Answer</summary>

`2·6·384·4 = 18,432 bytes` per position. `18,432 × 804 ≈ 14.8 MB`. A copy reads and writes, so ~30 MB of traffic. 30 MB / 100 GB/s ≈ **0.3 ms**. Your curve rose ~0.5 ms (1.0 → 1.5 ms). So `cat` probably explains most of the rise, and reading the longer K/V in attention explains the rest.

Over the whole request: `18,432 × Σ(5+k) for k = 1..799 ≈ 6 GB copied`, which is roughly 0.1–0.2 s out of 1.1 s cached. That's real but not dominant. (Look up your Mac chip's memory bandwidth: base M-series ≈ 100 GB/s, Pro ≈ 150–270, Max ≈ 400+.)
</details>

**Dig deeper:** the fix is a preallocated buffer `[B, H, block_size, D]` that you write into and slice `[:valid_len]` from. Why must you *slice* and not just mask the unused slots? (`torch.empty` can contain NaN, and `0 × NaN = NaN`.)

---

## Trust check: did the benchmark measure what it claims? (15 min)

A strange number (like 0.93×) is often a measurement bug, not a cache property. Check each one yourself, by reading code or running a quick test:

- [ ] **No hidden sync:** no `.item()`, `.tolist()`, `print` or `.cpu()` inside the decode loop when `trace=None`. *(A sync per token charges one mode extra waiting.)*
- [ ] **No autograd:** the timed call runs under `inference_mode` / `no_grad`.
- [ ] **Equal head work:** both generators use `last_logits_only=True`. *(Otherwise uncached computes logits for every position and looks slower than it is.)*
- [ ] **Timing syncs:** the benchmark syncs the device before starting and after stopping the clock on cuda/mps.
- [ ] **Input shapes:** a forward hook shows one call of length `P`, then only length-1 calls. *(A repeated prefill would still pass parity but do uncached work.)*
- [ ] **Cache device and dtype:** every cached K/V tensor is on the benchmark device and in fp32.

If all six pass, the CUDA 0.93× is a real property of an overhead-bound GPU, not a bug.

---

## Decide: Part 6 (the optional fix)

Decide this from Idea 5, not from a hunch. If `cat` is a small share of cached time (say under ~20%), fixing it won't change your explanation, so skip it. Also ask: would a buffer fix the CUDA result? (Look again at what Idea 3 says the GPU is bound by.)

---

## Write-up: `notes/session-10-analysis.md` (30 min)

Session 11 copies this into the report. Five short paragraphs, about 300 words, every claim tied to a number you produced above:

1. **Removed:** recomputing old positions. (Idea 1: work ratio at N=800 = ___×)
2. **Remaining:** 1 prefill + ___ decodes, each reading all stored K/V, each paying the ___ ms floor. (Idea 2)
3. **Memory:** ___ MB of KV at T=804 vs 45.7 MB weights; the cache wins at B ≥ ___. (Idea 4)
4. **Trend:** why 50 → 200 → 800 goes ___ → ___ → ___ on CPU, and why CUDA stays flat. (Ideas 2 and 3)
5. **Target (≥ 3× at 800):** met or not on each device, plainly. For any miss, give the evidence (Idea 3 + trust check), not a guess.

---

## Say it out loud (5 min, no notes)

Explain these four in one breath each, using your numbers:

- **Prefill cost:** one call over P tokens.
- **Repeated-prefix cost:** what the cache removes.
- **Decode work:** what remains (floor + reading K/V).
- **Cache memory traffic:** what the cache adds (storage + `cat` copies).

If you can also explain why *"on a small model the GPU is overhead-bound, so the cache can't help"*, you've got the session.
