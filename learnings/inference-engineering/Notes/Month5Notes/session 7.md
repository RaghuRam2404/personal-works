
After changes in model.py file as pre the [Month5CurrSession7.md](../../Curriculum/Monthly%20Curriculum/Month%205/Month5CurrSession7.md) file, the baseline [month4_baseline.py](../../Month%205/scripts/month4_baseline.py) is running correctly and getting exactly same values as before

Checkpoint before the generate_cached functions is written in [session7_checkpoint.py](../../Month%205/scripts/session7_checkpoint.py) file.

## Part 5 Step C — Explain

Example throughout: P = 4 prompt tokens, H heads, head size D, embedding width C = H × D.

### 1. Why is prefill not the same workload as a one-token decode?

Shapes, per layer:

| | Prefill (4 prompt tokens) | Decode step i (1 token, i tokens already generated) |
|---|---|---|
| Input `x` | `[1, 4, C]` | `[1, 1, C]` |
| Q | `[1, H, 4, D]` | `[1, H, 1, D]` |
| K, V (after joining the cache) | `[1, H, 4, D]` | `[1, H, 4+i, D]` |
| `scores = Q @ Kᵀ` | `[1, H, 4, 4]`: square, causal mask hides the upper triangle | `[1, H, 1, 4+i]`: one row, mask hides nothing |

- **Prefill is matrix × matrix.** Each weight matrix multiplies a P-row input, so every weight read from memory is used P times. Lots of arithmetic per byte read, so it is **compute-bound**. All prompt tokens are processed in parallel, so the cost per token is low.
- **Decode is matrix × vector.** The same weights multiply a 1-row input, so every weight is read and used once. On top of that, the whole K/V cache (`4 + i` positions in every layer) is read to produce one row of `scores`. Little arithmetic per byte read, so it is **memory-bandwidth-bound**. One token per step, one step after another.

Session 9 measures this: prefill time grows with the prompt length, while time per decode token is roughly flat and set by memory reads.

### 2. Why is a "cached" generator that re-feeds the whole prompt every step still wrong, even if its outputs match?

**(a) Cache kept between steps: the outputs are wrong.**
- After prefill, the cache holds positions 0–3 (length 4).
- Step 2 re-feeds `p0..p3` plus `g0`. `cache_length` returns 4, so the embedding gives them positions **4–8** instead of 0–4.
- The cache now holds the prompt twice, as if the text were `p0 p1 p2 p3 p0 p1 p2 p3 g0`. The model predicts the next token of a different text, so the logits are wrong, not slightly off.
- The cache grows 4 → 9 → 15 → … and soon goes past `block_size`.

**(b) Cache reset to `{}` every step: the outputs are correct, but there is no real cache.**
- Every step recomputes K and V for every position, like `generate_uncached`: `4 + 5 + 6 + 7 + 8 = 30` positions per layer instead of `4 + 1 + 1 + 1 + 1 = 8`.
- The cache is filled and thrown away: it costs memory and bookkeeping and saves nothing.

**Lesson:** matching outputs show the result is right, not that the work is right. A KV cache is a promise about work: each token's K and V are computed exactly once. That is why the trace is checked (input lengths 4, 1, 1, 1, 1 and cache lengths 4, 5, 6, 7, 8), not only the output IDs. Case (b) passes an output comparison and fails the trace check.

### 3. Why does token selection run one step ahead of what the cache has consumed?

**Rule:** the logits at position `t` predict the token at position `t + 1`.

Prefill feeds positions 0–3. The cache now holds K and V for 0–3 (what the model has *consumed*). The logits at position 3 select `g0`, the token for **position 4**. `g0`'s K and V don't exist yet: they are computed only when `g0` is fed in on the next call.

| After call | Cache holds positions | Token just selected sits at |
|---|---|---|
| Prefill | 0–3 (length 4) | 4 (`g0`) |
| Decode 1 | 0–4 (length 5) | 5 (`g1`) |
| Decode k | 0–(3+k) | 4+k |

The selected token is always one position past what the cache holds.

**What this means for the last token:** `g(N-1)` is selected but never fed back. Its K and V would only be needed to predict token N+1, which nobody asked for, so feeding it would waste a forward call.
- forward calls = 1 prefill + (N − 1) decodes = **N**
- final cache length = **P + N − 1**, not P + N

My trace confirmed it: N = 5 gave 5 calls and a final cache of 8 = 4 + 5 − 1.
