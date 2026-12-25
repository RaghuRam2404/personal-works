

Based on the Month5CurrSession10.min.md file

all outputs are in the [](../../Month%205/scripts/session10_count_calls_part1.ipynb)

## Idea 1

For P=5, N=50, 200, 500

For 50, speedup is 2.704x compared to 27.31x token_forward save
For 200, speedup is 3.423x compared to 102.45x token_forward save
For 800, speedup is 6.471x compared to 402.49x token_forward save


## Idea 2

For 50 token output, uncached_avg_step_time: 3.001ms vs cached_avg_step_time: 1.119ms
Speed for 50 token output is 2.68x
For 200 token output, uncached_avg_step_time: 4.864ms vs cached_avg_step_time: 1.261ms
Speed for 200 token output is 3.86x
For 800 token output, uncached_avg_step_time: 9.644ms vs cached_avg_step_time: 1.455ms
Speed for 800 token output is 6.63x

## Idea 6

```
Decide this from Idea 5, not from a hunch. If `cat` is a small share of cached time (say under ~20%), fixing it won't change your explanation, so skip it.
```

For a small model, it should be as we spend less time doing the cat work. But in a bigger model, unacceptable at 64k context, as we move 1.2PB of data at 6.7 hours.

```
Would a buffer fix the CUDA result?
```

No.

The cached step on CUDA takes ~3.4 ms at N = 50, 200 and 800. cat copies far more data at N = 800, yet the time doesn't change, so copying isn't what limits it.
The time goes to the CPU launching ~100 small kernels per step. The GPU finishes each one quickly and waits for the next. This is overhead-bound.
cat needs 12 launches per step (K and V × 6 layers). A buffer also needs 12 writes. It removes bytes, not launches, so the speedup would stay at about 0.93×.
What would help: fewer launches (torch.compile, CUDA Graphs), or more work per launch (bigger model, longer context, larger batch).


## to carry forward to session 11

1. Removed. The cache removes recomputing old positions. For P = 5 and N = 800, uncached generation does 323,600 token-forwards and cached does 804, a work ratio of 402×. That is a ceiling, not a prediction: the measured Mac CPU speedup is 6.47×.

2. Remaining. One prefill and 799 decodes remain. Each decode still reads all stored K/V and pays a fixed cost of about 1.0 ms on the Mac CPU, mostly per-operation overhead. The step time rises to about 1.5 ms as the cache grows, from torch.cat copying and from attention reading more K/V.

3. Memory. At T = 804 the cache holds 14.8 MB of K/V, against 45.7 MB of weights. It grows linearly with batch size and context, and becomes larger than the model at B ≥ 4.

4. Trend. On the Mac CPU the speedup grows 2.70× → 3.42× → 6.47× for N = 50, 200, 800. Uncached time per token rises from 2.76 to 8.89 ms as the prefix gets longer, while cached time only rises from 1.02 to 1.37 ms. On CUDA both stay flat (about 3.2 ms uncached, 3.4 ms cached), because the time goes to launching many small kernels, not to arithmetic. The cache removes arithmetic but adds 12 cat launches per step, so it is slightly slower.

5. Target (≥ 3× at N = 800). Met on Mac CPU (6.47×), Mac MPS (3.65×) and Colab CPU (7.16×). Missed on Colab CUDA (0.93×). The evidence is that uncached CUDA time per token is the same at N = 50 and N = 800 (3.17 vs 3.19 ms), so recomputing the prefix costs almost nothing there. The trust checks passed, so this is a property of a small model on an overhead-bound GPU, not a benchmark bug.

