[← Month 5 overview](<../Month5.md>) · [← Session 8](<Month5CurrSession8.md>) · [Session 10 →](<Month5CurrSession10.md>)

## Session 9 — Benchmark both generators

### What you should have working at the end

- A frozen benchmark contract, written down **before** any timing.
- `gpt/artifacts.py: load_artifacts(...)`, which loads the tokenizer, config, and best checkpoint from saved files only.
- `benchmarks/benchmark.py`: correctness guard, warm-up, alternating mode order, synchronized wall-clock timing, at least 3 repeats per case, and every measured request written to `benchmarks/raw_times.csv`.
- `benchmarks/make_table.py`, which regenerates `benchmarks/results.csv` and the headline table from the raw CSV alone.
- Real timings for 50, 200, and 800 new tokens in both modes.

Budget: 3–4 hours plus benchmark runtime. Checkpoint: stop after Part 6 (dry run done), if you split the session.

### What carries over and what is new

| From earlier sessions | New in this session |
|---|---|
| Month 4 timed 10,000 cropped, sampled tokens with one `perf_counter` pair | A frozen contract; greedy, uncropped, exact `N` |
| `generate_uncached` / `generate_cached` (Sessions 4, 7), proven equal (Session 8) | Timed under identical conditions |
| `load_checkpoint` (Session 5) | `load_artifacts`: tokenizer + config + checkpoint + fingerprint check |
| Session 5 sample prompt | Reused as the benchmark prompt |

### Before coding: predict

In `notes/session-09.md`:

1. Rank the expected speedup at 50, 200, and 800 tokens. Will it grow, shrink, or stay flat with `N`? Why?
2. Roughly how long will one uncached 800-token request take, compared with one 200-token request: 4×, more than 4×, or less? (Think about the length of each step's input.)
3. Why must cached and uncached runs use exactly the same prompt, checkpoint, and dtype?

### Part 1 — Material

Read [PyTorch's asynchronous-execution notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution). CUDA kernels are queued and run later, so a Python timer stopped right after a call can stop **before** the GPU has finished. Synchronizing at both timing boundaries fixes this. If you benchmark on Apple Silicon (`mps`), the same issue exists, and `torch.mps.synchronize()` is the equivalent. On CPU, no synchronization is needed.

Write the helper once and use it everywhere:

```python
def sync(device: torch.device) -> None:
    if device.type == "cuda": torch.cuda.synchronize(device)
    elif device.type == "mps": torch.mps.synchronize()
```

### Part 2 — Freeze the benchmark contract

Fill in the right-hand column with your **actual** values and commit the table to `notes/session-09.md` before timing anything:

| Item | Required choice | Your value |
|---|---|---|
| Checkpoint | Same trained weights in both modes | `best_checkpoint.pt` step ___ |
| Tokenizer | Same frozen artifact | fingerprint ___ |
| Prompt | Same nonempty raw prompt, encoded once; ≤ 128 tokens | text ___, `P` = ___ |
| Context | ≥ 1024; no truncation or eviction | 1024 |
| Batch size | 1 for headline results | 1 |
| New tokens | Exactly 50, 200, and 800 | |
| Selection | Greedy; no early stopping | |
| Precision | Same in both modes; record weight and cache dtype | ___ |
| Attention | Same custom attention code | your `CausalSelfAttention` |
| Vocabulary head | Last position only, in both modes | `last_logits_only=True` |
| Mode | `model.eval()` + `inference_mode()` | |
| Timing boundary | The generation call, including prefill and cache allocation. **Excluding** tokenization, the initial device transfer, model load, printing, and text decoding | |
| Cache | Empty at the start of every timed cached request | created inside `generate_cached` |
| Throughput numerator | `N` new tokens, not `N + P` | |
| Device / versions | Record | GPU or CPU model, PyTorch, CUDA |

### Part 3 — `load_artifacts`

Create `gpt/artifacts.py`:

```python
def load_artifacts(artifacts_dir: Path, device: str) -> tuple[BasicBPETokenizer, TransformerDecoder, GPTConfig]:
    ...
```

1. Load `tokenizer.json`, `model_config.json`, and `best_checkpoint.pt` (through `load_checkpoint`).
2. Check that the checkpoint's `tokenizer_fingerprint` equals `tokenizer.fingerprint()` and that the config's `vocab_size` equals the tokenizer's. Raise a clear error otherwise.
3. Build the model from the config, load weights with `strict=True`, move it to the device, and call `.eval()`.

Session 11 reuses this function unchanged for the fresh-process reproduction.

### Part 4 — The timing function

```python
def time_request(generate_fn, model, prompt_ids, n: int, device) -> tuple[float, torch.Tensor]:
    with torch.inference_mode():
        sync(device)
        start = time.perf_counter()
        out = generate_fn(model, prompt_ids, n)   # creates its own request state
        sync(device)
        elapsed = time.perf_counter() - start
    return elapsed, out
```

Rules for what stays **outside** this boundary:

- No printing, no `.item()` per token, no decoding, no file writes inside `generate_fn`. Each `.item()` forces a device synchronization on CUDA and adds hidden waiting to the timed path. Session 7's `trace` must be `None` here.
- Do not synchronize after each token. Per-token synchronization is a separate diagnostic (Part 8), not the headline measurement.
- Keep Python dispatch overhead inside the boundary: it is part of what this generator really costs.
- No profiler attached. Profiling is a separate run (Session 10).

### Part 5 — `benchmarks/benchmark.py`

1. `load_artifacts`, then encode the prompt once and move it to the device. Check `P ≤ 128`.
2. **Capacity check first:** assert `P + 800 <= block_size` before running anything.
3. **Correctness guard:** with `N = 50`, assert that greedy cached and uncached return identical IDs. If they ever disagree, stop. Never benchmark a cache that Session 8's guarantees do not cover.
4. **Warm-up:** for each mode and each `N`, run one untimed request. The first calls pay one-time costs (kernel selection, allocator growth, lazy initialization) that steady-state requests do not.
5. **Measure:** at least 3 repeats per (mode, `N`), 5 if runtime allows. Alternate the order (uncached-cached, then cached-uncached, ...), so drift such as thermal throttling or background load does not systematically favor one mode.
6. Append every measured request to `benchmarks/raw_times.csv` **as it completes**:

   ```text
   mode,new_tokens,repeat,elapsed_s,prompt_tokens,batch_size,dtype,checkpoint_id,tokenizer_id,device
   ```

7. Check each output has exactly `N` IDs, outside the timed region.

### Part 6 — Dry run

Run with `N = 50` only and 2 repeats. Check:

- The CSV rows look right, and `elapsed_s` is plausible.
- Repeats agree within about 10–20%. If they vary much more, look for background load, a missing warm-up, or a missing synchronization.
- Extrapolate the uncached 800-token time from your prediction 2 and the 50- and 200-token timings, then decide 3 vs 5 repeats.

Sitting checkpoint.

### Part 7 — Full run and the table

1. Run all six (mode, `N`) combinations with the chosen repeat count.
2. Write `benchmarks/make_table.py`: read `raw_times.csv`, take the **median** `elapsed_s` per (mode, `N`), and compute:

$$
\text{throughput} = \frac{N}{t_{\text{median}}} \qquad
\text{speedup} = \frac{t_{\text{uncached}}}{t_{\text{cached}}}
$$

3. Write `benchmarks/results.csv` and print the markdown table:

| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 50 | | | | | |
| 200 | | | | | |
| 800 | | | | | |

Fill it with **only your measurements**. This is a worksheet. Do not replace any cell with an estimated or "typical" value.

Call the result **generation throughput including prefill**. It is not isolated decode throughput: the denominator contains one prefill plus `N - 1` decodes.

### Part 8 — Recommended diagnostic: time per step vs cache length

This is a separate run, not part of the headline table. For cached and uncached generation of 800 tokens, record the time of **each step** (synchronize before and after each step here, deliberately). Save it to `benchmarks/per_step.csv` with columns `mode, step, input_len, cache_len, elapsed_s`, and plot elapsed time against step.

Session 10's analysis depends on the shape of these two curves. One grows with the prefix and the other stays almost flat, and the flat curve's height tells you the fixed cost per call.

### Part 9 — Explain

Answer without notes:

- Why is synchronization needed around a CUDA (or MPS) timing interval?
- Why does the numerator exclude prompt tokens?
- Why must every cached trial start with an empty cache?
- Why would a cropped uncached baseline be a different workload from an uncropped cache?

### Deliverable

- The frozen contract table with your values.
- `gpt/artifacts.py`, `benchmarks/benchmark.py`, `benchmarks/make_table.py`.
- `benchmarks/raw_times.csv`, `benchmarks/results.csv`, the headline table.
- Optional but recommended: `benchmarks/per_step.csv` and its plot.

### Exit criteria

- [ ] Real raw timings exist for all six length/mode combinations.
- [ ] Timing boundaries and repeat count are documented.
- [ ] The 800-token run does not cross the context limit.
- [ ] The table can be regenerated from the CSV alone.

### Bridge to Session 10

The table says *how much* faster the cache is at each length. It does not say *why* that number, and not a bigger or smaller one. Session 10 counts the work each generator does, compares that count with your measured speedup, finds where the remaining time goes, and reports honestly whether the original 3× target at 800 tokens was met.
