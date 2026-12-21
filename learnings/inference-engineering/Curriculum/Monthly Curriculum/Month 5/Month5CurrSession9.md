[← Month 5 overview](<../Month5.md>) · [← Session 8](<Month5CurrSession8.md>) · [Session 10 →](<Month5CurrSession10.md>)

## Session 9 — Benchmark both generators (5 h 10 min, two sittings)

### The story of this session

Session 8 left you with two generators that provably compute the same thing. `generate_uncached` and `generate_cached` agree on the full logit vector at every step, and each of three injected bugs is caught by a named test. You also reran parity on the trained checkpoint, on the device and dtype you will time. So far, though, you have no speed number you could defend. Month 4 timed 10,000 cropped, sampled tokens with a single `perf_counter` pair. Session 7's notebook reported 34.91× from one run. One run with one timer says little: you can't tell how much of that number came from the cache and how much from the conditions it ran under.

The work difference itself is easy to state. At the 800th generated token, the uncached generator pushes the whole prefix through all 6 layers again: `P + 799` positions, which is 927 positions if your prompt has 128 tokens. The cached generator pushes exactly 1 position and reads the rest from stored K and V. This session measures how much of that difference shows up as **wall-clock time** (time on a real clock, as a user would experience it) at 50, 200 and 800 new tokens. The Month 5 overview sets the target: at least 3× faster at 800 tokens. Session 10 explains the result and judges the target. Session 11 reruns your benchmark in a fresh process to check it can be reproduced.

The trap: timing mistakes don't raise errors. They give numbers that look reasonable. On a GPU, a Python timer can stop before the GPU has finished the work. The first request pays one-time setup costs that later ones don't. A machine that heats up slows down whichever mode runs later. Counting prompt tokens as "generated" inflates throughput. Cropping the uncached input quietly changes what the model computes. Choosing these conditions after you have seen some numbers lets you, without noticing, pick the ones that flatter the cache. None of these crash, so the only defence is order. Write the rules down first, build the harness to enforce them, test the harness on a short dry run, and only then collect the numbers you will report.

**Sitting 1** builds and checks the measuring setup: predict, learn why GPU timers mislead, freeze the contract, load everything from saved files, write the timed boundary and the benchmark script, and dry-run it at `N = 50`. **Sitting 2** produces the evidence: the full six-case run, a table regenerated from raw data, the per-step diagnostic that Session 10 reads, and explanations from memory.

**What you leave with:** a frozen contract with your real values, `gpt/artifacts.py`, `benchmarks/benchmark.py` and `benchmarks/make_table.py`, raw timings for all six (mode, `N`) cases in `raw_times.csv`, a headline table rebuilt from that CSV alone, and (recommended) `per_step.csv` with its plot.

### What you should have working at the end

- A frozen benchmark contract, written down **before** any timing.
- `gpt/artifacts.py: load_artifacts(...)`, which loads the tokenizer, config, and best checkpoint from saved files only.
- `benchmarks/benchmark.py`: correctness guard, warm-up, alternating mode order, synchronized wall-clock timing, at least 3 repeats per case, and every measured request written to `benchmarks/raw_times.csv`.
- `benchmarks/make_table.py`, which regenerates `benchmarks/results.csv` and the headline table from the raw CSV alone.
- Real timings for 50, 200, and 800 new tokens in both modes.

### Time plan

| Sitting | Part | What | Type | Minutes |
|---|---|---|---|---|
| 1 | Predict | Write down three predictions before measuring | Deep thinking | 10 |
| 1 | 1 | Learn why a GPU timer can stop too early, and write `sync` | Reading 15, Coding 5 | 20 |
| 1 | 2 | Freeze every benchmark condition before timing | Deep thinking | 25 |
| 1 | 3 | Load everything from saved files with `load_artifacts` | Coding 30, Testing 5 | 35 |
| 1 | 4 | Define the one timed boundary and what stays outside it | Coding 10, Deep thinking 10 | 20 |
| 1 | 5 | Write `benchmarks/benchmark.py` | Coding | 60 |
| 1 | 6 | Dry-run at `N = 50` and choose the repeat count | Testing | 25 |
| **1** | | **Sitting 1 total** | | **195** |
| 2 | 7 | Full run, then the table from CSV | Testing 30, Coding 30 | 60 |
| 2 | 8 | Per-step diagnostic for Session 10 | Coding 25, Testing 15 | 40 |
| 2 | 9 | Explain from memory | Deep thinking | 15 |
| **2** | | **Sitting 2 total** | | **115** |
| | | **Session total** | | **310** |

Part 7's 30 testing minutes assume the full run finishes in about that time. On a slow device, uncached 800-token requests can take much longer. Part 6's extrapolation tells you how long, so you can start the run and work on `make_table.py` while it goes. Stop after Part 6 if you split the session there.

### What carries over and what is new

| From earlier sessions | New in this session |
|---|---|
| Month 4 timed 10,000 cropped, sampled tokens with one `perf_counter` pair | A frozen contract; greedy, uncropped, exact `N` |
| `generate_uncached` / `generate_cached` (Sessions 4, 7), proven equal (Session 8) | Timed under identical conditions |
| `load_checkpoint` (Session 5) | `load_artifacts`: tokenizer + config + checkpoint + fingerprint check |
| Session 5 sample prompt | Reused as the benchmark prompt |

---

#### Sitting 1 (Predict + Parts 1–6): build the measuring setup and prove it on a dry run (195 min)

### Before coding: predict (10 min, Deep thinking)

**Why:** If you write your guesses down before timing, the table in Part 7 tells you something about your own understanding, not just about the code. A prediction you got wrong is the most useful thing on the page. Prediction 2 also has a job later: Part 6 uses it to extrapolate how long the 800-token run will take. Session 10 then explains the trend you predict in question 1.

**What to do:** In `notes/session-09.md`:

1. Rank the expected speedup at 50, 200, and 800 tokens. Will it grow, shrink, or stay flat with `N`? Why?
2. Roughly how long will one uncached 800-token request take, compared with one 200-token request: 4×, more than 4×, or less? (Think about the length of each step's input.)
3. Why must cached and uncached runs use exactly the same prompt, checkpoint, and dtype?

### Part 1 — Learn why a GPU timer can stop too early (20 min: Reading 15, Coding 5)

**Why:** When Python calls a CUDA operation, PyTorch puts the GPU work in a queue and returns right away. The GPU runs it later. So `time.perf_counter()` right after `generate_fn(...)` can measure how long it took to *queue* the work, not how long the work took. You get no error and a number that is too small. You also need a sync at the **start**: without it, work still queued from an earlier call (the warm-up, or the previous repeat) runs inside your timed interval and gets charged to this request. Every timing in Parts 4–8 goes through the helper you write here, so getting it right once protects all of them.

**What to do:** Read [PyTorch's asynchronous-execution notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution). CUDA kernels are queued and run later, so a Python timer stopped right after a call can stop **before** the GPU has finished. Synchronizing at both timing boundaries fixes this. If you benchmark on Apple Silicon (`mps`), the same issue exists, and `torch.mps.synchronize()` is the equivalent. On CPU, no synchronization is needed: CPU operations finish before the call returns.

Write the helper once and use it everywhere:

```python
def sync(device: torch.device) -> None:
    if device.type == "cuda": torch.cuda.synchronize(device)
    elif device.type == "mps": torch.mps.synchronize()
```

### Part 2 — Freeze every benchmark condition before timing (25 min, Deep thinking)

**Why:** Each row below is a choice that changes the measured speedup by itself, without the cache being any faster or slower. If you choose these after seeing numbers, you will tend to keep whichever choice made the cache look good, even without meaning to. Writing them down and committing the file *before* the first timing makes the result honest. Session 11 also uses this table to reproduce your run in a fresh process.

**What to do:** Fill in the right-hand column with your **actual** values and commit the table to `notes/session-09.md` before timing anything:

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

**What each row protects against.** Write a short version of these reasons next to your table:

- **Checkpoint and tokenizer.** The correctness guard in Part 5 compares the two modes' token IDs. That comparison only means something if both use the same weights and the same token boundaries. A different tokenizer also encodes the prompt to a different `P`, which changes the amount of work.
- **Prompt ≤ 128 tokens, context ≥ 1024.** 128 + 800 = 928 ≤ 1024, so the longest request fits without cropping. If the uncached generator cropped its input to the last `block_size` tokens, it would compute something different from the cache (the Month 5 overview's "Eight hundred tokens need context" section), and you'd be timing two different jobs.
- **Exactly `N`, greedy, no early stopping.** If one mode stopped early on some token, it would do fewer steps and look faster. Greedy makes both modes deterministic, so the guard can demand identical IDs. Both of your generators default to sampling (`greedy=False`), as Session 8 noted, so greedy has to be passed explicitly.
- **Same precision and same attention code.** Half precision, or a fused attention kernel, speeds up a model by itself. If only one mode had it, you'd be measuring that difference and calling it the cache's effect.
- **Last-position vocabulary head in both modes.** Without `last_logits_only=True`, the uncached path computes a vocabulary-sized output for all `P + k` positions at every step and throws all but one away. That inflates uncached time and makes the speedup look bigger than the cache deserves.
- **`eval()` + `inference_mode()`.** Dropout in train mode both costs time and breaks the cache (Session 8, Part 5). Without inference mode, autograd keeps a graph for every cached tensor, so memory and time grow with every token.
- **Timing boundary.** Tokenization, model load and decoding cost the same in both modes. Adding the same constant to both times pulls the ratio toward 1, so it hides the effect you want to measure. Prefill and cache allocation are real costs of the cached path, so leaving them out would flatter it.
- **Empty cache every request.** A leftover cache from the previous repeat would skip most of the prefill and give wrong outputs. That is the request-isolation bug Session 8 injected.
- **Numerator `N`, not `N + P`.** Prompt tokens were not generated. With `P = 128`, counting them would inflate throughput by 178 / 50 = 3.56× at `N = 50` but only 928 / 800 = 1.16× at `N = 800`. So it would also distort the trend across lengths.
- **Device and versions.** Without them, nobody (including you in Session 11) can tell whether a different number later means a regression or a different machine.

### Part 3 — Load everything from saved files with `load_artifacts` (35 min: Coding 30, Testing 5)

**Why:** The benchmark has to time the model that exists on disk, not whatever happens to be in a notebook's memory. A tokenizer that doesn't match the checkpoint never raises an error. The model still runs and the timings still look normal, but every ID means a different token. The fingerprint check turns that silent mismatch into an immediate error. `strict=True` does the same for weights: a renamed or missing key fails at load time instead of leaving a layer randomly initialized. Session 11 reuses this function unchanged in a fresh process and adds a tamper test that edits one merge and expects the fingerprint error. If the check isn't here, that test has nothing to catch.

**What to do:** Create `gpt/artifacts.py`:

```python
def load_artifacts(artifacts_dir: Path, device: str) -> tuple[BasicBPETokenizer, TransformerDecoder, GPTConfig]:
    ...
```

1. Load `tokenizer.json`, `model_config.json`, and `best_checkpoint.pt` (through `load_checkpoint`).
2. Check that the checkpoint's `tokenizer_fingerprint` equals `tokenizer.fingerprint()` and that the config's `vocab_size` equals the tokenizer's. Raise a clear error otherwise. *Rules out:* a model silently paired with the wrong tokenizer, or with a vocabulary of the wrong size.
3. Build the model from the config, load weights with `strict=True`, move it to the device, and call `.eval()`. *Rules out:* a partly loaded model, and a model left in train mode with dropout on.

Session 11 reuses this function unchanged for the fresh-process reproduction.

### Part 4 — Define the one timed boundary and what stays outside it (20 min: Coding 10, Deep thinking 10)

**Why:** If each mode had its own timing code, a small difference between them (one extra sync, one `print`) would show up in the speedup. One function used for both modes means the boundary is the same by construction. The rules below decide what this number includes. Session 10 assumes every one of them when it checks your evidence ("No hidden synchronization", "Equal head work").

**What to do:**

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

Rules for what stays **outside** this boundary, each with the problem it prevents:

- No printing, no `.item()` per token, no decoding, no file writes inside `generate_fn`. Each `.item()` forces a device synchronization on CUDA and adds hidden waiting to the timed path. Session 7's `trace` must be `None` here. *Prevents:* your `trace` branch in `generate_cached` calls `new_token.item()` at every step, so with tracing on, only the cached mode would pay a sync per token.
- Do not synchronize after each token. Per-token synchronization is a separate diagnostic (Part 8), not the headline measurement. *Prevents:* a sync after every token makes Python wait for the GPU before it can queue the next step. A real request doesn't wait like that, so the time would include waiting it doesn't have.
- Keep Python dispatch overhead inside the boundary: it is part of what this generator really costs. *Prevents:* a number that is cleaner but describes no real request. Session 10 finds that this fixed cost per call is where much of the cached time goes.
- No profiler attached. Profiling is a separate run (Session 10). *Prevents:* a profiler adds overhead to every operation. Both modes run the same operations in every forward call, but the cached mode does far less work per call, so the extra time distorts it more.

### Part 5 — Write `benchmarks/benchmark.py` (60 min, Coding)

**Why:** This script is what you rerun in Session 10 after any fix and in Session 11 for reproduction. So everything the contract demands has to be in the code, not in your memory of how you ran it. Each step guards against one specific way a benchmark misleads, and the order matters: cheap checks run first, so a mistake fails in seconds rather than after an hour of timing.

**What to do:**

1. `load_artifacts`, then encode the prompt once and move it to the device. Check `P ≤ 128`. *Why:* tokenization and the transfer stay outside every timed request, as the contract says.
2. **Capacity check first:** assert `P + 800 <= block_size` before running anything. *Why:* `validate_prompt_input` would also refuse an overflow, but only when the 800-token case starts, after the shorter cases have already run.
3. **Correctness guard:** with `N = 50`, assert that greedy cached and uncached return identical IDs. If they ever disagree, stop. Never benchmark a cache that Session 8's guarantees do not cover. *Why:* Session 8 proved parity on its own test settings. This checks it again with the exact model, prompt, device and dtype you are about to time. A fast cache that gives wrong answers is not a result.
4. **Warm-up:** for each mode and each `N`, run one untimed request. The first calls pay one-time costs (kernel selection, allocator growth, lazy initialization) that steady-state requests do not. *Why for each `N`:* the 800-token uncached request uses inputs up to `P + 799` long, sizes the 50-token warm-up never allocated.
5. **Measure:** at least 3 repeats per (mode, `N`), 5 if runtime allows. Alternate the order (uncached-cached, then cached-uncached, ...), so drift such as thermal throttling or background load does not systematically favor one mode. *Why:* if cached always ran second, a machine that slows as it heats up would always penalize the cached mode.
6. Append every measured request to `benchmarks/raw_times.csv` **as it completes**:

   ```text
   mode,new_tokens,repeat,elapsed_s,prompt_tokens,batch_size,dtype,checkpoint_id,tokenizer_id,device
   ```

   *Why:* if the run crashes near the end, the finished rows are already saved. Saving every raw row, not just averages, lets Part 7, Session 10 and Session 11 recompute any summary later.
7. Check each output has exactly `N` IDs, outside the timed region. *Why:* an off-by-one or early stop means the two modes did different amounts of work. Checking inside the timer would add a sync to the measurement.

### Part 6 — Dry-run at `N = 50` and choose the repeat count (25 min, Testing)

**Why:** A full run may take a long time, and a harness bug found at the end of it wastes all of that time. A dry run takes a minute or two and exercises everything except the long cases: loading, the guard, warm-up, timing, CSV writing. It also gives you two numbers you need before committing to the full run: how noisy your machine is, and how long the full run will take.

**What to do:** Run with `N = 50` only and 2 repeats. Check:

- The CSV rows look right, and `elapsed_s` is plausible. *Rules out:* wrong columns, missing metadata, or a timer that measures only queueing (a near-zero `elapsed_s` on GPU suggests a missing sync).
- Repeats agree within about 10–20%. If they vary much more, look for background load, a missing warm-up, or a missing synchronization. *Rules out:* reporting a median from repeats too noisy to trust.
- Extrapolate the uncached 800-token time from your prediction 2 and the 50- and 200-token timings, then decide 3 vs 5 repeats. *Rules out:* starting a run you can't finish, or settling for 3 repeats when 5 would have fit.

Sitting checkpoint: Sitting 1 ends here.

---

#### Sitting 2 (Parts 7–9): collect the evidence and explain it (115 min)

### Part 7 — Run all six cases and build the table from the CSV (60 min: Testing 30, Coding 30)

**Why:** This is the number the month's target is judged on. Two choices here keep it honest. The **median** ignores one slow outlier (a background job, one throttled run), while a mean would be pulled toward it. And building the table **only** from `raw_times.csv` means anyone can rerun `make_table.py` and get the same table. That is an exit criterion, and it is exactly what Session 11's reproduction steps run (`python benchmarks/benchmark.py`, then `python benchmarks/make_table.py`).

**What to do:**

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

Fill it with **only your measurements**. This is a worksheet. Do not replace any cell with an estimated or "typical" value. Session 10 reports honestly whether the 3× target was met, and that judgement is worthless if any cell was filled with a guess.

Call the result **generation throughput including prefill**. It is not isolated decode throughput: the denominator contains one prefill plus `N - 1` decodes. At `N = 50` the prefill is a much larger share of the total than at `N = 800`, which is one reason the throughput figures differ across lengths.

### Part 8 — Recommended diagnostic: time per step vs cache length (40 min: Coding 25, Testing 15)

**Why:** The headline table gives one total per request, so you can't see where inside the request the time goes. Session 10 Part 2 needs exactly that ("run it now if you skipped it"). Without these curves it can only compare your speedup with a work count, and for a small model the work-count ratio is usually far larger than the measured speedup. This run deliberately breaks Part 4's "no per-token sync" rule, which is why it stays separate from the headline numbers. Syncing every step is the only way to charge each step its own time, but it changes the totals.

**What to do:** This is a separate run, not part of the headline table. For cached and uncached generation of 800 tokens, record the time of **each step** (synchronize before and after each step here, deliberately). Save it to `benchmarks/per_step.csv` with columns `mode, step, input_len, cache_len, elapsed_s`, and plot elapsed time against step.

Session 10's analysis depends on the shape of these two curves. One grows with the prefix and the other stays almost flat, and the flat curve's height tells you the fixed cost per call.

### Part 9 — Explain from memory (15 min, Deep thinking)

**Why:** Passing the dry run shows the harness works. Explaining it from memory shows you understand why each rule exists. Session 10 needs that understanding to decide whether a surprising number is a measurement fault or a real cost. Session 11's defense asks for these reasons without notes.

**What to do:** Answer without notes:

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

The table says *how much* faster the cache is at each length. It doesn't say *why* you got that number rather than a bigger or smaller one. Session 10 counts the work each generator does, compares that count with your measured speedup, finds where the remaining time goes, and reports honestly whether the original 3× target at 800 tokens was met.
