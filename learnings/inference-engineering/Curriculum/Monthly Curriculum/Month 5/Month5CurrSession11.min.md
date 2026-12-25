[← Full version](<Month5CurrSession11.md>) · [← Session 10](<Month5CurrSession10.min.md>) · [Month 5 overview](<../Month5.md>)

# Session 11 (min): lock the tokenizer, then revise the month

**3 hours. One small piece of code, then closed-book revision of all of Month 5.**

You have already run the tests, the parity checks and the benchmarks many times, so this session repeats none of that. It does two things:

1. **Fingerprint check:** the one piece of Project B1 that was planned but never connected.
2. **Full revision:** rebuild the month from first principles, without notes.

| Block | What | Minutes |
|---|---|---:|
| 1 | Fingerprint check (code) | 45 |
| 2 | Revise: bytes and BPE | 20 |
| 3 | Revise: the BPE GPT and its loss | 15 |
| 4 | Revise: the KV cache | 35 |
| 5 | Write attention from memory | 20 |
| 6 | Revise: performance | 25 |
| 7 | Tell the whole story, score yourself, close | 20 |
| | **Total** | **180** |

To split it over two days, stop after Block 3 (80 min) and do Blocks 4–7 the next day (100 min).

**How to revise (Blocks 2, 3, 4, 6):** close your notes. Answer each question out loud, *then* open the answer. Mark it **clear**, **partial** or **missed**. Don't stop to restudy a miss. Write its number down and move on; Block 7 deals with it.

---

## Block 1: the fingerprint check (45 min)

**Idea:** a checkpoint only makes sense with the exact tokenizer it was trained on. Row 300 of the embedding table was trained to mean *one particular* byte sequence. With a different tokenizer, ID 300 means something else, and nothing crashes. A **fingerprint** is a short hash of the tokenizer. You store it inside the checkpoint and compare it on every load.

### 1a. Predict (5 min)

**Q1.** Take `bpe.json` and swap the pairs of the first two merges, so `(116,104)` becomes 256 and `(101,32)` becomes 257. Encode a sentence with this tokenizer, then decode it with the same one. Do you get the sentence back? Would a round-trip test catch the swap? Would a `vocab_size` check?

<details><summary>Answer</summary>

You get the sentence back, and neither check catches it. Encode and decode use the same wrong table, so they agree with each other. `vocab_size` is still 512.

What breaks is the agreement with the **model**. For `"First Citizen: the king"`, your real tokenizer gives 11 IDs and the swapped one gives 13. Decoding the *real* IDs with the swapped table gives `First Citizen: e thking`.
</details>

**Q2.** Read [artifacts.py](../../../Month%205/gpt/artifacts.py) and [checkpoint.py](../../../Month%205/gpt/checkpoint.py). If you call `load_artifacts` with the swapped file today, what happens?

<details><summary>Answer</summary>

It loads without complaint. Three things are missing:

1. `BasicBPETokenizer` has no `fingerprint()` method.
2. `save_checkpoint` has the `"tokenizer_fingerprint"` line commented out, so `best_checkpoint.pt` doesn't have the key.
3. `load_artifacts` never passes `expected_fingerprint`, so the comparison in `load_checkpoint` is skipped.
</details>

**Q3.** `bpe.json` already stores `training_text_hash`. Why can't that be the fingerprint?

<details><summary>Answer</summary>

It answers a different question: *which text was this trained on?* The fingerprint must answer: *will this tokenizer produce exactly these IDs?* The same text with another `vocab_size` or tie rule gives different merges but the same text hash. And in Q1's swapped file, the text hash hasn't changed at all.
</details>

### 1b. Build it (30 min)

**Step 1: add `fingerprint()` to `BasicBPETokenizer`** (10 min). Decide what goes into the hash before you write it. It must change if any merge or the merge *order* changes. It must not change if someone only re-indents the JSON file.

<details><summary>Hint</summary>

- Hash the merges in memory, not the bytes of the file.
- `self.merges` has tuple keys, which JSON can't use as keys. `save` already builds a form that works.
- `json.dumps` needs fixed `separators`, so the same merges always give the same string.
- Which other field changes how the merges are interpreted? Session 3 included `format`.
</details>

**Step 2: stamp the existing checkpoint, without retraining** (10 min). Before you write "this model was trained with this tokenizer" into a file, get evidence that it's true. What on disk could prove it?

<details><summary>Hint</summary>

`train.py` never encoded text. It loaded `train_tokens.pkl` and `test_tokens.pkl`. If today's `bpe.json` encodes the validation text to exactly the IDs in `test_tokens.pkl`, you have your evidence. This takes about 3 seconds.
</details>

Then write a small one-off script that loads the checkpoint, adds the key and saves it.

> **Careful:** `best_checkpoint.pt` isn't in git, and it's the only copy in `artifacts/`. Save to a **new** filename, load that file back, check it, and only then replace the original.

**Step 3: connect the check** (10 min).
- `load_artifacts` passes the loaded tokenizer's fingerprint to `load_checkpoint`.
- `save_checkpoint` takes the fingerprint and stores it. `train.py` calls it in two places.
- An old checkpoint without the key currently gives a bare `KeyError`. What should it say instead? Should it ever load silently?

### 1c. Watch it refuse (10 min)

A check you've never seen fail isn't evidence yet. Create `test/test_fingerprint.py`:

- [ ] The untouched artifacts load. *(Without this, a check that always raises would pass the next test.)*
- [ ] With two merges swapped in a **copy** of `bpe.json`, `load_artifacts` raises the "different tokenizer" error.
- [ ] Changing only `training_text_hash` leaves the fingerprint the same.

<details><summary>Hint</summary>

`load_artifacts` takes a folder, so build one in `tmp_path`. The checkpoint is 137 MB, so symlink it instead of copying it. Use `pytest.raises(ValueError, match=...)`, so an unrelated error can't pass the test.
</details>

Finish with one `python -m pytest test -q`. It takes about 3 seconds and had 267 passing tests before this change.

**Two traps in `tokenizer.py`:**
- The last block says `if __name__ == "main"`, so it never runs. Don't just correct it to `"__main__"`: running the file would then retrain and overwrite your frozen `bpe.json`. Remove the training and save calls first.
- The lines above it write `./test.json` every time anything imports the tokenizer. They're leftovers and safe to delete.

---

## Block 2: bytes and BPE (20 min)

**1.** Why start from 256 bytes and not from characters? *(S1)*

<details><summary>Answer</summary>

Every text in every language is already a sequence of bytes, and there are only 256 of them. So there is never an unknown token. A character vocabulary fails on any character it hasn't seen.
</details>

**2.** Your tokenizer never saw Tamil. It round-trips `வணக்கம்` perfectly, at 21 bytes = 21 tokens. Does that mean your model can write Tamil? *(S1)*

<details><summary>Answer</summary>

No. Representing text and modelling it are different things. The byte tokens exist, but the model had no training examples of them, so their embeddings and predictions are close to untrained. 1.00 byte/token also tells you no merge applied: the tokenizer learned nothing about Tamil either.
</details>

**3.** Training picks the **most frequent** pair. Encoding picks the **earliest-learned** pair. Why can't encoding also use frequency? *(S3)*

<details><summary>Answer</summary>

Later merges are built from the results of earlier ones, so replaying them in learned order gives the same segmentation the model was trained on. Frequencies in a new input are different, so the same word could be split differently depending on the text around it. Rank makes the choice depend on the frozen table, not on the counts in the input.
</details>

**4.** Why join all the token bytes *before* UTF-8 decoding, and not decode each token alone? *(S1, S3)*

<details><summary>Answer</summary>

A token can hold part of a character. One Tamil letter is 3 bytes, which here is 3 separate tokens, and none of them is valid UTF-8 alone. Decoding each one gives `�`; joining first gives the letter.
</details>

**5.** How is tokenizer training different from GPT training? *(S2, S5)*

<details><summary>Answer</summary>

Tokenizer training is counting: no weights, no loss, no gradients. It gives an ordered merge table and is deterministic once the tie rule is fixed. GPT training is gradient descent on next-token loss, and it needs the tokenizer frozen first, because the IDs are both its inputs and its targets.
</details>

**6.** The plan said to learn merges from the **training split only**. Look at what is passed to `tokenizer.train(...)` in `tokenizer.py`. Did you follow the plan, and does it matter? *(S2)*

<details><summary>Answer</summary>

No. The `training_text_hash` in `bpe.json` matches the hash of the **full** text, not the 90% training split. So the validation text influenced which merges were chosen. That is **validation leakage**.

The effect is probably small: it's 256 very common pairs, and the GPT itself never trained on validation tokens. But 3.1176 isn't a perfectly clean held-out number, and you should say so when you quote it. Don't fix it now. A new tokenizer would need a new model, which is exactly what your fingerprint now enforces.
</details>

---

## Block 3: the BPE GPT and its loss (15 min)

**7.** Which weights depend on `vocab_size`, and which on `block_size`? *(S0, S4)*

<details><summary>Answer</summary>

- `vocab_size` (512): the token embedding (512 × 384) and the output head (384 × 512, plus 512 biases).
- `block_size` (1024): the position embedding (1024 × 384). The causal mask does too, but it's a buffer, not a weight.

Everything else depends only on `C` and the number of layers. That's why the attention and FFN weights are most of the 11,425,280.
</details>

**8.** What should the loss be before any training, and why? *(S4)*

<details><summary>Answer</summary>

About `ln(512) = 6.24`: an untrained model spreads probability roughly evenly over 512 tokens. You measured 6.41 on validation, which is close. A much higher value means a bad initialization. A much lower one means the targets are leaking into the input.
</details>

**9.** Your best validation loss is 3.1176. Month 4 reached about 1.43. Is this model twice as bad? *(S5)*

<details><summary>Answer</summary>

You can't compare them directly: one is nats per **BPE token**, the other nats per **character**. A BPE token covers about 1.96 characters, so it's a harder prediction that covers more text. Converted: `3.1176 / 1.96 ≈ 1.59 nats/char`.

So it isn't twice as bad, but it's still somewhat **worse** than Month 4's 1.43. The two validation protocols differ, so treat this as approximate.
</details>

**10.** Validation was best at step 1000 and then rose to over 6, while training loss kept falling. What happened, and why so early? *(S5)*

<details><summary>Answer</summary>

Overfitting. Each step uses 32 × 1024 = 32,768 tokens and the training split has 511,316, so one pass takes about 16 steps. By step 1000 the model had seen the data about **64 times**. An 11M-parameter model can memorize half a million tokens. The fix is more data or a smaller model, not more steps. Saving the *best* checkpoint and not the last one is what rescued the run.
</details>

---

## Block 4: the KV cache (35 min)

This is the heart of the month. Take the most time here.

**11.** Start from nothing: why is it safe to reuse old K and V? Give the full argument, including layer 2 and above. *(S6)*

<details><summary>Answer</summary>

1. `k_j` and `v_j` are projections of position `j`'s own input to that layer.
2. In layer 1, that input is the embedding of token `j`, so it depends only on token `j`.
3. The causal mask lets position `j` read only positions `≤ j`. LayerNorm, the FFN and the residual work on each position separately. So each layer's output at `j` depends only on tokens `0..j`.
4. By induction this holds for every layer. A new token `j+1` can't change any stored K or V.

It also needs determinism, so dropout must be off: `model.eval()`.
</details>

**12.** Why cache K and V but not Q? *(S6)*

<details><summary>Answer</summary>

An old query `q_j` was used only to compute row `j`'s output, and that's finished. The new token brings its own query and compares it with **all** keys, then mixes **all** values. Old K and V are read again at every step; old Q never is.
</details>

**13.** Why does each layer need its own cache? *(S6)*

<details><summary>Answer</summary>

Layer 2's keys come from layer 1's *output*, using different weights, so they are different tensors. If you cached only layer 1, you'd have to rerun layer 1 over the whole prefix to rebuild layer 2's keys.
</details>

**14.** `P = 3` tokens are cached and 2 new tokens arrive. Draw the mask on paper. Then draw what the wrong slice `mask[:2, :5]` gives. *(S6)*

<details><summary>Answer</summary>

```text
correct  mask[3:5, :5]        wrong  mask[:2, :5]
1 1 1 1 0                     1 0 0 0 0
1 1 1 1 1                     1 1 0 0 0
```

Both have shape 2 × 5, so nothing crashes. The rule is: new query `i` sits at position `P + i` and sees every key `j ≤ P + i`.
</details>

**15.** For a one-token decode, your code passes no mask at all to SDPA. Why is that right, and why would `is_causal=True` be wrong? *(S6)*

<details><summary>Answer</summary>

The newest token may see every key, so its row is all ones and there's nothing to hide. `is_causal=True` aligns the triangle to the top left, so the single row becomes `1 0 0 0 …` and the new token would see only the first key. That's the wrong slice from question 14 again.
</details>

**16.** Prefill 5 tokens, then generate 50. How many forward calls, what input shapes, which position does the first decode use, and how long is the final cache? *(S7)*

<details><summary>Answer</summary>

- 50 calls: 1 prefill of `[1, 5]`, then 49 decodes of `[1, 1]`.
- Prefill uses positions 0–4, so the first decode uses position **5**.
- The final cache length is `P + N − 1 = 54`. The last token is returned but never fed back, so its K and V are never computed.
</details>

**17.** Positions restart at 0 on every call. What does the output look like, and why does the **prefill parity** test still pass? *(S7, S8)*

<details><summary>Answer</summary>

There's no error and the text can look plausible, but every decoded token gets position 0's embedding, so the logits are wrong. Prefill parity passes because prefill really does start at 0, so the bug has no effect there. You need a test with `P ≥ 1` already cached: stepwise parity, or `test_position_offset_regression`.
</details>

**18.** Cached and uncached text match. Why isn't that enough? Give one reason about correctness and one about work. *(S7, S8)*

<details><summary>Answer</summary>

- **Correctness:** different logits can still have the same argmax. Compare logits at every step, on the same fixed tokens.
- **Work:** a generator that clears the cache and refeeds everything each step gives identical output and saves nothing. Only the trace (input lengths 5, 1, 1, 1, …) shows this.
</details>

**19.** The context is full. Why not just drop the oldest K and V and carry on, as Month 4 did by cropping? *(S0)*

<details><summary>Answer</summary>

Month 4 cropped the *tokens* and recomputed everything, so the kept tokens got new positions starting from 0. Your cached K and V still contain the **old** position embeddings, and in deeper layers they also contain information from the dropped tokens. So the two computations give different results. That's why Month 5 raises an error on overflow.
</details>

---

## Block 5: attention from memory (20 min)

**Task (10 min, timer on):** no notes, no old code, no AI. In `scripts/attention_from_memory.py`, write an **uncached** causal multi-head self-attention class called `MyAttention(config)`. Leave out dropout and don't use SDPA. Name the layers `Wq`, `Wk`, `Wv`, `c_proj`, without bias, so the check below can copy your real weights in.

**Check (5 min):** paste this under your class and run `python -m scripts.attention_from_memory` from the `Month 5` folder.

```python
import torch
from gpt.config import GPTConfig
from gpt.model import CausalSelfAttention

cfg = GPTConfig(vocab_size=37, block_size=32, n_embd=24, n_head=3, n_layer=1,
                dtype=torch.float32, dropout=0.0)
torch.manual_seed(0)
ref, mine = CausalSelfAttention(cfg).eval(), MyAttention(cfg).eval()
result = mine.load_state_dict(ref.state_dict(), strict=False)
assert not result.unexpected_keys, result
x = torch.randn(2, 10, 24)
assert torch.allclose(mine(x), ref(x), atol=1e-5), "same shape, wrong values"
print("matches")
```

**Q (5 min):** without writing it, say what you'd change to add a KV cache. There are four changes.

<details><summary>Answer</summary>

1. Read `P` from the stored K's length (0 if nothing is stored).
2. Join the old K and V to the new ones along the **time** axis (`dim=2`).
3. Store the joined K and V back under this `layer_id`.
4. Slice the mask as `[P:P+T, :P+T]`.

Q, the scaling, softmax and the head merge stay the same. Position offsets are handled in the embedding, not here.
</details>

If the check fails, name the missing *concept* (the scale `√D`, the softmax axis, transposing before the merge), not the typo. Write down your time and your mistakes. On 2026-11-19 you made one mistake and had to look at the old file.

---

## Block 6: performance (25 min)

**20.** Compare prefill and decode: input, work, and what limits each. *(S7, S10)*

<details><summary>Answer</summary>

| | Prefill | Decode |
|---|---|---|
| Input | `[1, P]`, once | `[1, 1]`, `N − 1` times |
| Work | matrix × matrix | matrix × vector, plus reading all stored K/V |
| Limit on a large model | compute | memory bandwidth |

On your small model, fixed per-call overhead hides much of this difference.
</details>

**21.** For `P = 5`, `N = 800`, work out the token-forwards for both generators. Why did a 402× work saving give only 6.47×? *(S10)*

<details><summary>Answer</summary>

Uncached: `NP + N(N−1)/2 = 4,000 + 319,600 = 323,600`. Cached: `P + N − 1 = 804`. The ratio is 402×.

Time isn't proportional to arithmetic. Every call pays a fixed cost of about 1 ms on your Mac CPU, whether it handles 1 token or 800. The cache removes arithmetic, not that floor.
</details>

**22.** Why does the speedup grow from 2.70× to 3.42× to 6.47× as N grows? *(S10)*

<details><summary>Answer</summary>

Average uncached time per token rises from 2.76 to 8.89 ms, because the prefix keeps getting longer. Cached time rises only from 1.02 to 1.37 ms, because it stays near the floor. The top of the ratio grows and the bottom hardly moves.
</details>

**23.** On CUDA the cache was slightly *slower*: 0.93×. Explain it, and give the one measurement that proves your explanation. *(S10)*

<details><summary>Answer</summary>

The small model leaves the GPU mostly idle, so the time goes to the CPU launching many small kernels. The run is **overhead-bound**. The cache removes arithmetic, which was almost free here, and adds 12 `cat` launches per step.

The proof: uncached time per token is **flat**, 3.17 ms at N = 50 and 3.19 ms at N = 800. If arithmetic mattered, it would have risen.
</details>

**24.** So is 3× something a KV cache guarantees? When would CUDA start to benefit? *(S9, S10)*

<details><summary>Answer</summary>

No. The cache guarantees less *work*. How much *time* that saves depends on what limits the machine. You met 3× at N = 800 on Mac CPU (6.47×), MPS (3.65×) and Colab CPU (7.16×), and missed it on CUDA. CUDA would benefit once recomputing the prefix costs real GPU time: a bigger model, a longer context or a larger batch.
</details>

**25.** Write the KV memory formula and use it for your longest run. At what batch size is the cache bigger than the model? *(S10)*

<details><summary>Answer</summary>

`2 · L · B · T · C · bytes = 2 · 6 · 1 · 804 · 384 · 4 ≈ 14.8 MB`. The weights are 45.7 MB, so the cache is bigger from **B = 4**. It grows with batch × context, which is why real servers often run out of cache memory first.
</details>

**26.** Where did the quadratic cost go? Would a preallocated buffer fix the CUDA result? *(S10)*

<details><summary>Answer</summary>

It moved into copying: `torch.cat` copies the whole old cache at every step. Copying is far cheaper than recomputing, so it only adds a slow rise to the cached curve.

A buffer wouldn't fix CUDA. It removes copied *bytes*, but each step still launches 12 writes, and launches are the limit there.
</details>

**27.** What exactly is inside your tokens/second, and why sync the GPU before starting *and* before stopping the clock? *(S9)*

<details><summary>Answer</summary>

New tokens ÷ time for the whole generation call, **including prefill** and cache allocation. Tokenizing, model loading and text decoding are left out.

GPU calls return before the work is done. Without a sync at the end, you time only the queueing. Without one at the start, you also pay for work left over from earlier.
</details>

---

## Block 7: tell the whole story and close (20 min)

**1. One page, no notes (10 min).** Follow the word `king` through everything you built, from raw text to the next generated token, with the cache on. Your story must include: bytes, merge rank, token ID, embedding and position, Q/K/V, causal mask, cache, logits, token selection, and the next decode step. Wherever you get stuck is your real gap.

**2. Score (5 min).** Count your answers to the 27 questions:

| Block | Clear | Partial | Missed |
|---|---:|---:|---:|
| 2: BPE (1–6) | | | |
| 3: GPT and loss (7–10) | | | |
| 4: KV cache (11–19) | | | |
| 6: performance (20–27) | | | |

**Target: 22 of 27 clear, with no misses in Block 4.** The `(S…)` tag on each partial or missed question tells you which session to reread. If you miss the target, reread only those and retry only those questions on another day.

**3. Close (5 min).** In your daily log, write your score, your attention time and **one** open question for Month 6. Then commit and run `git tag month5-final`.

---

## If you run short

Cut in this order: question 27, question 15, then the check in Block 5. Don't cut Block 1c or questions 11–14.

## Left out on purpose

This version skips the full version's benchmark rerun, saved 200-token sample, README and report. `samples/` is still empty, so those items stay **unchecked** in the Month 5 overview. Two numeric results are also misses, and should be recorded that way: validation loss (3.1176 against a bar of 1.6 nats/token) and the CUDA speedup (0.93× against 3×).

## Done when

- [ ] `load_artifacts` accepts your real tokenizer and **refuses** one with two merges swapped.
- [ ] `best_checkpoint.pt` carries the fingerprint, and you checked the evidence before stamping it.
- [ ] All tests pass in one run.
- [ ] All 27 questions are marked, and the weak ones are listed with their session.
- [ ] Attention from memory matches your real module, with the time recorded.
- [ ] You can tell the `king` story without stopping.
