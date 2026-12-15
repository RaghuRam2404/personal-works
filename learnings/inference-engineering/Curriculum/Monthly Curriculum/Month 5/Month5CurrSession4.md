[← Month 5 overview](<../Month5.md>) · [← Session 3](<Month5CurrSession3.md>) · [Session 5 →](<Month5CurrSession5.md>)

## Session 4 — Connect BPE to GPT

### What you should have working at the end

- Training and validation token tensors produced by the frozen tokenizer, with a full-corpus round-trip check.
- The Month 4 `TransformerDecoder` instantiated with the tokenizer's **actual** vocabulary and `block_size = 1024`, initialized from scratch, with its parameter count checked against your Session 0 formula.
- A `last_logits_only=True` option on `forward`.
- Training sanity checks: initial loss near `ln V`, finite gradients for every parameter, a tiny-batch overfit, and a measured memory and time cost for one full-size step.
- `gpt/generate.py` with `select_next` and `generate_uncached`: full-prefix recomputation, no cropping, an explicit capacity check, and exactly `N` new tokens returned.
- `artifacts/model_config.json` linking the model configuration to the tokenizer fingerprint and the data split.

Budget: 3–4 hours. Checkpoint: stop after Part 6 (model built and sanity-checked), if you split the session.

### What carries over and what is new

| From Month 4 / earlier sessions | New in this session |
|---|---|
| `TransformerDecoder` with `V = 65`, `block_size = 256` (moved in Session 0) | Same classes with `V` from `tokenizer.json` and `block_size = 1024` |
| `encode_and_split` on characters | Encode the two raw-text regions from `split_text` separately |
| `get_batch(data, B, T)` with the shift `y = x` moved one step forward | Reused unchanged at `T = 1024` |
| `forward(idx)` returns `[B, T, V]` logits | `forward(idx, *, last_logits_only=False)`; with the flag set, returns `[B, 1, V]` |
| `generateTokens`: crop to last 256, sample, `torch.cat` each step | `generate_uncached`: no crop, capacity check, preallocated buffer, returns only new IDs |

Nothing in the attention, feed-forward, LayerNorm, or residual mathematics changes in this session.

### Before coding: predict

In `notes/session-04.md`:

1. Can a character-model checkpoint interpret BPE IDs correctly? Which weights would be meaningless?
2. If you enlarge the positional table from 256 to 1024 rows, are the new rows automatically trained?
3. Why should tokenizer changes happen before the final model training run, not after?
4. What should the loss be at initialization, before any training step, for `V = 512`?

### Part 1 — Watch the vocabulary-size chapter, then reread the reference narrowly

Watch the one tokenizer-lecture chapter Session 3 skipped: [01:43:27 → 01:48:11, "how to set vocabulary size? revisiting gpt.py"](https://www.youtube.com/watch?v=zduSFxRajkE&t=6207s) (about 5 minutes). He goes back to the GPT lecture's model and shows that `vocab_size` appears in exactly two places, the token embedding table and the final `lm_head` linear layer. He then explains the trade-off: a larger vocabulary compresses text so the context holds more of it, but it grows those two layers, makes each token's row rarer and less trained, and squeezes more meaning into each forward step. Write down how his trade-offs apply to your 512 against your Month 4 model's 65.

Then open the lecture's [`gpt.py`](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) for 15 minutes, only to locate three things: where the position table is sized, where `vocab_size` enters (the embedding and the head), and the `idx[:, -block_size:]` crop in `generate`. Your Session 0 Part 5 record says your Month 4 code has the same three couplings. You are not rebuilding the model from this file.

### Part 2 — Encode the splits

Add to `gpt/data.py`:

```python
def encode_splits(tokenizer, train_text: str, val_text: str) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

1. Encode `train_text` and `val_text` **separately** with the frozen tokenizer and convert each to a 1-D `torch.long` tensor. Encoding them separately means no token spans the split boundary.
2. Check `tokenizer.decode(train_ids.tolist()) == train_text`, and the same for validation. This round-trips about one million bytes, a stronger test than any unit test.
3. Naive encoding of the full training region takes about as long as tokenizer training. Cache the results to `artifacts/train_ids.pt` and `artifacts/val_ids.pt` together with the tokenizer fingerprint, and reload them only when the fingerprint matches.
4. Record both token counts in your notes. If you already measured them in Session 3, Part 9, they must agree.

### Part 3 — Batches at T = 1024

Reuse `get_batch` from Month 4 unchanged. The shift contract is still `x = ids[i : i+T]`, `y = ids[i+1 : i+T+1]`.

1. Check that `len(val_ids) > 1024 + 1`, so validation windows of full length exist.
2. Rerun your Month 4 shift test at `T = 1024` on a synthetic stream of unique integers.
3. With `T = 1024`, every training window covers positions 0–1023, so **every row of the position table receives gradient in every batch**. Write down why this answers prediction question 2 for training, and why it would **not** hold if you trained with `T = 256` and only enlarged the table.

### Part 4 — Build the BPE model

1. `config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=1024, n_embd=384, n_head=6, n_layer=6, dropout=0.2)`. The vocabulary size comes from the loaded tokenizer, never from a literal 512.
2. Assert that embedding rows, output-head rows, and `tokenizer.vocab_size` are all equal, and that `max(train_ids) < vocab_size`.
3. Initialize **from scratch**. Do not load the Month 4 checkpoint into this model. Its token rows meant characters, so a partial load is not a valid continuation. Any transfer experiment is outside the required path.
4. Count the parameters and compare with your Session 0 formula at the actual `V`. A mismatch means either the formula or your understanding of a module is wrong. Find which.

### Part 5 — `last_logits_only`

During generation only the last position's logits are needed. Projecting all `S` positions through a `[C, V]` head is wasted work, and that waste would be charged only to the uncached generator. Change `TransformerDecoder.forward`:

```python
def forward(self, idx, *, last_logits_only: bool = False):
    # embedding -> blocks -> (optionally keep only the last position) -> LastLinear
```

Slice to `x[:, -1:, :]` **before** `LastLinear`. Its LayerNorm normalizes each token independently, so slicing before or after it gives the same result. Write a test: `model(idx, last_logits_only=True)` equals `model(idx)[:, -1:, :]`, in eval mode, within tolerance.

The keyword-only `*` is deliberate. Session 7 adds `kv_cache=` to this same signature.

### Part 6 — Training sanity checks

On the chosen device:

1. **Initial loss.** On one random batch, before any step, the loss should be close to `ln(vocab_size)`, about 6.24 for 512. If it is far higher, the initial logits are too confident, which is Month 4 Session 2's lesson.
2. **Finite gradients.** After one backward pass, every parameter has a finite, non-`None` gradient. Reuse the Month 4 Session 15 check.
3. **Tiny-batch overfit.** Fix one batch (`B=2`, `T=64` for speed) and train on it for a few hundred steps. The loss must fall far below its starting value.
4. **Full-size cost.** Run one training step at `B=4, T=1024`. Record time per step and peak memory (`torch.cuda.max_memory_allocated()` on CUDA). Before running it, estimate attention-matrix memory per layer as `B·H·T²·4` bytes per `[B, H, T, T]` tensor. Count how many such tensors your forward method creates (`scores`, `scaled_scores`, `masked_scores`, `weights`, and the dropout output), and compare the estimate with the measurement.

If `B=4` does not fit, try 2, then 1. Session 5 uses these measurements to choose a batch size and estimate total training time.

Sitting checkpoint.

### Part 7 — A shared token-selection function

Both generators must choose tokens in exactly the same way, so put the choice in one function in `gpt/generate.py`:

```python
def select_next(logits: torch.Tensor, *, greedy: bool, temperature: float = 1.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [V] for one position. Returns a 0-d long tensor."""
```

- `greedy=True` returns `argmax`.
- Otherwise divide by `temperature`, apply softmax, and call `torch.multinomial(probs, 1, generator=generator)`.
- Reject `temperature <= 0` when not greedy.

Passing an explicit `torch.Generator` makes sampled runs reproducible without depending on the global seed.

### Part 8 — `generate_uncached`

```python
def generate_uncached(model, prompt_ids: torch.Tensor, max_new_tokens: int, *,
                      greedy: bool = True, temperature: float = 1.0,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """prompt_ids: 1-D long tensor [P] on the model's device. Returns [N] new IDs only."""
```

Contract, in this order:

1. `prompt_ids` must be 1-D. `P == 0` raises `ValueError("empty prompt")`. Do not invent a beginning-of-sequence token the model was never trained on.
2. `max_new_tokens >= 1`.
3. **Capacity check before any forward pass:** `P + N <= block_size`, otherwise raise `ValueError`. (The last forward pass sees only `P + N - 1` tokens, so this is slightly conservative. It keeps the public rule simple, and Session 7 uses the same rule.)
4. Assert `not model.training`. Switching modes is the caller's job, and Session 8 explains why the generator should not silently call `model.eval()` for you.
5. Inside `torch.inference_mode()`:
   - Preallocate `seq = torch.empty(P + N, dtype=torch.long, device=...)` and set `seq[:P] = prompt_ids`.
   - For `i` in `range(N)`: `logits = model(seq[None, :P + i], last_logits_only=True)[0, -1]`, then `seq[P + i] = select_next(logits, ...)`.
6. Return `seq[P:]`, exactly `N` IDs.

Compare with Month 4's `generateTokens` and write down every difference: no crop, a preallocated buffer instead of `torch.cat`, projection of only the last position, an explicit capacity error, and only new IDs returned. Each difference keeps the baseline from doing extra work **beyond recomputing the prefix**, which is the one redundancy the cache will remove.

### Part 9 — Generator tests

Create `tests/test_generate.py` using a tiny randomly initialized model (for example `V=37, block_size=16, n_embd=24, n_head=3, n_layer=2`), in eval mode:

- Returns exactly `N` IDs for `N = 1` and `N = 5`, all `< vocab_size`.
- `P + N == block_size` works. `P + N == block_size + 1` raises `ValueError` before any forward pass (count calls with a forward hook, or use a model whose forward method raises).
- An empty prompt raises `ValueError`.
- Greedy generation is deterministic across two calls.
- Sampled generation with two `torch.Generator`s seeded the same way returns identical IDs.
- Calling the function on a model in training mode fails the assertion.

### Part 10 — Save the model configuration

Write `artifacts/model_config.json` containing the `GPTConfig` fields (store the dtype as a string), `tokenizer_fingerprint`, the train/validation split description, both token counts, and the parameter count. Session 5 stores the same metadata inside every checkpoint. Session 11 refuses to load a checkpoint whose fingerprint does not match the tokenizer.

Run a smoke test: the untrained model plus `generate_uncached` on a short prompt for 20 tokens, decoded with `errors="replace"`. The text will be garbage. The point is that the pipeline runs end to end.

### Part 11 — Explain

Answer without notes:

- Which weights are invalidated by changing the meaning of token IDs, and which are only *probably* poor rather than invalid?
- Why is "position table capacity 1024" different from "trained successfully on 1024-token windows"?
- Does full-prefix recomputation need to compute vocabulary logits for every old position during generation? What does it still need to recompute?

### Deliverable

- `gpt/data.py: encode_splits`, plus the cached ID tensors.
- The BPE `TransformerDecoder` with a checked parameter count.
- `last_logits_only` and its test.
- Training sanity results, including full-size step time and memory.
- `gpt/generate.py: select_next, generate_uncached` and `tests/test_generate.py`.
- `artifacts/model_config.json`.

### Exit criteria

- [ ] Inputs, targets, embeddings, and the output head agree on vocabulary size.
- [ ] Training sanity checks pass.
- [ ] Context overflow raises an explicit error.
- [ ] The uncached baseline is correct and does no extra work beyond recomputing the prefix.

### Bridge to Session 5

You have a correct, untrained BPE model and a fair uncached generator. Session 5 trains the model once, with a fixed validation protocol and an honest stopping rule. That run will take hours, so Session 5 starts it in the background and Session 6 begins the cache work on a tiny model while it runs.
