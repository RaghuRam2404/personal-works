[← Month 5 overview](<../Month5.md>) · [← Session 4](<Month5CurrSession4.md>) · [Session 6 →](<Month5CurrSession6.md>)

## Session 5 — Train and evaluate

### The story of this session

At the end of Session 4 you have a GPT that runs on BPE tokens, but it knows nothing yet. Its loss sits near `ln V`, which means it guesses the next token as if every token in the vocabulary were equally likely. This session turns that untrained model into a trained one, and makes sure you can prove how good it is.

**First, you decide how to measure it.** Before you train anything, you fix the exam. The loss is *nats per token*: on average, how surprised the model is by each correct next token. It is measured in BPE tokens, so it can't be compared directly with Month 4's nats per character. You cut the validation text into a fixed set of windows and score every checkpoint on exactly those windows, adding up the NLL and dividing once. Month 4's `estimate_loss` drew random batches and averaged their means. That was fine for a rough look, but it can't tell a real improvement from an easier draw.

**Then you train with a declared stopping rule.** You build `train.py` from the Run 4.2 recipe that already worked, with the learning rate adjusted for the wider model. It evaluates every 250 steps, writes every evaluation to a CSV, and saves a *best* and a *latest* checkpoint. Each checkpoint carries the config and the tokenizer fingerprint, so it can never be loaded with the wrong tokenizer. You write down when training stops (plateau, overfitting, or budget exhausted) *before* it starts, so you can't move the goalposts afterwards. A short pilot run tells you how long the full run will take. You launch it and move on to Session 6 while it trains.

**Finally, you look at what you got, honestly.** When the run ends, you plot the curves, name the stopping status, and check that the model beats two baselines: random guessing (`ln V`) and a unigram model that knows only token frequencies. Beating the unigram baseline is the evidence that the model uses context. Then you let the best checkpoint write 200 new tokens and judge the text plainly: real words, Shakespeare-like line structure, repetition, broken bytes.

**What you leave with:** a real trained checkpoint, a validation number you can defend, and a 200-token sample. You also get a concrete sense of the cost that sets up Session 6: every one of those 200 tokens re-ran the model over the entire prefix. Session 6 removes that repeated work with a KV cache.

### What you should have working at the end

- A fixed validation protocol (window offsets saved) and an evaluation function that reports NLL in **nats per BPE token**, correctly averaged.
- `gpt/train.py` that logs to CSV, evaluates every 250 steps, applies a pre-declared plateau rule, and saves best and latest checkpoints carrying the tokenizer fingerprint.
- `gpt/checkpoint.py` with `save_checkpoint` and `load_checkpoint`.
- One real training run with an honest stopping status: plateau, overfitting stop, or budget exhausted.
- A 200-new-token sample from the best checkpoint, saved as IDs and as text, with a short qualitative judgment.

Budget: 3–4 hours of active work plus unattended training time. Sittings:

- **Sitting 1 (Parts 1–6):** build the evaluation, the training script, and the pilot, then launch the full run. **While it trains, go on to Session 6.**
- **Sitting 2 (Parts 7–10):** after the run finishes, analyze it, sample, and record results.

### What carries over and what is new

| From Month 4 / Session 4 | New in this session |
|---|---|
| Run 4.2 recipe: AdamW β=(0.9, 0.95), weight decay 0.1 on ≥2-D params, warmup + cosine, clip 1.0 | Reused; learning rate 3e-4 for this width |
| `estimate_loss`: mean over random batches | A **fixed** set of validation windows, with summed NLL divided by the target count |
| Month 4 checkpoint dict: model, optimizer, scheduler, epoch, loss | Adds config, tokenizer fingerprint, step, best validation NLL, validation-window metadata |
| Run 6: validation turned upward after ~2,000 steps | A declared plateau rule plus best-checkpoint selection |
| `generate_uncached` (Session 4) | Used to produce the 200-token sample; the cache does not exist yet |

### Before coding: predict

In `notes/session-05.md`:

1. If BPE combines several characters into one target, should its nats/token stay the same as the character model's nats/character? Higher or lower, and why?
2. What evidence distinguishes a real plateau from one noisy validation measurement?
3. Can cache correctness be tested before this training run finishes?
4. Using your training token count from Session 4: at `B=4, T=1024`, how many steps make one full pass over the training data? How many passes do 2,500 steps make? What does Run 6 predict?

### Part 1 — Read the metric definition

Read the definition and the tokenization caveats in [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity). Note two things: perplexity is `exp(mean NLL per token)`, so it inherits the tokenizer's units; and the score depends on how much context each target has, which is why the doc discusses sliding windows. Keep your implementation in plain PyTorch.

### Part 2 — The fixed validation protocol

Add `gpt/evaluate.py`:

```python
def make_val_windows(val_ids: torch.Tensor, T: int) -> list[int]:
    """Start offsets of non-overlapping windows; each needs T + 1 ids."""

def evaluate_nll(model, val_ids, starts, T, batch_size) -> tuple[float, int]:
    """Returns (total_nll_nats, n_targets). Mean = total / n_targets."""
```

1. Windows start at `0, T, 2T, ...` while `start + T + 1 <= len(val_ids)`. Each scores `T` targets. Save the list of offsets, `T`, and their count in the run metadata. The same windows are used at **every** checkpoint.
2. Compute the loss with `F.cross_entropy(..., reduction="sum")`, accumulate the total and the target count, and divide once at the end. Do not average per-batch means: the last batch can be smaller, and averaging unequal batches equally gives a different, wrong number.
3. Use `model.eval()` and `torch.no_grad()`, and restore the previous training mode afterwards, even if an exception occurs (use `try/finally`).
4. Document the protocol's context property: within each window, target `t` sees `t` earlier tokens, so this protocol averages over contexts from 1 to `T`. It resembles Month 4's random-batch estimate and differs from Month 4's `evaluate_split` (Session 0, Part 4). The HF doc's strided sliding window is a valid alternative. Pick one, write it down, and do not change it after the first evaluation.

Tests in `tests/test_evaluate.py`:

- On a toy model and two batches of unequal size, summed/total equals the mean over all targets. The equal-weight average of batch means does **not** match. Assert that the two differ, to document the trap.
- The function restores training mode when it was called in training mode.
- No parameter gets a `.grad` from evaluation.

### Part 3 — The training script

Create `gpt/train.py`. Keep everything that worked in Run 4.2 and change only what the new model requires:

| Setting | Value | Note |
|---|---|---|
| Optimizer | AdamW β=(0.9, 0.95); weight decay 0.1 on ≥2-D params, 0 otherwise | From Run 4.2 |
| Learning rate | 3e-4 peak | The lecture reference uses 3e-4 at this width (384); Run 4.2's 1e-3 was for width 128 |
| Schedule | 200-step warmup, cosine decay to 10% at the step cap | From Run 4.2 |
| Gradient clip | 1.0 | From Run 4.2 |
| Batch | `B = 4`, `T = 1024` (or the largest `B` that fit in Session 4) | Gradient accumulation is optional for a larger effective batch |
| Evaluate every | 250 optimizer steps, plus once at step 0 | |
| Step cap | 2,500 to start; adjust after the pilot | |
| Plateau rule | Stop when validation NLL has not improved by ≥ 0.01 for **3 consecutive** evaluations | Declare it before training starts |
| Overfitting rule | Training loss falling while validation consistently rises is a stop, not a reason to continue | |
| Seed | Fixed and recorded | |

Write `artifacts/train_log.csv` with one row per evaluation:

```text
step,lr,train_loss_recent,val_nll,best_val_nll,tokens_seen,elapsed_s
```

`train_loss_recent` is the mean of training-batch losses since the previous evaluation. Label it as such: it is not a validation number.

Do not quietly shorten `T` to make training faster while still claiming the 800-token benchmark. If even `B=1, T=1024` does not fit on your device, record that as a resource blocker and arrange suitable hardware before claiming final completion. Use AMP only if needed (you already know it from Month 2); do not repeat an FP32/AMP comparison study.

### Part 4 — `gpt/checkpoint.py`

```python
def save_checkpoint(path, model, optimizer, scheduler, step, config, tokenizer_fingerprint,
                    best_val_nll, val_meta): ...
def load_checkpoint(path, device) -> dict: ...
```

Save `artifacts/best_checkpoint.pt` whenever validation improves, and `artifacts/latest_checkpoint.pt` at every evaluation, so training can resume. Store the config as a plain dict and the dtype as a string. Use `weights_only=True` when loading, as Month 4 did. Plain dicts, strings, and numbers load safely that way.

Session 9 and Session 11 build their artifact loading on `load_checkpoint`.

### Part 5 — Pilot run

Run 50 steps with evaluation at step 0 and step 50. Record seconds per step, evaluation time, and peak memory. Then compute:

```text
estimated run time ≈ cap × (s/step) + (cap / 250 + 1) × (eval time)
```

Choose the final cap from this estimate and the time you actually have. Write the choice and its reason in your notes.

### Part 6 — Launch the full run

Start the run so it survives your terminal closing (`nohup`, `tmux`, or a notebook on the GPU machine). Confirm the first two CSV rows appear.

**Now go to Session 6.** Cache development uses a tiny randomly initialized model, so it does not need this checkpoint. Come back to Part 7 when the run has stopped.

Sitting checkpoint.

### Part 7 — Analyze the run

1. Plot `val_nll` and `train_loss_recent` against step.
2. Report the step and value of the best validation NLL.
3. Report the stopping status exactly as one of:
   - **Plateau** under the declared rule (give the three non-improving evaluations).
   - **Overfitting stop** (give the evidence).
   - **Training budget exhausted; plateau not demonstrated.**
4. Compare with baselines that show the model learned something:
   - Initialization: ≈ `ln V` (Session 4, Part 6).
   - **Unigram baseline:** count token frequencies in `train_ids` (with add-one smoothing), and compute the validation NLL of predicting every token from those frequencies alone. This takes a few lines and tells you how much the model gains from context.
5. Compare the curve shape with your Session 0 overfitting prediction.

### Part 8 — The 200-token sample

1. Load `best_checkpoint.pt`, call `model.eval()`, and choose a fixed nonempty prompt, for example a speaker label followed by a newline. Record the exact string and its token IDs (it must be ≤ 128 tokens).
2. Generate **exactly 200 new BPE tokens** with `generate_uncached`, sampling at temperature 1.0 (or a fixed value you record) and a seeded `torch.Generator`.
3. Save `samples/sample_200_token_ids.json` (prompt IDs, new IDs, seed, temperature, checkpoint step) and `samples/sample_200_tokens.txt` (decoded prompt plus continuation, with `errors="replace"`).
4. Write a short qualitative judgment: English-like words, local phrasing, speaker/line structure, repetition, any `�` characters from malformed bytes, and obvious failures. Do not cherry-pick dozens of seeds. If you looked at more than one, say how many.

### Part 9 — Record results honestly

| Model | Tokenizer | Units | Validation protocol | Best validation NLL |
|---|---|---|---|---|
| Month 5 BPE GPT | basic byte BPE, V = actual | nats / BPE token | non-overlapping 1024-token windows, fixed | |
| Month 4 char GPT *(separately labeled, not ranked)* | character, V = 65 | nats / character | random batches, T = 256 | ≈ 1.44 |

Keep the original curriculum target, **≤ 1.6 nats/token**, visible, and mark it *met* or *not met* for the BPE number as measured. Do not change the validation set, train indefinitely, or claim character/BPE parity to reach it.

*Optional, cross-tokenizer view:* bits per byte = total NLL / (ln 2 × total UTF-8 bytes of the scored targets). For the character model on ASCII text, one character is one byte. This removes the tokenizer from the units, but the two protocols still differ in how much context each target has, so state that caveat next to any comparison.

### Part 10 — Explain

Answer without notes:

- Why must validation never update optimizer state or tokenizer merges?
- Why does the tokenizer fingerprint belong inside the model checkpoint?
- Why is ≤ 1.6 nats/character not a portable ≤ 1.6 nats/BPE-token requirement? Use your prediction 1 and your measured bytes per token.

### Deliverable

- `gpt/evaluate.py` and `tests/test_evaluate.py`.
- `gpt/train.py` and `gpt/checkpoint.py`.
- `artifacts/train_log.csv`, `best_checkpoint.pt`, `latest_checkpoint.pt` (not committed to git).
- Curve plot, stopping status, and baseline comparison.
- `samples/sample_200_tokens.txt` and `samples/sample_200_token_ids.json`, with the judgment.
- The results table, and the best checkpoint added to the Frozen artifacts table in `notes/month5-start.md`.

### Exit criteria

- [ ] A real checkpoint and real evaluation measurements exist.
- [ ] The model has learned beyond the initialization and unigram baselines.
- [ ] A plateau, overfitting stop, or runtime cap is documented honestly.
- [ ] The 200-token sample is saved and its limitations are described.

**Runtime note:** cache correctness tests in Sessions 6–8 use a tiny randomly initialized version of your own architecture. Such tensors are test fixtures, not training results or benchmark claims.

### Bridge to Session 6

Every one of the 200 sample tokens cost a full forward pass over the whole prefix. Token 200 recomputed the keys and values of the prompt and of the 199 tokens before it, at every layer, even though none of those changed. Session 6 proves why they cannot change, and stores them instead of recomputing them.
