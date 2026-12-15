[← Month 5 overview](<../Month5.md>) · [Session 1 →](<Month5CurrSession1.md>)

## Session 0 — Freeze the starting contract

### What you should have working at the end

- Month 4 tagged in git and its final checkpoint fingerprinted, so nothing in Month 5 can silently overwrite it.
- A new `Month 5/` folder whose `gpt/model.py` holds the **final** Month 4 model, moved out of the notebook-style script `Month 4/10 session14.py`. It loads the Month 4 checkpoint with `strict=True` and reproduces that checkpoint's validation loss.
- `notes/month5-start.md` containing the Month 4 baseline record, the Month 5 contract (context, prompt, batch, overflow), the Month 5 model size with a parameter count you derived by hand, and the files each workstream will change.

Budget: 2–3 hours in one sitting. Part 3 takes the longest, because the trained model currently exists only inside a script with `# %%` cells.

### What carries over and what is new

| From Month 4 | New in this session |
|---|---|
| `TransformerDecoder` and its blocks, defined inline in `Month 4/10 session14.py` (Run 4.2) | The same classes in an importable `Month 5/gpt/` package |
| `Config` with class attributes and `vocab_size = ct.vocab_size` read from a global | A `GPTConfig` dataclass whose fields are constructor arguments |
| Checkpoint `TransformerDecoder_run4_modified_checkpoint.pt` | Its sha256 recorded, plus a strict-load parity check |
| `generateTokens`, which crops to the last `block_size` tokens and samples | Recorded as the Month 4 policy that Month 5 will **not** use |

### Before coding: predict

Answer these in `Month 5/notes/session-00.md` without opening any code:

1. Which model components depend on vocabulary size?
2. Which model components depend on context capacity (`block_size`)?
3. What should stay identical between a cached and an uncached run of the same model on the same prompt?
4. What does your current generator do when the sequence becomes longer than its context limit?

You check question 4 against the code in Part 5, and questions 1–2 in Part 7.

### Part 1 — Freeze Month 4

1. Tag the Month 4 completion commit: `git tag month4-final 6d5a682` (the commit titled "Month4 done").
2. The `.pt` checkpoints are not tracked by git, so a tag does not protect them. Record the checkpoint's fingerprint:

   ```bash
   shasum -a 256 "Month 4/TransformerDecoder_run4_modified_checkpoint.pt"
   ```

3. Optionally copy it to `Models/checkpoints/month4_char_gpt_run4.pt`, so that cleaning up `Month 4/` can never delete it.
4. From now on, do not edit anything inside `Month 4/`. Month 5 copies what it needs.

Done when: the tag exists and the checkpoint hash is written in your notes.

### Part 2 — Create the Month 5 skeleton

Create only the folders now. Each file appears in the session that first needs it (the overview's repository map lists which session creates each one).

```text
Month 5/
  data/            tinyshakespeare.txt (copy of Month 4/shakespeare.txt)
  bpe/             tokenizer code         (Sessions 1–3)
  gpt/             model, data, generation (Sessions 0, 4–7)
  tests/
  benchmarks/      (Session 9)
  artifacts/       tokenizer.json, configs, checkpoints (Sessions 3–5)
  samples/         (Session 5)
  scripts/
  notes/
```

Add empty `bpe/__init__.py` and `gpt/__init__.py` files. Run every command in this month from inside `Month 5/`, for example `python -m pytest tests -q`, so that `import gpt` and `import bpe` resolve the same way in scripts and tests.

Keep checkpoints out of git: add `*.pt` to a `.gitignore`, or rely on whatever already keeps Month 4's `.pt` files untracked.

### Part 3 — Move the final Month 4 model into a package

> **Copy from the right file.** `Month 4/gpt/model.py` is an **older snapshot**. Its blocks apply LayerNorm *after* each sublayer, and `RepeatedAttentionBlock` stores its blocks in a plain Python list, so their parameters are never registered. The model you trained is the one in `Month 4/10 session14.py`: pre-LayerNorm blocks, `nn.ModuleList`, and a final LayerNorm inside `LastLinear`. Copy from that file.

1. Into `gpt/model.py`, copy `Embedding`, `FeedForward`, `CausalSelfAttention`, `AttentionBlock`, `RepeatedAttentionBlock`, `LastLinear`, `TransformerDecoder`, and `generateTokens`. Leave out `TransformerWithOnlyEmbeddings` and `TransformerDecoder1Attention`.
2. Create `gpt/config.py` with a real dataclass:

   ```python
   @dataclass
   class GPTConfig:
       vocab_size: int
       block_size: int
       n_embd: int
       n_head: int
       n_layer: int
       dropout: float = 0.2
       dtype: torch.dtype = torch.float32
       device: str = "cpu"
   ```

   Two reasons this replaces Month 4's `Config`:
   - Month 4's attributes have no type annotations, so `@dataclass` does not turn them into fields, and `Config(block_size=1024)` raises a `TypeError`. Month 5 needs to build several configs (a tiny test model, the Month 4 model, the BPE model).
   - `vocab_size = ct.vocab_size` read a global tokenizer while the class was being defined. In Month 5 the vocabulary size comes from the tokenizer artifact you will build in Session 3.

   This plan calls the layer count `n_layer`. Month 4 called it `n_times`; renaming it only touches `RepeatedAttentionBlock.__init__` and does not change any `state_dict` key.
3. Copy `Month 4/gpt/tokenizer.py` to `gpt/char_tokenizer.py`. Copy `encode_and_split` and `get_batch` into `gpt/data.py`. If you want the identical loss estimate, also copy `estimate_loss` from `Month 4/gpt/bigram.py`.
4. Make exactly three small changes. Each one is needed later in the month:
   1. Add `dtype=config.dtype` to the `nn.LayerNorm` inside `LastLinear`. Without it, the float64 tests in Sessions 6 and 8 fail with a dtype mismatch.
   2. In `Embedding.forward`, build the position indices on `idx.device` instead of `config.device`, so the model runs wherever its input lives. Session 7 adds a `start_pos` argument on this same line.
   3. Change nothing else. Do not rename submodules: the `state_dict` keys must stay identical, or Part 4 fails. Keep `self.last_weights` and `self.last_y` in the attention module, because your Month 4 tests use them.

Done when: `python -c "from gpt.model import TransformerDecoder; from gpt.config import GPTConfig"` works from inside `Month 5/`.

### Part 4 — Prove the move changed nothing

Create `scripts/month4_baseline.py`:

1. Build the Run 4.2 configuration: `GPTConfig(vocab_size=65, block_size=256, n_embd=128, n_head=4, n_layer=6, dropout=0.2)`.
2. Load `ckpt["model_state_dict"]` with `strict=True`. Any missing or unexpected key means Part 3 changed the module tree. Fix the move, not the checkpoint.
3. Count the parameters. The result must be exactly **1,236,289**, the count logged for Run 4.2.
4. With `model.eval()`, `torch.no_grad()`, and seed 1337, estimate validation loss over 200 random batches with `B=64`, `T=256`. Compare it with Run 4.2's logged random-batch value of 1.444. The batches differ, so expect agreement within about 0.02, not an exact match.
5. Generate 200 characters with the copied `generateTokens` and a fixed seed, and save them in your notes.

Note that Month 4 logged **two** validation numbers, and they measure different things:

| Month 4 number | What it averages over | Value |
|---|---|---|
| Random-batch estimate | All `T` positions of random windows, so contexts from 1 to 256 characters | ≈ 1.444 |
| `evaluate_split` | Only the last position of every window, so every target sees a full 256-character context | ≈ 1.423 |

Longer context makes the second number lower. Session 5 defines one evaluation protocol for Month 5 and uses it at every checkpoint.

Done when: the strict load succeeds, the parameter count is exact, and the validation loss is in range.

### Part 5 — Write the baseline record

Read the code rather than trusting this table, then copy the verified version into your notes. The values come from `Month 4/10 session14.py` and `Month 4/session14_trainlog.md`.

| Item | Month 4 value |
|---|---|
| Model class | `TransformerDecoder` |
| Block | Pre-LN: `x = x + attn(LN(x))`, then `x = x + FFN(LN(x))` |
| Attention | Separate `Wq`, `Wk`, `Wv`, `c_proj`, no bias; 4 heads, `D = 32`; mask buffer with `persistent=False` |
| Feed-forward | `Linear(C, 4C)` → GELU → `Linear(4C, C)` → Dropout |
| Positions | Learned absolute table with `block_size` rows |
| Output | Final LayerNorm, then an untied `Linear(C, V)` with bias |
| Parameters | 1,236,289 |
| Tokenizer | Character-level, V = 65, built from the full text |
| Split | First 90% of characters for training (1,003,854), last 10% for validation (111,540) |
| Context | 256 |
| Precision / device | fp32 / record yours |
| Optimizer | AdamW β=(0.9, 0.95), weight decay 0.1 on ≥2-D parameters, lr 1e-3, 200-step warmup then cosine decay to 10%, gradient clip 1.0, B=64, 20,000 steps |
| Validation | ≈ 1.42–1.44 nats/character (the Phase B character target of 1.6 is met) |
| Generation | Crop to the last 256 tokens, softmax, multinomial, temperature 1.0; prompt of 256 × ID 0 (`"\n"`) |
| Generation speed | 147 tokens/s for 10,000 tokens (cropped, sampled, B=1) |

Then open the lecture's reference [`gpt.py`](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) and compare its `generate` with yours. It crops the same way, which is the policy the overview's "Eight hundred tokens need context" section is about.

Now answer prediction question 4 from the code. `generateTokens` feeds `idx[:, -block_size:]`, and `Embedding` always numbers the positions it receives from 0. Once the sequence exceeds 256 tokens, every step **crops and renumbers** the window: a token that was at position 200 is at position 199 on the next step. This is why the Month 5 cache cannot be added to this generator as it stands (see "Eight hundred tokens need context" in the overview).

The 147 tokens/s figure is **not** the Month 5 baseline, because the model, tokenizer, prompt, cropping, and sampling all differ. Session 4 builds the real baseline.

### Part 6 — Choose the Month 5 contract

Copy this table into `notes/month5-start.md`, with one sentence explaining each choice:

| Item | Month 5 choice | Why (and where it is enforced) |
|---|---|---|
| Batch size | 1 for headline results | Single-request decoding is the workload being measured (Session 9) |
| Padding | None | No variable-length batches this month |
| Cropping | None, in both generators | Crop-and-renumber is a different computation from a growing cache (Sessions 4, 7) |
| Prompt | Nonempty, 1–128 BPE tokens | Prompt + 800 new tokens must fit |
| Capacity | `block_size = 1024` | 128 + 800 ≤ 1024, with room to spare |
| Overflow | `ValueError` raised **before** any forward pass when `prompt_len + N > block_size` | Sessions 4, 7, 8 |
| Empty prompt | `ValueError`; no invented beginning-of-sequence token | Session 4 |
| Headline selection | Greedy `argmax` | Makes cached and uncached runs directly comparable (Sessions 8, 9) |

### Part 7 — Choose the Month 5 model size

1. Write the parameter count of your `TransformerDecoder` as a formula in `V` (vocabulary), `T_max` (`block_size`), `C` (`n_embd`), and `L` (`n_layer`). Go component by component: token table, position table, and per block (two LayerNorms, four attention matrices, the two FFN linears with their biases), then the final LayerNorm and output head.
2. Check the formula against Month 4: `V=65, T_max=256, C=128, L=6` must give exactly 1,236,289.
3. Proposed Month 5 configuration: `n_layer=6`, `n_embd=384`, `n_head=6` (so `D=64`), `block_size=1024`, `dropout=0.2`. Evaluate your formula with `V=512`. You should get 11,425,280. The real count is fixed in Session 4, once the tokenizer's actual vocabulary is known.
4. "About 10M" is interpreted as 8–15M parameters. This configuration is inside that range, so do not search for a different architecture.
5. Now use your answers to questions 1–2: which terms in your formula change when the tokenizer changes, and which change when the context grows from 256 to 1024?

**Overfitting prediction.** Your Month 4 Run 6 (9.56M parameters, character-level) reached its best validation loss of about 1.515 near step 2,000. By step 20,000, validation had risen to 3.03 while training loss fell to 0.10. The Month 5 model is a similar size, and BPE compresses the same text into **fewer** training tokens. Write down:

- How many training tokens one step consumes at `B=4, T=1024`.
- The formula for the number of steps per full pass over the training split (you will know the token count in Session 4).
- What Run 6 predicts for a fixed 2,500-step budget.

Session 5's choices (evaluate every 250 steps, keep the best checkpoint, stop on a defined plateau) follow from this prediction.

### Part 8 — Write `notes/month5-start.md`

Include these sections:

1. **Baseline record** from Parts 4–5, including the checkpoint hash.
2. **Month 5 contract** from Part 6.
3. **Model plan** from Part 7, with your formula and the overfitting prediction.
4. **Three workstreams**, with the files each one will change:
   - Tokenizer: `bpe/pairs.py`, `bpe/tokenizer.py`, `bpe/train_tokenizer.py`, `gpt/data.py` (raw-text split), `tests/test_pairs.py`, `tests/test_bpe_train.py`, `tests/test_tokenizer.py`, `artifacts/tokenizer.json`.
   - Cache: `gpt/model.py` (attention, block, embedding, decoder forward), `gpt/generate.py`, `tests/test_attention_cache.py`, `tests/test_generate.py`, `tests/test_kv_cache.py`.
   - Benchmark: `benchmarks/benchmark.py`, `benchmarks/make_table.py`, `benchmarks/raw_times.csv`, `benchmarks/results.csv`.
5. **Frozen artifacts**: an empty table with columns *artifact, path, fingerprint, session frozen*. Sessions 3 and 5 fill it in.

**Stop rule:** do not spend another session polishing the repository layout.

### Exit criteria

- [ ] Month 4 remains reproducible: tag created, checkpoint hashed, strict load and validation loss verified.
- [ ] `Month 5/gpt/model.py` is the final Month 4 model, and its parameter count matches exactly.
- [ ] Context capacity and overflow behavior are explicit.
- [ ] The model and hardware have been recorded rather than assumed.
- [ ] No BPE, cache, or performance claim has been made yet.

### Bridge to Session 1

The only Month 4 component that Month 5 replaces is `CharTokenizer`. Every row of the token embedding table and every column of the output head currently means "one of 65 characters." Before those rows can mean anything else, you need to understand what a byte-level tokenizer consumes. Session 1 starts below the character level, at UTF-8 bytes.
