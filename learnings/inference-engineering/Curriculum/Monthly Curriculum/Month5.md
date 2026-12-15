# Month 5 — BPE, KV Caching, and Project B1

**Phase B: Transformers from scratch**  
**Starting point:** Months 1–4 completed.  
**Working style:** Follow Sessions 0–11 in order. Predict, implement, test, explain, then advance.  
**Final deliverable:** Your own TinyShakespeare GPT, your own byte-level BPE tokenizer, your own layer-keyed KV cache, and a reproducible generation benchmark.

## Month purpose

Month 5 connects the Transformer built in Month 4 to an inference system that avoids repeating unnecessary work. The month has four linked stages:

1. Replace the character tokenizer with a byte-level BPE tokenizer that you train, test, and freeze yourself.
2. Retrain your own Month 4 GPT architecture on BPE tokens, with a 1024-token context and an honest validation protocol.
3. Derive, implement, and prove a layer-keyed KV cache: prefill once, then decode one token at a time.
4. Measure cached against uncached generation at 50, 200, and 800 tokens, explain the result from evidence, and package everything reproducibly.

It does **not** restart GPT implementation, repeat earlier backpropagation courses, or add a production serving stack.

## Scope and workload

The plan uses your previously reported **3–4 hours per substantial session** as a planning constraint, not a speed you must beat. The required path is **34–46 focused hours**, plus **4–6 hours of debugging buffer**. Tokenizer processing and model training may need additional unattended runtime. These are planning budgets, not guaranteed completion times.

At roughly 8–10 focused hours per week, allow approximately 4–6 weeks including buffer. If your available hours are lower, extend the calendar rather than skipping correctness tests or compressing explanations.

### Starting point from Month 4

Session 0 verifies these facts from your Month 4 code and logs rather than assuming them:

- The final Month 4 model is `TransformerDecoder` in `Month 4/10 session14.py` (Run 4.2): pre-LayerNorm blocks, learned absolute positions, separate Q/K/V projections without bias, a final LayerNorm, and an untied output head. It has 1,236,289 parameters, 6 layers, `n_embd = 128`, 4 heads, a 256-character context, and fp32 weights.
- It was trained with AdamW (β = 0.9/0.95, weight decay 0.1), warmup plus cosine decay, and gradient clipping. Validation loss is ≈ 1.42–1.44 nats/character, so the Phase B **character-level** target of 1.6 is met.
- Its checkpoint is `Month 4/TransformerDecoder_run4_modified_checkpoint.pt`. Its generator crops to the last 256 tokens and renumbers positions from 0 on every step.
- `Month 4/gpt/model.py` is an **older snapshot** (post-LayerNorm, blocks stored in a plain list). Month 5 starts from the session-14 script instead.
- Run 6 (9.56M parameters) overfit badly at character level. Month 5's model is a similar size, so the validation protocol and best-checkpoint selection matter.

**Glossary interpretation:** the requested "things to learn from Month 4" are covered by a short Month 4 prerequisite glossary, followed by the new Month 5 glossary. Neither creates a separate revision course.

### Monthly boundaries

| Required this month | Explicitly deferred |
|---|---|
| Basic byte-level BPE with training, encoding, decoding, and persistence | Exact GPT-4 token-ID compatibility |
| Understanding regex pre-tokenization and special-token policies | Full regex tokenizer and special-token implementation |
| Integrating your tokenizer with your GPT | Training a 124M GPT-2 reproduction |
| Inference-only KV caching, keyed by layer | PagedAttention, cache quantization, eviction, offloading |
| Single-request, unpadded generation | Continuous batching, variable-length padded batches, serving |
| Correct positional offsets and causal masking | Retrofitting RoPE or a new position scheme solely for this assignment |
| Correctness tests and 50/200/800-token benchmarks | FlashAttention, Triton, CUDA kernels, CUDA graphs, compiler tuning |

### Library restriction

Use ordinary PyTorch layers and tensor operations. Do not use the `transformers` library, a packaged tokenizer, or a packaged cache in the submitted implementation. Documentation from those projects is conceptual reference material only.

## Important specification repairs

These repairs prevent three problems in the original Project B1 specification. They do not remove its original numeric targets.

### Loss units are tokenizer-dependent

The reference GPT lecture implementation uses character IDs. Your Month 5 BPE model predicts different units, so its raw nats/token and perplexity are not directly comparable to character-level results. Tokenization affects these metrics, so a universal rule that "BPE validation loss must be ≤ 1.6 because the character model did so" is not a defensible comparison. [Character-model reference](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) · [Metric explanation](https://huggingface.co/docs/transformers/perplexity)

**Policy for this plan:** always report BPE validation NLL in nats/BPE-token, together with the vocabulary size, the split, and the evaluation method. Keep **≤ 1.6 nats/token** visible as the original curriculum target, but do not train indefinitely, change the validation set, or declare character/BPE parity to reach it. A functional completion gate and a separate numeric-target status appear in the [Project B1 completion gate](#project-b1-completion-gate).

### Eight hundred tokens need context

The lecture reference uses learned positional embeddings, a 256-token context, and generation that crops the input to the last `block_size` tokens. Your Month 4 generator does the same. A growing cache cannot silently replace that crop-and-renumber computation. [Reference implementation](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py)

**Policy for this plan:** use a context capacity of at least **1024 tokens** for the final benchmark and a fixed encoded prompt of **1–128 tokens**, so the prompt plus 800 new tokens fits. Use **full-prefix semantics without cropping** in both generators. Expand the learned positional table before training the Month 5 model, and train with windows that exercise the whole position range.

**Why not just delete the oldest cache entry?** Under the cropped baseline, retained tokens receive new position indices and lose some earlier context. Their old cached states need not match recomputation, including in later layers. Treat overflow as an explicit error this month, not an invitation to implement sliding-window caching. This follows from the reference model's positions and generation policy; it is not a claim that sliding-window caches are impossible. [Cache explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation)

### Speedup is an empirical target

Caching removes repeated computation, but the measured speedup depends on the model, hardware, precision, implementation, and timing boundary. CUDA timing also has to account for asynchronous execution. [Cache explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation) · [PyTorch timing guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)

**Policy for this plan:** keep **at least 3× at 800 generated tokens** as the original performance target. Measure it honestly. If it is missed, report the miss and investigate. Do not construct a slower baseline, and do not call the numeric bar satisfied.

## Learning method

1. Answer the session's prediction questions without code.
2. Read or watch only the assigned material.
3. Implement in your Month 5 folder.
4. Run the smallest relevant test before increasing model size.
5. Deliberately break the code where the session asks, and record which test catches the bug.
6. Explain the result out loud without notes.
7. Record the output, the remaining confusion, and the next action in your daily log.

If a question exposes a gap, resolve that gap with a small example. Do not automatically restart the whole lecture.

## Month repository

Create `Month 5/` next to `Month 4/` and run every command from inside it. Month 4 stays frozen (tag `month4-final`). Each file is created by the session in brackets.

```text
Month 5/
  README.md                         [11]
  report.md                         [11]
  data/
    tinyshakespeare.txt             [0]  copy of Month 4/shakespeare.txt
  bpe/
    pairs.py                        [1]  get_pair_counts, merge_pair
    explore_bytes.py                [1]
    tokenizer.py                    [2, 3]  BasicBPETokenizer
    train_tokenizer.py              [2]
  gpt/
    config.py                       [0]  GPTConfig
    model.py                        [0, 4, 6, 7]  final Month 4 model + last_logits_only + cache
    char_tokenizer.py               [0]
    data.py                         [0, 2, 4]  split_text, encode_splits, get_batch
    generate.py                     [4, 7]  select_next, generate_uncached, generate_cached
    evaluate.py                     [5]
    train.py                        [5]
    checkpoint.py                   [5]
    artifacts.py                    [9]  load_artifacts
  benchmarks/
    benchmark.py                    [9]
    make_table.py                   [9]
    raw_times.csv, results.csv, per_step.csv   [9]
  tests/
    test_pairs.py                   [1]
    test_bpe_train.py               [2]
    test_tokenizer.py               [3]
    test_generate.py                [4]
    test_evaluate.py                [5]
    test_attention_cache.py         [6]
    test_kv_cache.py                [8]
    fixtures/                       [6]
  artifacts/
    merge_log_512.txt               [2]
    tokenizer.json                  [3]  frozen
    model_config.json               [4]
    train_ids.pt, val_ids.pt        [4]
    train_log.csv                   [5]
    best_checkpoint.pt, latest_checkpoint.pt   [5]  not in git
  samples/
    sample_200_tokens.txt           [5]
    sample_200_token_ids.json       [5]
  scripts/
    month4_baseline.py              [0]
    reproduce.py                    [11]
    attention_from_memory.py        [11]
  notes/
    month5-start.md                 [0]
    session-00.md ... session-11.md
```

## Session map

Each session lives in its own file under [Month 5/](<Month 5/>). Every session opens with a "what carries over and what is new" table and ends with a bridge to the next session. Each part builds on the previous one.

| Session | Focus | Active budget | Required result |
|---:|---|---:|---|
| [0](<Month 5/Month5CurrSession0.md>) | Freeze the starting contract | 2–3 h | Month 4 tagged, final model moved into `Month 5/gpt/` and verified, contract and model plan written |
| [1](<Month 5/Month5CurrSession1.md>) | Bytes before BPE | 3 h | Byte observations, `get_pair_counts`, `merge_pair`, tests |
| [2](<Month 5/Month5CurrSession2.md>) | Train BPE merges | 3–4 h | Deterministic `train`, hand-checked toy log, project tokenizer trained on the training split only |
| [3](<Month 5/Month5CurrSession3.md>) | Encode, decode, persist | 4–5 h | Rank-based `encode`, `decode`, frozen `tokenizer.json`, compression measured, rest of the lecture as concepts |
| [4](<Month 5/Month5CurrSession4.md>) | Connect BPE to GPT | 3–4 h | ~11M model at T = 1024, sanity checks, fair `generate_uncached` |
| [5](<Month 5/Month5CurrSession5.md>) | Train and evaluate | 3–4 h + runtime | Fixed validation protocol, best checkpoint, honest stopping status, 200-token sample |
| [6](<Month 5/Month5CurrSession6.md>) | Cache inside attention | 3–4 h | Offset mask derived, cached attention matching the full prefix |
| [7](<Month 5/Month5CurrSession7.md>) | Cache through GPT | 3–4 h | Positions with offset, `past_length` once, `generate_cached` with prefill + decode |
| [8](<Month 5/Month5CurrSession8.md>) | Prove cache correctness | 3–4 h | `test_kv_cache.py`, three injected bugs caught, trained-checkpoint parity |
| [9](<Month 5/Month5CurrSession9.md>) | Benchmark both generators | 3–4 h | Frozen contract, raw timings, three-length table regenerated from CSV |
| [10](<Month 5/Month5CurrSession10.md>) | Explain and diagnose | 2–3 h | Work count vs measurement, KV memory, evidence checks, analysis |
| [11](<Month 5/Month5CurrSession11.md>) | Complete Project B1 | 2–3 h | Fresh-process reproduction, report, target status, memory exercise, oral defense |

**Overlap:** Session 5's training run is unattended. Start it at the end of Session 5's first sitting, then work through Sessions 6–8 on a tiny random model while it trains. Return to Session 5 Part 7 and Session 8 Part 7 when the checkpoint exists.

## What Month 5 achieves

### Stage 1 — Starting contract (Session 0)

- **[Session 0](<Month 5/Month5CurrSession0.md>):** Protect Month 4, move its final trained model into an importable package proven identical by a strict checkpoint load, and decide the context, prompt, overflow, and model-size rules before any new code.

### Stage 2 — Byte-level BPE tokenizer (Sessions 1–3)

- **[Session 1](<Month 5/Month5CurrSession1.md>):** See why characters, bytes, and tokens are different units, and build the two list operations that BPE repeats.
- **[Session 2](<Month 5/Month5CurrSession2.md>):** Learn an ordered merge table with a documented tie rule, from training text only.
- **[Session 3](<Month 5/Month5CurrSession3.md>):** Encode by merge rank, decode by concatenating bytes before UTF-8, persist and fingerprint the tokenizer, and measure compression.

### Stage 3 — BPE GPT (Sessions 4–5)

- **[Session 4](<Month 5/Month5CurrSession4.md>):** Rebuild your Month 4 architecture for the new vocabulary and a 1024-token context, and write a fair uncached generator.
- **[Session 5](<Month 5/Month5CurrSession5.md>):** Train once with a fixed validation protocol and a declared stopping rule. Report BPE loss in its own units.

### Stage 4 — KV cache (Sessions 6–8)

- **[Session 6](<Month 5/Month5CurrSession6.md>):** Prove why old K/V are reusable, derive the offset mask, and cache inside one attention module.
- **[Session 7](<Month 5/Month5CurrSession7.md>):** Pass the cache through every layer, give new tokens their true positions, and write prefill + decode generation.
- **[Session 8](<Month 5/Month5CurrSession8.md>):** Prove cached and uncached logits match at every step, and show that each test catches the bug it targets.

### Stage 5 — Measurement and handoff (Sessions 9–11)

- **[Session 9](<Month 5/Month5CurrSession9.md>):** Time both generators under one frozen contract, with synchronized boundaries and raw data saved.
- **[Session 10](<Month 5/Month5CurrSession10.md>):** Explain the measured speedup from counted work, per-step costs, and memory traffic. Make at most one evidence-driven fix.
- **[Session 11](<Month 5/Month5CurrSession11.md>):** Reproduce from artifacts in a fresh process, write the report, and defend the work without notes.

### End-of-month outcome

A frozen byte-level BPE tokenizer and a ~11M-parameter GPT trained on it, both your own code. Two generators proven to compute the same logits, a reproducible benchmark of their speed, and an evidence-based explanation of the result, all reloadable from saved artifacts by someone else.

---

## Core acceptance checklist

### Starting contract

- [ ] Month 4 tagged; checkpoint hashed; final model reloads strictly in `Month 5/gpt/` with an exact parameter count.
- [ ] Context capacity, prompt limit, and overflow behavior are explicit.

### Tokenizer

- [ ] Pair counting (overlapping) and non-overlapping merging are tested.
- [ ] Training is deterministic under a documented tie rule and stops safely.
- [ ] Merges were learned from the training split only.
- [ ] Encoding applies merges by rank; a priority test proves frequency-based encoding would fail.
- [ ] Decoding concatenates bytes before UTF-8; strict and replacement modes are documented.
- [ ] Round trips pass for whitespace, punctuation, emoji, Tamil, and unseen words.
- [ ] Save/reload preserves exact token IDs; the artifact is frozen and fingerprinted.
- [ ] Bytes per token is measured on a fixed held-out excerpt.

### BPE GPT

- [ ] Embedding rows, head rows, and tokenizer vocabulary agree.
- [ ] `block_size = 1024`, trained with 1024-token windows.
- [ ] The parameter count matches the hand-derived formula.
- [ ] `last_logits_only` matches full logits at the last position.
- [ ] Initial loss ≈ ln V; gradients finite; tiny-batch overfit succeeds.
- [ ] `generate_uncached`: no cropping, capacity error, empty-prompt error, exactly N tokens.
- [ ] A fixed validation protocol with summed NLL / target count.
- [ ] Best checkpoint carries the tokenizer fingerprint; stopping status is stated honestly.
- [ ] A 200-new-token sample is saved as IDs and text, with an honest judgment.

### KV cache

- [ ] The reuse argument is written from the dependency graph.
- [ ] The offset mask is derived by hand and implemented as the buffer slice `[P:S, :S]`.
- [ ] Attention-level cached output matches the full prefix.
- [ ] `past_length` is computed once per call; positions start at `past_length`.
- [ ] One prefill followed by N − 1 one-token decodes; final cache length P + N − 1.
- [ ] Prefill, stepwise, and prefix-plus-suffix parity pass across seeds and prefix lengths.
- [ ] Layer isolation, request isolation, boundary, and accounting tests pass.
- [ ] Wrong offset, wrong mask, and cross-request reuse are each caught by a named test.
- [ ] Parity is rechecked on the trained checkpoint on the final device.

### Benchmark and analysis

- [ ] The contract is frozen before timing.
- [ ] Synchronized timing with warm-up, alternation, and ≥ 3 repeats.
- [ ] Raw timings for all six cases are saved; the table is regenerated from CSV.
- [ ] The work count is compared with measured speedup; the gap is explained.
- [ ] KV memory is derived and checked against real tensors.
- [ ] The 3× target at 800 tokens is marked met or unmet, with evidence.

### First-principles understanding

- [ ] Tokenizer training vs GPT training can be contrasted.
- [ ] Merge rank vs input frequency can be explained with a concrete example.
- [ ] Cache validity can be derived from causality, per-token operations, and determinism.
- [ ] Prefill and decode can be contrasted by shape and work.
- [ ] Causal multi-head attention can be written unaided in under 10 minutes.

---

## Month 4 prerequisite glossary

Use this as a quick refresher only. Pause for remediation only when a missing concept blocks a Month 5 task.

| Term | Meaning to recall | Month 5 connection |
|---|---|---|
| Activation statistics | Distribution of intermediate model outputs | Diagnose a training failure before blaming BPE |
| Saturation | A regime where an activation changes little and passes only small gradients | Recall from tanh/backprop work, not a new lab |
| BatchNorm | Normalization using batch-related statistics and running estimates | Contrast with tokenwise LayerNorm; Session 6 asks whether it would break cache validity |
| LayerNorm | In this GPT, normalization over each token's feature dimension | Its per-token operation fits incremental evaluation |
| Residual connection | Adding a sublayer's transformation back to its input | Preserve the Month 4 block exactly while passing the cache through |
| Receptive field | Positions that can influence a representation | Causal attention restricts influence to past/current positions |
| Logits | Unnormalized vocabulary scores | Compare these for cached/uncached parity |
| Softmax | Conversion of scores into normalized probabilities | Attention weighting and token selection |
| Cross-entropy / NLL | Loss assigned to the correct next token | Must be reported in the tokenizer's units |
| Autoregressive modeling | Predicting each token from preceding tokens | Generation repeatedly conditions on earlier output |
| Teacher forcing | Training on true previous tokens rather than the model's sampled history | Training remains uncached in this project |
| Q, K, V | Learned query, key, and value projections | The new query reads reused historical keys and values |
| Head dimension | Feature width within one attention head | Controls scaling and one cache-tensor dimension |
| Causal mask | Excludes future positions from a query's attention | Must be offset correctly when past tokens are cached |
| Multi-head attention | Parallel attention subspaces merged back into model width | The cache stores the head axis explicitly |
| Positional embedding | Representation of a token's position | New tokens use the correct nonzero offset |
| Decoder block | Causal attention plus tokenwise MLP, norms, and residuals | Every block owns distinct cache entries |
| Context window | Maximum supported conditioning sequence length | Prompt plus generation must fit this month |

The Transformer and generation entries above correspond to the lecture reference's causal decoder structure; the course also covers activation/gradient diagnostics before GPT. [Course](https://karpathy.ai/zero-to-hero.html) · [GPT implementation](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py)

## Month 5 glossary

### Tokenizer terms

| Term | Working definition |
|---|---|
| Unicode code point | An abstract character value; not the same unit as a UTF-8 byte |
| UTF-8 | A variable-length encoding that maps Unicode text to bytes |
| Byte vocabulary | The initial 256 possible one-byte token values |
| BPE | Repeated adjacent-pair merging, used here to learn larger byte tokens |
| Merge table | Learned pair-to-token rules |
| Merge rank | Rule priority established during tokenizer training |
| Tie rule | Deterministic choice among equally frequent pairs (here: first seen) |
| Non-overlapping replacement | A merge pass that never consumes one input element twice |
| Token ID | Integer identifier used to index the model vocabulary |
| Vocabulary | Token-ID-to-byte-sequence mapping in this basic tokenizer |
| Encoding | Applying the frozen tokenizer to convert text into token IDs |
| Decoding | Reconstructing bytes from IDs, then converting bytes to text |
| Pre-tokenization | Optional initial splitting that constrains where merges can cross |
| Special token | An explicitly reserved symbol with separate interpretation |
| Bytes per token | UTF-8 byte count divided by encoded token count for a fixed text |
| Tokenizer fingerprint | Saved identifier/hash used to match a model to its exact tokenizer |

The basic byte/merge pipeline and the optional regex/special-token extensions are described and implemented in minbpe. [minbpe](https://github.com/karpathy/minbpe/blob/master/README.md)

### Cache terms

| Term | Working definition |
|---|---|
| KV cache | Stored attention keys and values reused across inference steps |
| Prefill | Processing the prompt to create initial cache entries and first-token logits |
| Decode step | Processing a new token against existing cached context |
| Cached length | Number of token positions whose K/V are currently stored |
| Position offset | Starting position assigned to newly processed tokens |
| Offset causal mask | The causal rule `j ≤ P + i` for new query `i` after `P` cached tokens |
| Layer-keyed cache | Dictionary whose entry for each layer contains that layer's K/V |
| Dynamic cache | Cache tensors that grow, for example through concatenation |
| Fixed-capacity cache | Preallocated K/V storage plus valid-length tracking |
| Cache reset | Starting a request without another request's historical state |
| Cache parity | Agreement between cached and full-prefix outputs under the same contract |
| Chunked prefill | Processing a prompt in multiple new-token chunks; optional implementation here |
| Full-prefix recomputation | Rebuilding prefix hidden states for every next-token prediction |
| Context overflow | A request exceeding the supported sequence capacity |

Per-layer tensor shapes, growth, and position tracking are the cache concepts this project requires. [Cache explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation)

### Evaluation and timing terms

| Term | Working definition |
|---|---|
| Nat | Log-probability unit using the natural logarithm |
| Nats per token | Total negative log-likelihood divided by scored target tokens |
| Bits per byte | Total NLL divided by (ln 2 × UTF-8 bytes of the targets); comparable across tokenizers |
| Perplexity | Exponential of average token NLL; tokenizer-dependent |
| Validation leakage | Letting held-out evaluation information influence fitting choices that should use training data |
| Plateau | Operationally defined lack of meaningful validation improvement |
| Greedy decoding | Choosing the largest next-token logit/probability |
| Generation throughput | Number of new tokens divided by measured generation duration |
| Prefill-inclusive throughput | Generation throughput whose denominator includes prompt processing |
| Decode-only throughput | A separately bounded metric excluding prefill |
| Fixed cost per call | Dispatch and kernel-launch time paid by every forward call, regardless of length |
| Warm-up | Untimed work before collecting measurements |
| CUDA synchronization | Waiting for queued GPU work so a timing boundary corresponds to completion |
| Speedup | Baseline elapsed time divided by improved elapsed time for the same workload |
| Timing boundary | Exact start/end operations included in a measurement |
| Repeatability | Ability to rerun a documented experiment under the same conditions |

Metric units and context policy affect loss comparisons; synchronization affects CUDA elapsed-time measurement. [Perplexity](https://huggingface.co/docs/transformers/perplexity)

---

## Learning materials

Use the materials when their sessions call for them, not as a separate reading marathon. The [official course page](https://karpathy.ai/zero-to-hero.html) describes the tokenizer lecture as covering a separate training/encoding/decoding stage; its listed runtime is about 2h13m.

| Order | Material | Sessions | Required depth |
|---|---|---|---|
| 1 | [Karpathy: Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | 1–4 | Watch the full lecture once, in the blocks listed in the [tokenizer lecture map](#tokenizer-lecture-map); implement only the basic BPE path |
| 2 | [minbpe exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) | 2–3 | Implement the basic-tokenizer step; understand later steps without completing them |
| 3 | [minbpe basic implementation](https://github.com/karpathy/minbpe/blob/master/minbpe/basic.py) and [repository](https://github.com/karpathy/minbpe) | 3 | Compare only after your own attempt: training vs encoding order, byte decoding |
| 4 | [GPT reference](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) | 0, 4 | Inspect positions, output head, generation, and cropping; do not rebuild the model from it |
| 5 | [Caching explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation) | 6–8 | Concepts, tensor shapes, cache positions; do not copy the library-based example |
| 6 | [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution) | 9 | Asynchronous execution and timing; memory management only if needed |
| 7 | [Perplexity and tokenization](https://huggingface.co/docs/transformers/perplexity) | 5 | Metric definition and context-window caveats; no library implementation |
| 8 | [PyTorch `inference_mode`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html) | 6, 8 | What it disables, and why it is separate from `model.eval()` |

### Tokenizer lecture map

Every chapter of [the lecture](https://www.youtube.com/watch?v=zduSFxRajkE) and where you watch it. Each session's "Lecture plan" table repeats its own rows with exact stop points. **Code** means you implement what the chapter shows, pausing where he invites you to try first. **Concept** means notes only.

| Chapter | Starts at | Session · Part | Type |
|---|---|---|---|
| intro: tokenization, GPT-2 paper, tokenization-related issues | [00:00:00](https://www.youtube.com/watch?v=zduSFxRajkE&t=0s) | S1 · Part 1 | Concept |
| tokenization by example in a web UI (tiktokenizer) | [00:05:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=350s) | S1 · Part 1 | Concept |
| strings in Python, Unicode code points | [00:14:56](https://www.youtube.com/watch?v=zduSFxRajkE&t=896s) | S1 · Part 2 | Code (byte table) |
| Unicode byte encodings, ASCII, UTF-8, UTF-16, UTF-32 | [00:18:15](https://www.youtube.com/watch?v=zduSFxRajkE&t=1095s) | S1 · Part 2 | Code (byte table) |
| daydreaming: deleting tokenization | [00:22:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=1367s) | S1 · Part 2 | Concept |
| Byte Pair Encoding (BPE) algorithm walkthrough | [00:23:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s) | S1 · Part 4 | Concept |
| starting the implementation | [00:27:02](https://www.youtube.com/watch?v=zduSFxRajkE&t=1622s) | S1 · Part 4 | Concept |
| counting consecutive pairs, finding most common pair | [00:28:35](https://www.youtube.com/watch?v=zduSFxRajkE&t=1715s) | S1 · Part 5 | Code: `get_pair_counts` |
| merging the most common pair | [00:30:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=1836s) | S1 · Part 6 | Code: `merge_pair` |
| training the tokenizer: the while loop, compression ratio | [00:34:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=2098s) | S2 · Parts 1–5 | Code: `train` |
| tokenizer/LLM diagram: a completely separate stage | [00:39:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=2360s) | S2 · Part 6 | Code: `split_text` |
| decoding tokens to strings | [00:42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s) | S3 · Part 2 | Code: `decode` |
| encoding strings to tokens | [00:48:21](https://www.youtube.com/watch?v=zduSFxRajkE&t=2901s) | S3 · Parts 3–5 | Code: `encode` |
| regex patterns to force splits across categories | [00:57:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=3456s) | S3 · Part 10 | Concept |
| tiktoken library intro, GPT-2/GPT-4 regex differences | [01:11:38](https://www.youtube.com/watch?v=zduSFxRajkE&t=4298s) | S3 · Part 10 | Concept |
| GPT-2 `encoder.py` walkthrough | [01:14:59](https://www.youtube.com/watch?v=zduSFxRajkE&t=4499s) | S3 · Part 10 | Concept |
| special tokens, tiktoken handling, GPT-2/GPT-4 differences | [01:18:26](https://www.youtube.com/watch?v=zduSFxRajkE&t=4706s) | S3 · Part 10 | Concept |
| minbpe exercise time | [01:25:28](https://www.youtube.com/watch?v=zduSFxRajkE&t=5128s) | S2 · Part 1 (optional), S3 · Part 10 | Step 1 = code; Steps 2–4 = concept |
| sentencepiece library intro (Llama 2) | [01:28:42](https://www.youtube.com/watch?v=zduSFxRajkE&t=5322s) | S3 · Part 10 | Concept |
| how to set vocabulary size? revisiting gpt.py | [01:43:27](https://www.youtube.com/watch?v=zduSFxRajkE&t=6207s) | **S4 · Part 1** | Concept, then applied in S4 |
| training new tokens, prompt compression | [01:48:11](https://www.youtube.com/watch?v=zduSFxRajkE&t=6491s) | S3 · Part 10 | Concept |
| multimodal tokenization with vector quantization | [01:49:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=6598s) | S3 · Part 10 | Concept |
| revisiting and explaining the quirks of LLM tokenization | [01:51:41](https://www.youtube.com/watch?v=zduSFxRajkE&t=6701s) | S3 · Part 10 | Concept |
| final recommendations | [02:10:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=7820s) | S3 · Part 10 | Concept |

Video time per session: S1 ≈ 35 min, S2 ≈ 8 min, S3 ≈ 85 min (15 before coding, 70 in the last sitting), S4 ≈ 5 min.

The minbpe basic path separates vocabulary training, encoding, and decoding; regex splitting and special tokens are additional features. That separation is why the required project stops at a solid basic tokenizer instead of exact GPT-4 replication.

Do **not** add the GPT-2 124M reproduction video to the required path this month.

---

## If time slips

Preserve this order:

1. Tokenizer correctness and the frozen artifact (Sessions 1–3).
2. BPE model sanity checks and the uncached generator (Session 4).
3. Cached attention and generation (Sessions 6–7).
4. The cache parity suite and injected-bug log (Session 8).
5. One real training run with honest status (Session 5).
6. The three-length benchmark (Session 9).
7. Analysis, report, and reproduction (Sessions 10–11).

Reduce optional work first:

- Skip the per-step diagnostic plot and the profiler capture.
- Skip the fixed-capacity cache correction.
- Use 3 benchmark repeats instead of 5.
- Use a smaller step cap; report "budget exhausted" rather than hiding it.
- Skip the optional bits-per-byte comparison.

Never skip:

- Training merges on the training split only.
- The merge-priority encoding test and the token-ID reload test.
- The tokenizer fingerprint check between model and tokenizer.
- Stepwise logit parity and the three injected-bug detections.
- Synchronized timing and saving raw timings before summarizing.
- Marking each numeric target met or unmet.

## Project B1 completion gate

### Functional gate (all required)

- [ ] Tokenizer tests pass; `tokenizer.json` is frozen and fingerprinted.
- [ ] The BPE GPT is trained with a fixed validation protocol and an honestly stated stopping status.
- [ ] A 200-new-token sample is saved.
- [ ] The cache parity suite passes, including detection of the three injected bugs.
- [ ] Real raw timings exist for 50/200/800 tokens in both modes.
- [ ] Artifacts reload in a fresh process; a mismatched tokenizer is refused.

### Numeric target status (each reported individually)

| Target | Bar | Status |
|---|---|---|
| Model size | ~10M (8–15M) | met / unmet |
| Validation loss | ≤ 1.6 nats/token, BPE units as measured | met / unmet |
| Cache speedup | ≥ 3× at 800 new tokens | met / unmet |
| Attention from memory | < 10 minutes, correct | met / unmet |

### Readiness chain

Move on only when you can explain this chain without notes:

> Text is encoded to UTF-8 bytes, and the frozen tokenizer applies its learned merges in rank order to produce token IDs. Each ID selects an embedding row, and its absolute position selects a position row. In every layer, causal attention lets a position read only itself and earlier positions, and LayerNorm, the feed-forward network, and residual additions act on each token separately. So a position's keys and values at every layer depend only on tokens up to that position, and in eval mode they never change once computed. Generation therefore prefills the prompt once, storing each layer's K and V, then feeds one new token at a time at position `past_length`, attending with the mask `j ≤ P + i` over all stored keys. Uncached generation recomputes every old position at every step; cached generation reads them instead, at the cost of `2·L·B·T·C·s` bytes of memory. The measured speedup is whatever the timed, synchronized benchmark shows, explained by counted work and the fixed cost per call. Loss is reported in nats per BPE token, which is not the same unit as Month 4's nats per character.

If any sentence is memorized but cannot be connected to an equation, tensor shape, or test, revisit the corresponding session.
