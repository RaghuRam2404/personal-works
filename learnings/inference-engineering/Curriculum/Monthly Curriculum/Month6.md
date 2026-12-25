# Month 6 — CS336 Assignment 1: Modern Language Model Basics

## Executive overview

Build a modern decoder-only language model from an assignment specification, demonstrate that its components pass independent tests, and train it on TinyStories using your own tokenizer, loss, optimizer, and training loop.

This is Month 6 alone. Months 7–8 supply context, not extra work: Common Crawl processing, deduplication, scaling-law fitting, distributed training, and the final approximately 100M-parameter model are not required here.

Starting assumption: Months 1–5 are complete. Your message says “done with Month1 to 6,” but also explicitly asks to begin Month 6; this plan follows the latter intent. Nothing below asks you to repeat Month 5 or complete Month 7 early.

Work in order through Sessions 0–13. Each session has a concrete output and a stopping point. A session is a work package, not a calendar day.

### Your starting point

The available daily log ends on December 10, 2026, while Month 5 was in progress. It records completed BPE integration, small and approximately 10M-parameter training runs, checkpointing improvements, and a switch to PyTorch scaled-dot-product attention for memory reasons. Your current statement that the preceding months are complete supersedes that older progress record. The plan does not invent later benchmark scores or hardware. [file:370]

Your existing optimizer lab already contains first/second moments, bias correction, decoupled weight decay, missing-gradient handling, numerical parity checks, and checkpoint continuation. Therefore, Session 9 implements the assignment interface and checks its numerical convention; it does not prescribe another SGD-to-AdamW course. The presence of those notes is evidence of available material, not proof that every exercise has been completed. [file:372]

### What changes from Phase B?

| Earlier work | Month 6 task | Evidence required |
|---|---|---|
| Basic byte-level BPE | Assignment-compatible pre-tokenization, special tokens, deterministic ties, streaming encoding, and practical training | Official tokenizer tests and saved artifacts |
| Library Linear and Embedding | Own parameter-backed implementations | Component tests |
| LayerNorm | RMSNorm | Numerical tests and explanation |
| Learned absolute positions, if used | RoPE on attention queries and keys | Rotation tests and attention tests |
| Ordinary feed-forward sublayer | SwiGLU with parameter-aware inner width | Shape and numerical tests |
| Library cross-entropy | Numerically stable own loss | Extreme-logit and official tests |
| Library AdamW | Own Optimizer subclass matching the pinned handout | State, update, and resume tests |
| Working training script | Testable data batching, scheduler, clipping, checkpointing, and controlled experiment | Reproducible TinyStories run |

These are the components specified in the current linked assignment handout. They are not a claim that one small architecture exactly reproduces every Llama, Qwen, or DeepSeek design. [web:382]

## 1. Edition, rules, and scope decisions

### 1.1 Resolve the course-edition mismatch first

The curriculum points to the archived Spring 2024 course. However, the linked assignment repository has later revisions: its README still says Spring 2025, while its changelog contains 2026 releases. In particular, the changelog identifies RoPE and SwiGLU additions in the 2025 release, subsequent RoPE fixes, and a later AdamW update-order correction. The current leaderboard is labeled Spring 2026. Do not mix a 2024 PDF, later tests, and a current leaderboard protocol. [web:378][web:380][web:383][web:381]

Decision for this learning plan: use a single pinned checkout of the linked assignment repository that includes the requested RoPE + RMSNorm + SwiGLU specification. Use its handout, adapters, fixtures, and tests together. Record the commit hash locally. Do not call this “unaltered Spring 2024 Assignment 1.”

Research date: December 25, 2026. The sources below describe the repository as retrieved on that date. Upstream files and public submission rules can change; your pinned checkout is the source of truth for implementation details.

### 1.2 “From scratch” is stricter than Month 5

The handout broadly disallows definitions from `torch.nn`, `torch.nn.functional`, and `torch.optim` except `Parameter`, container/module classes, and the Optimizer base class. It separately explicitly instructs use of `torch.nn.init.trunc_normal_` for initialization. Follow explicit handout permissions rather than guessing from the broad summary. Ordinary tensor operations and autograd remain available. [web:382]

Consequences for the submitted core path:

- Implement Linear and Embedding; do not call their packaged equivalents.
- Implement RMSNorm, SiLU/SwiGLU, softmax, attention, and cross-entropy yourself.
- Do not use `torch.nn.functional.scaled_dot_product_attention` in the required attention implementation, even if it helped your previous model fit in memory.
- Implement AdamW, global gradient clipping, and the learning-rate function yourself.
- Use the supplied tests/adapters to validate your code; do not modify assertions, fixtures, or tolerances to obtain a pass.
- Keep old Phase B code as a conceptual reference and regression baseline, not a reason to bypass assignment requirements.

The archived course permits AI for high-level conceptual and low-level programming questions, but prohibits using it directly to solve assignment problems. It also restricts consulting existing implementations unless explicitly authorized. Follow the applicable pinned handout and course policy. This document supplies a learning sequence and questions, not completed assignment solutions. [web:378]

### 1.3 Three separate completion statuses

| Status | Meaning |
|---|---|
| Month 6 learning core | Required implementations/tests, real TinyStories training, one bounded controlled experiment, reproducible report |
| Full pinned assignment | Every written problem, dataset experiment, ablation, and other required deliverable in that exact edition completed |
| Public leaderboard | A separately rule-compliant entry submitted to an appropriate currently accepting public table |

Do not label the first status as the second or third. The core is intentionally narrower than completing every expensive experiment in the full handout. Any omissions must appear in an assignment coverage checklist.

### 1.4 The leaderboard is not a TinyStories upload

As retrieved, the public leaderboard requires OpenWebText-only training, a maximum 45-minute run on a single B200, and a pull request with measured validation loss, a learning curve with wall-clock time, and an explanation. It gives instructions for non-Stanford submissions and additional verification for top entries. These are not the same experiment as the TinyStories learning core. [web:381]

Preserve “submit to the leaderboard” as a visible curriculum objective. Session 13 gives a conditional submission path. Do not rent a B200 by default, post a TinyStories result into an OpenWebText table, or imply that an older 2025 table automatically accepts a new entry. If you cannot meet the applicable public rules, record “not submitted — rule/resource constraint” and keep this original objective outstanding.

## 2. Workload and pacing

Planning budget, not a promise: approximately 43–59 focused hours for the core, plus 8–12 hours of debugging buffer. Tokenizer processing and training runtime are additional and hardware-dependent. Full-assignment experiments and leaderboard preparation are outside that budget.

At 8 focused hours/week, the core alone is roughly 5.5–7.5 weeks before buffer. At 12 hours/week, it is roughly 3.5–5 weeks. “Month 6” is a curriculum stage, not a requirement to fit an implementation-heavy university assignment into 30 days. Stanford explicitly describes this as a minimal-scaffolding, implementation-heavy course. [web:378]

Your logs show many 30–90-minute weekday sessions and longer weekend sessions. Split each work package into: one conceptual sitting, one implementation sitting, and one testing/explanation sitting. Do not reserve all progress for an uninterrupted four-hour block. [file:370]

| Session | Topic | Proposed active hours | Stop artifact |
|---|---|---:|---|
| 0 | Pin the specification and map prior work | 1–2 | Version manifest and coverage map |
| 1 | Tokenizer contract and boundary rules | 2–3 | Tokenizer compatibility checklist |
| 2 | BPE training correctness and bounded efficiency | 4–6 | Passing trainer tests and saved merges |
| 3 | Encoding, special tokens, and dataset artifacts | 3–4 | Tested tokenizer and token-ID datasets |
| 4 | Linear, Embedding, initialization, RMSNorm | 3–4 | Passing primitive tests |
| 5 | SwiGLU and parameter accounting | 2–3 | Tested feed-forward module |
| 6 | RoPE from geometry to implementation | 4–5 | Rotation tests and explanation |
| 7 | Own causal attention and decoder integration | 4–6 | Passing block/model tests |
| 8 | Stable softmax and cross-entropy audit | 2–3 | Passing loss tests |
| 9 | AdamW implementation and numerical contract | 3–4 | Passing optimizer tests |
| 10 | Scheduler, clipping, batching, and resume | 4–5 | One trustworthy training step |
| 11 | TinyStories pilot and main run | 3–5 | Measured learning curves and checkpoint |
| 12 | One controlled experiment | 3–4 | Comparable curves and limited conclusion |
| 13 | Audit, report, and leaderboard decision | 2–5 | Reproducible final package |

### Operating loop

1. Predict the result of a small example before coding.
2. Read the corresponding handout section.
3. Draw the data shapes or state transition on paper.
4. Implement your own attempt.
5. Connect its adapter and run targeted tests.
6. Explain what passed, what the test does not prove, and why the component exists.
7. Write a three-line daily-log entry: finished artifact, unresolved question, next concrete action.

If blocked for 45–60 minutes, reduce to a tiny example and identify whether the problem is mathematical, shape-related, numerical, or interface-related. Ask for a hint about that gap, not an entire finished implementation.

## 3. Ordered learning materials

The handout is the spine. Additional papers are short targeted references, not extra courses to finish first.

| When | Material | Read for |
|---|---|---|
| Session 0 | [Assignment repository](https://github.com/stanford-cs336/assignment1-basics), its README and CHANGELOG | Setup, pinning, known specification changes |
| Throughout | [Assignment handout](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf), then the local pinned copy | Required interfaces, equations, written tasks, experiments |
| Throughout | Local `tests/adapters.py` and supplied tests | Input/output contracts and independent validation, not implementation templates |
| Sessions 1–3 | Handout: tokenizer training, tokenizer API, and experiments | Regex, special boundaries, ties, streaming, data artifacts |
| Session 4 | [RMSNorm paper](https://arxiv.org/abs/1910.07467), introduction and normalization definition | What changes from LayerNorm and what does not |
| Session 5 | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), GLU variants and parameter-matched comparison | Gating and SwiGLU width |
| Session 6 | [RoFormer](https://arxiv.org/abs/2104.09864), rotary-position construction | Two-dimensional rotations and relative-position dependence |
| Session 9 | Your `learning-notes/adam-and-adamw-from-sgd.md` and `learning-notes/adam-adamw-lab.py` | Brief refresher and numerical conventions; no full repeat |
| Sessions 10–12 | Handout: training, data loading, checkpointing, and experiments | Training-system requirements and honest measurements |
| Session 13 | [Public leaderboard](https://github.com/stanford-cs336/assignment1-basics-leaderboard) | Recheck current data, hardware, runtime, and submission requirements |

Use the [archived course site](https://cs336.stanford.edu/spring2024/) for historical context, not as the implementation authority for a later checkout. You do not need to watch an entire CS336 lecture series before starting. [web:378][web:383]

## 4. Sessions — follow top to bottom

### Session 0 — Pin the specification and map prior work

Objective: know exactly which problem you are solving before writing new code.

Predict first:

- What changes when the grader expects different weight layouts or RoPE pairing?
- Which previous components used library operations the new assignment forbids?
- What is the difference between reusing understanding and submitting an incompatible old implementation?

Steps:

1. Preserve the final Month 5 repository/checkpoint. Start a separate assignment checkout or clearly isolated project.
2. Record `git rev-parse HEAD`, Python/PyTorch versions, dependency lock, local handout filename/version, and hardware.
3. Follow the checkout README to create the environment. The retrieved README uses `uv` and `uv run pytest`. [web:380]
4. Run test collection, then the initial suite. Expected unimplemented adapters are not a broken installation; an import failure is.
5. Read the handout overview and permitted-operations section.
6. Create `assignment_coverage.md`: one row per problem, tagged core / full-assignment extension / leaderboard, with status not started / implemented / tested / written up.
7. Map old BPE, attention, model, scheduler, and checkpoint work to the new contracts.
8. Declare the starting device and available active/runtime budget. Do not infer a current GPU from a past rental.

Assignment: write `month6_manifest.md` and the coverage map. Mark the current source edition explicitly.

Exit: test collection works; the repo is pinned; you can explain what must change. Stop before implementing a new tokenizer from memory.

### Session 1 — Specify the tokenizer upgrade

Objective: translate Month 5 BPE knowledge into the exact CS336 contract.

Read: handout tokenizer sections and relevant adapters/tests.

The assignment requires the provided regex pre-tokenization, treats special-token boundaries deliberately, and breaks equal-frequency merge ties by the lexicographically greater byte-pair. A tie policy that was acceptable for your personal Month 5 tokenizer may fail these tests. [web:382][web:383]

Steps:

1. List your old tokenizer's supported behavior; do not rewrite already-correct byte handling without a reason.
2. Explain the provided regex using a few contractions, spaces, punctuation, and numbers. Use the specified `regex` package/pattern rather than substituting Python `re` syntax casually.
3. Draw separate stages: recognize special boundaries → pre-tokenize ordinary spans → bytes → merges.
4. Work through a pair-frequency tie by comparing byte sequences, not newly assigned integer IDs.
5. Distinguish special tokens present in the vocabulary from text allowed to merge during training.
6. Document how special tokens are recognized during encoding, including overlapping token spellings if covered by the pinned tests.
7. Plan artifacts that preserve exact token IDs, byte values, merge order, and special-token IDs.

Assignment: build tiny test inputs for whitespace, contractions, non-ASCII text, ties, and `<|endoftext|>` boundaries. Record expected behavior before implementation.

Questions:

- Why must BPE not learn a pair across a pre-token boundary?
- Why is “remove a special token by concatenating its neighbors” different from splitting at it?
- Why is byte-level representability not the same as equally efficient tokenization across languages?

Exit: the new tokenizer contract is written, including every difference from Month 5. No full-corpus run yet.

### Session 2 — Correct BPE training, then make it practical

Objective: pass the trainer tests and avoid a naive full-corpus performance trap.

Steps:

1. Implement or adapt your own trainer from the pinned specification, including byte vocabulary, special tokens, pre-token boundaries, pair counts, ties, and ordered merges.
2. Validate tiny hand-checkable examples before increasing data size.
3. Wire the training adapter and run the relevant official tests. Use test names collected from your checkout rather than guessed names.
4. Start with a small debug corpus from the training split only.
5. Profile or time the dominant part of tokenizer training: pre-tokenization, repeated scanning, pair-statistics maintenance, or Python object overhead.
6. Represent repeated pre-tokens with counts where appropriate. Investigate efficient pair-count updates only as needed; do not run a whole-corpus scan for every merge without estimating runtime first.
7. If using parallel pre-tokenization, respect document/special-token boundaries and account for process startup and memory. Multiprocessing is an option, not a mandatory separate project.
8. Train the required TinyStories tokenizer with maximum vocabulary 10,000 and the specified end-of-text token. This is the handout's TinyStories setting, not Month 5's small proposed vocabulary. [web:382]
9. Save vocabulary and merges, elapsed time, dataset identity, and a defensible memory observation. If only process RSS was measured, do not call it total multi-process memory.
10. Inspect the longest learned token and explain whether it looks plausible.

Assignment: tokenizer-training tests, serialized vocabulary/merges, and a short timing/memory note.

Questions:

- Which pair statistics change after a merge?
- Why can counting duplicate pre-tokens once with a frequency matter?
- What fraction of runtime is pre-tokenization versus merging in your implementation?

Exit: official trainer correctness tests pass and a real tokenizer artifact exists. If only a subset was feasible, label that explicitly; do not claim the full dataset task is done. Leave incremental-heap perfection and another tokenizer language implementation out of scope.

### Session 3 — Encode, stream, and produce token-ID datasets

Objective: finish a reliable tokenizer and its training-data interface.

Read: pinned tokenizer API, streaming requirements, and TinyStories data instructions. The handout requires `encode`, `decode`, and lazy `encode_iterable`. [web:382]

Steps:

1. Implement encoding using learned merge priorities, not new input frequencies.
2. Preserve special-token handling and the byte reconstruction policy.
3. Save/reload the tokenizer and verify exact ID identity, not only decoded-text similarity.
4. Implement the assignment's iterable-encoding contract without loading an entire large file into a Python list.
5. Do not assume arbitrary chunk splits preserve tokenization: a split can bisect a special token, regex span, or merge opportunity. Read the pinned contract/tests; document whether iterable strings are independent text units or whether boundary state must be retained. Add boundary-focused tests for your chosen supported input contract.
6. Download the README's TinyStories training and validation files. Keep them separate; learn vocabulary/merges only from training text. [web:380]
7. Encode to a binary integer format with a matching metadata file: tokenizer ID, input identity, vocabulary size, dtype, token count, and special-token policy.
8. Choose a dtype that can represent every vocabulary ID; use a wider tensor dtype such as `long` at embedding/loss boundaries as required by the implementation.
9. Use a memory map or equivalent bounded-memory access when appropriate; do not require the entire token corpus on the GPU.
10. Measure bytes/token on one fixed excerpt and verify decoded examples, including Tamil, emoji, whitespace, and end-of-text markers.

Assignment: official tokenizer tests pass; training/validation token files and metadata reload correctly.

Questions: Why can `encode('hello') + encode(' world')` differ from `encode('hello world')`? What does your streaming API promise? Why does losing the tokenizer artifact invalidate the meaning of model embedding rows?

Exit: downstream model work consumes immutable, identified token datasets. Do not change tokenizer merges halfway through the main run.

### Session 4 — Linear, Embedding, initialization, and RMSNorm

Objective: implement the small parameter-backed primitives required by the grader.

Read: handout architecture primitives; RMSNorm paper's definition only initially.

Steps:

1. Implement own bias-free Linear with the weight layout required by the adapter. Draw shapes for one token and a batched sequence.
2. Implement Embedding through indexing into your own parameter table.
3. Apply the handout's explicit initialization recipes, including its permitted truncated-normal helper. Do not silently carry over your Month 5 initialization. [web:382]
4. Before coding RMSNorm, compare on paper: LayerNorm subtracts a feature mean; RMSNorm rescales using root mean square without that centering step. The learned gain still matters. [web:384]
5. Follow the handout's accumulation/casting guidance: square and reduce in float32 where specified to avoid reduced-precision overflow, then return the required dtype. [web:382]
6. Check zero input, large-magnitude input, arbitrary leading dimensions, device, parameter registration, and gain initialization.
7. Wire and run primitive adapters/tests independently.

Assignment: three tested modules and one page of shape/normalization notes.

Questions: Which axis is normalized? Does RMSNorm guarantee zero mean? Is its gain a scalar or a feature vector? Why are tokenwise normalization statistics compatible with autoregressive inference?

Exit: component tests pass. No kernel optimization, fusion, or RMSNorm backward derivation required this month.

### Session 5 — SwiGLU and honest parameter accounting

Objective: replace the old feed-forward sublayer with a tested gated version.

Read: handout FFN section and the GLU paper's variant definitions. SwiGLU uses a SiLU-transformed branch multiplied elementwise by another learned branch, followed by an output projection; this is not merely renaming GELU. [web:385][web:382]

Steps:

1. Draw input, gate branch, value branch, elementwise product, and output projection, labeling each dimension.
2. Implement SiLU from permitted tensor operations and then the gated FFN.
3. Explain why this sublayer has three weight matrices rather than the ordinary two.
4. Derive the parameter count in terms of model width and inner width.
5. Explain the assignment's approximately `8/3 × d_model` inner width and hardware-friendly rounding relative to an ordinary `4 × d_model` FFN. Use the exact dimension demanded by tests/configuration rather than an arbitrary rounding rule. [web:382]
6. Pass the official component tests and check gradients reach all three projections.

Assignment: tested SwiGLU and a small analytical-versus-measured parameter-count table.

Questions: Is the SiLU gate bounded between zero and one? Why is comparing two FFNs at the same inner width not necessarily a parameter-matched comparison? Which part mixes token positions?

Exit: you can draw and count the module without consulting a completed implementation. Do not conduct a broad activation-function sweep.

### Session 6 — RoPE: geometry, convention, and tests

Objective: understand rotary positions well enough to debug the implementation yourself.

Read: handout RoPE section first; use RoFormer for the geometric explanation. RoPE rotates query/key feature pairs so their dot product incorporates relative position. It is not an additive learned position table. [web:386][web:382]

Steps:

1. Rotate one two-component vector on paper and verify its Euclidean norm is preserved.
2. Work out how the angle changes with position and feature-pair index.
3. Explain, using two rotations, why a query/key dot product depends on their positional difference.
4. Identify the exact coordinate-pair convention in the pinned handout/tests. Adjacent-pair and split-half layouts cannot be mixed without the corresponding reordering.
5. Implement the prescribed rotation with explicit position inputs and broadcasting across batch/head dimensions.
6. Store fixed trigonometric data as buffers or construct it deterministically as permitted; it is not a learned parameter.
7. Rotate Q and K at the required point, not V by habit.
8. Test position zero, nonzero offsets, norm preservation, multiple leading dimensions, and dtype/device behavior.
9. Run official RoPE tests before integrating the whole model. Later handout versions fixed RoPE errors, which is why pinning matters. [web:383]

Assignment: tested rotary module plus a paper sketch for a short two-position example.

Questions: What makes position information relative in the attention score? What does theta control? Does computing rotations beyond the training context prove the model will generalize there? How would position offsets matter for your old KV cache?

Exit: official tests pass and you can explain the geometry. Do not add long-context scaling schemes or rebenchmark 800-token caching.

### Session 7 — Own causal attention and modern decoder

Objective: connect the pieces without hiding attention inside a packaged implementation.

Steps:

1. Draw the tensor ledger: tokens `[B,T]`, hidden states `[B,T,D]`, Q/K/V with explicit head axes, attention scores `[B,H,T,T]`, merged output `[B,T,D]`, and logits `[B,T,V]`.
2. Implement own scaled dot-product attention from permitted tensor operations. Use a stable own softmax; complete its targeted numerical tests now, then audit it with the loss in Session 8.
3. Apply scaling, the causal mask, and RoPE according to the pinned spec. Do not rotate twice or mask with a finite placeholder that leaks probability in an extreme case.
4. Implement your multi-head projection/split/merge contract and run attention tests.
5. Assemble the specified pre-norm residual blocks, final RMSNorm, embedding, and vocabulary projection.
6. Remove the old additive learned positional table if replacing it with RoPE. Do not leave both position systems active unintentionally.
7. Follow the handout on biases, weight tying, dropout, normalization placement, and initialization. Do not add “modern” extras from another model family without a requirement.
8. Pass block and complete-model adapters/tests.
9. Add a causality test: change future input tokens and verify earlier logits do not change under deterministic evaluation.
10. Confirm all intended parameters receive gradients on a short batch.

Assignment: a modern Transformer LM plus a shape diagram and architecture config.

Questions: What mixes information across time? What is applied independently per token? Where does the residual path bypass a transformation? What would silently tying the output weights change?

Exit: the no-cache forward model passes official architecture tests. Keep Month 5 caching separate; porting it to the new architecture is optional after core completion, not a blocker here.

### Session 8 — Stable cross-entropy and softmax audit

Objective: compute the intended loss without overflow or a packaged cross-entropy call.

Steps:

1. Explain why cross-entropy for integer next-token targets can be computed directly from logits without constructing a dense one-hot target.
2. Derive a stable log-normalizer on paper, including why subtracting the maximum does not change the result.
3. Implement the handout's loss and exact reduction contract.
4. Check large positive/negative logits, uniform logits, single-example batches, and token-ID gathering.
5. Verify the input/target one-token shift; do not shift twice because another library's model API did so.
6. Connect the official loss adapter and run its tests, plus your softmax tests.
7. Confirm a tiny model can reduce loss on one fixed batch before any full dataset run.

Assignment: passing stable-loss tests and a short numerical-stability explanation.

Questions: Why is taking `log(softmax(logits))` literally less robust than a stable log-domain expression? What should uniform vocabulary predictions yield? Why do loss units depend on the tokenizer?

Exit: extreme-logit tests remain finite for finite appropriate inputs and the tiny-batch loss decreases. Test inputs are synthetic fixtures, not reported training evidence.

### Session 9 — AdamW from the pinned contract

Objective: own the optimizer implementation, state, and numerical update convention.

Read: handout AdamW section; selectively revisit your optimizer notes/lab.

Your existing lab shrinks old weights before the adaptive update and compares against PyTorch. The assignment changelog records an AdamW decay-order correction. Other algebraic arrangements can also change the effective placement of epsilon. Compare the exact handout recurrence and fixtures before assuming an old implementation is numerically identical. [file:372][web:383]

Steps:

1. Write a state table per parameter: step counter, first moment, second moment, and relevant hyperparameters.
2. Explain first/second moments, bias correction, epsilon, and decoupled weight decay in your own words.
3. Trace two or three supplied gradients on a scalar by hand using the pinned recurrence.
4. Implement an Optimizer subclass supporting the required parameter groups/state behavior, without calling packaged AdamW.
5. Avoid recording parameter updates in autograd.
6. Verify `grad=None` handling and distinguish it from an explicit zero gradient tensor.
7. Implement the official optimizer adapter and run its tests.
8. Save/reload state and confirm a fixed next update matches uninterrupted execution.
9. If comparing to PyTorch in an auxiliary diagnostic, do so only where permitted; it is not a substitute for the official numerical contract or an imported solution.

Assignment: passing optimizer tests, a short scalar trace, and a note on decay/update order.

Questions: Why are zero-initialized moment estimates corrected? Does a zero current gradient erase optimizer history? Why are coupled L2 and decoupled decay different with adaptive normalization? Why can weights-only restoration change the next update?

Exit: official optimizer and continuation tests pass. Do not repeat the whole regression optimizer lab unless a specific concept remains unclear.

### Session 10 — One trustworthy training step

Objective: integrate batching, scheduling, clipping, checkpointing, and accounting.

Read: pinned training/data/checkpoint sections.

Steps:

1. Implement next-token batch sampling from the token array, including the final valid start index and CPU/GPU transfer.
2. Implement the prescribed warm-up plus cosine learning-rate schedule. Test step zero, warm-up end, decay end, and post-schedule behavior against the spec.
3. Implement global L2 gradient clipping over all relevant parameter gradients, not separate clipping of each parameter. Handle absent gradients. [web:382]
4. Define the update order explicitly: obtain batch, clear gradients, forward/loss, backward, clip, scheduled optimizer update, log.
5. Start with a numerically simple precision path; use AMP only if needed and supported by your hardware. If using gradient scaling, unscale before clipping, and preserve scaler state. Do not let an AMP detour replace core correctness.
6. Implement assignment checkpoint save/load, including model, optimizer, and completed step. Add configuration, tokenizer/data identity, RNG state, and sampler position/generator state where needed for faithful continuation. [web:382]
7. Compare a short uninterrupted deterministic CPU run with a split-and-resume run on the same batches. Check the next loss, parameters, moment state, and learning rate.
8. Run official scheduler, clipping, batching, and checkpoint tests from the pinned checkout.
9. Log step, train loss, validation loss when measured, learning rate, gradient norm, batch/sequence sizes, tokens seen, and elapsed time. Synchronize device work appropriately when measuring GPU throughput, using the timing discipline learned in Month 2.
10. Account for parameters, gradients, optimizer state, and major activation terms for your chosen shape, following applicable written accounting problems. Distinguish persistent state from sequence-dependent attention intermediates. Do not call a rough activation estimate an exact allocator measurement.

Assignment: a tiny end-to-end trainer that resumes correctly, plus a resource-accounting page.

Questions: Why clip one global norm? Why can matching weights but different RNG states diverge after resume? Is a learning-rate schedule indexed by optimizer steps or microbatches in your script? What additional state is required if those differ?

Exit: all required component tests pass and a tiny integrated training run resumes correctly. Do not start a long run while a small reproducibility test is failing.

### Session 11 — TinyStories pilot, then the main run

Objective: produce a measured, interpretable training result without a hidden compute commitment.

#### Choose and label a resource track

The retrieved handout recommends vocabulary 10,000, context 256, model width 512, FFN width 1344, four layers, sixteen heads, and RoPE theta 10,000. Its standard TinyStories target is validation loss at most 1.45 at roughly 327,680,000 processed tokens. It also supplies a low-resource CPU/MPS path of roughly 40M tokens with a relaxed target of 2.00. These are conditions from that handout, not performance guaranteed on your hardware. Recheck them against the local pinned copy. [web:382]

| Track | Purpose | Reporting requirement |
|---|---|---|
| Standard handout | Follow its recommended configuration/token budget and evaluate its target | Report actual tokens, config, validation protocol, best loss, and target met/unmet |
| Handout low-resource | Follow its applicable CPU/MPS adaptations | Label the relaxed target and actual reduced budget |
| Smaller learning adaptation | Reduce width/layers/data budget when resources require it | Label as adapted; neither official numeric target automatically transfers |

Count your actual parameters. Do not equate this model with the approximately 100M Phase C project, and do not infer parameter count from an old log or an approximate description.

Steps:

1. Run 100–200 representative pilot steps after warm-up; include periodic validation/checkpoint overhead in a realistic total-runtime estimate.
2. Confirm dataset dtype, target shift, document markers, device placement, and finite loss/gradients.
3. Inspect sample output and verify a single-batch overfit test already passed.
4. Choose track and maximum compute budget before the main run. Record the estimate; do not purchase compute without an explicit cost decision.
5. Freeze a validation protocol: use the official protocol when claiming an official target; otherwise save fixed validation windows/offsets and label the estimate. Aggregate total NLL divided by scored targets, not unweighted means of uneven batches.
6. Try at most three short learning-rate pilots if no working setting exists. Change one variable at a time; do not launch a broad sweep.
7. Train the selected configuration and log progress versus tokens and wall-clock time.
8. Save best validation and latest resumable checkpoints separately.
9. Generate several short samples with fixed prompts and recorded sampling settings; do not grade quality only by a chosen favorable example.
10. Report numeric-target status honestly. If the run reaches the budget without the target, keep the miss visible and perform one diagnosis, not endless retraining.

Assignment: main checkpoint, config, tokenizer artifacts, raw training/validation log, learning curve, sample text, and runtime/budget note.

Questions: What does “tokens seen” count when data is repeated? Which validation choices affect the measured loss? Is a smaller model missing the standard target necessarily evidence of a coding bug? What did the pilot predict correctly or incorrectly?

Exit: a real training result exists with a reproducible evaluation and explicit track. A smoke run alone does not count as the main experiment.

### Session 12 — One controlled architecture experiment

Objective: learn to make a bounded scientific claim instead of merely collecting a lower loss.

Choose one handout-inspired question, not all of them for the core:

- RMSNorm versus removing normalization.
- Pre-norm versus post-norm.
- RoPE versus no positional embedding.
- SwiGLU versus non-gated SiLU with approximately matched parameter count.

These are experiments in the handout. Completing one is the learning-core requirement here; the remaining official experiments stay explicitly outstanding for full-assignment completion. [web:382]

Steps:

1. Write the hypothesis before running anything.
2. Use your correct baseline implementation and change only the chosen architectural factor.
3. Match data split, tokenizer, batch/context, token budget, seed policy, evaluation windows, and precision. Record parameter-count differences; matching all tensor values is impossible when shapes change, but comparable initialization policy is still required.
4. Use a short shared experiment budget distinct from the main full run. Compare baseline and variant at that same budget; do not compare a long baseline with a short variant as though compute were matched.
5. Record learning curves, any divergence, and samples if informative.
6. Explain whether hyperparameters were fixed or retuned. A failed variant at one learning rate is not proof the architecture can never work.
7. Limit the conclusion to your dataset, size, budget, and number of seeds.

Assignment: one experiment table/plot and 200–400 words: hypothesis, controls, observation, confounders, conclusion.

Questions: Why might removing normalization change the stable learning rate? What makes an FFN comparison parameter-matched? Does one small run prove superiority across model scales?

Exit: a reader can identify exactly what changed and what the evidence supports. Do not start a scaling-law fit or a multi-GPU experiment.

### Session 13 — Audit, report, and leaderboard decision

Objective: make the completed work reproducible and preserve uncompleted external requirements honestly.

Steps:

1. Run the entire required supplied test suite for your pinned checkout, not just the tests you happened to target. Record skips, failures, and environment limitations explicitly.
2. Finish written answers for core components and resource accounting. Update the complete handout coverage map so no unattempted problem disappears.
3. In a fresh process, restore tokenizer/config/model and reproduce validation and generation.
4. Demonstrate a checkpoint continuation and explain which states make it work.
5. Write a concise architecture comparison: Phase B component → Month 6 replacement → purpose → evidence.
6. Finish the report and oral checks below.
7. Inspect the current public leaderboard rules, including external-student submission destination and verification requirements. [web:381]
8. If you choose the public track, treat its OpenWebText tokenizer/data, prescribed hardware/time limit, and training/evaluation run as an additional separately budgeted experiment. TinyStories loss does not qualify.
9. Prepare the required reproducible code/learning curve/description and submit only a genuinely compliant result. A draft submission is not a submitted or accepted entry.
10. If rules, funding, or availability block submission, record the exact blocker and leave that objective outstanding. Do not let leaderboard chasing prevent learning-core closure.

Assignment: reproducible final package, test summary, coverage map, and leaderboard status: not attempted / blocked / ready / submitted / merged, as appropriate.

Exit: your implementation, measurements, and completion claims agree.

## 5. Acceptance checklist and handoff

### Month 6 learning core

- [ ] Repository commit, local handout, environment, and dependency lock recorded.
- [ ] Tokenizer trainer obeys regex/special-token/tie rules and passes official tests.
- [ ] Encoding, decoding, persistence, and required iterable API pass their tests.
- [ ] TinyStories train/validation artifacts are separate and identified.
- [ ] Own Linear, Embedding, RMSNorm, SwiGLU, RoPE, attention, and model pass architecture tests.
- [ ] Own stable loss, AdamW, scheduler, clipping, batching, and checkpointing pass tests.
- [ ] Tiny integrated model trains and deterministic resume works.
- [ ] A real main TinyStories run has measured learning curves and generated samples.
- [ ] Resource track, token budget, evaluation protocol, and target status are visible.
- [ ] One controlled architecture experiment is complete.
- [ ] Resource accounting is written and reconciled with actual parameter counts.
- [ ] Fresh-process reload and reproduction succeed.
- [ ] Full-suite result and full-handout coverage map disclose remaining tasks.
- [ ] Public leaderboard status is explicit; submission is not falsely implied.

### Numeric targets — do not silently substitute

Use the target from your chosen pinned handout and resource track. The researched handout's standard TinyStories target is ≤1.45 nats/token; its low-resource adaptation raises that target to 2.00. Neither is the earlier TinyShakespeare ≤1.6 target. Changing the tokenizer or validation protocol also changes what is comparable. [web:382]

A valid implementation with a missed training target can finish the implementation portion; it does not satisfy the unmet performance target. A reduced project path is an explicit adaptation, not full official assignment completion.

### Minimal final package

```text
month6/
  month6_manifest.md
  assignment_coverage.md
  implementation/              # or the package layout required by your checkout
  tests/                       # supplied tests plus clearly separated own tests
  artifacts/
    tokenizer_vocab_and_merges
    dataset_metadata.json
    config.json
    best_checkpoint
    latest_checkpoint
  results/
    training_log.csv
    validation_protocol.md
    learning_curve
    ablation_comparison
    samples.txt
  report.md
```

This is a deliverable map, not an instruction to spend a session reorganizing packages. Keep large datasets and checkpoints out of an ordinary public git history unless you deliberately use appropriate artifact storage.

### Report outline: two to four pages, excluding logs

1. Pinned assignment identity and completion scope.
2. Tokenizer specification, training cost, and artifact compatibility.
3. Modern architecture, shapes, parameter count, and initialization.
4. Numerical correctness and test summary.
5. Training configuration, dataset/token budget, validation protocol, and results.
6. Controlled experiment and limitations.
7. Resume/reproduction instructions.
8. Outstanding full-assignment tasks and leaderboard status.

### Month 7 handoff only

Carry forward a tested model/config/tokenizer/trainer, a dataset-to-token interface, measured single-device training cost, and your validation harness. Do not implement Common Crawl extraction, quality classifiers, MinHash, scaling laws, DDP, GQA, or a 100M run to close this month. They remain later objectives in your supplied overall plan.

## 6. Month 6 glossary

### Tokenization and dataset engineering

| Term | Working definition | Evidence you should be able to show |
|---|---|---|
| Pre-tokenization | Initial regex-based splitting that constrains BPE merge regions | A regex-split example |
| Special token | Reserved sequence with explicitly handled semantics | End-of-text handling test |
| Document boundary | Delimiter between training documents or stories | No cross-boundary merge case |
| Lexicographic tie-break | Comparing equal-frequency candidate byte-pairs by the prescribed ordering | A hand-worked tie |
| Merge rank | Priority assigned to a learned merge for encoding | An encoding example that differs from fresh-frequency merging |
| Streaming encoding | Producing IDs without materializing the full dataset in memory | Iterable test and documented boundaries |
| Token artifact | Vocabulary, merges, and metadata needed to reproduce IDs | Save/reload identity test |
| Memory map | File-backed access to array data without loading all of it eagerly | Token-batch loader |
| Token budget | Total processed training tokens, including repeated examples | Batch × context × steps calculation |
| Validation leakage | Allowing held-out information to improperly influence fitting | Training-only tokenizer provenance |

These are the tokenizer/data contracts developed in the assignment's BPE, encoding, and training sections. [web:382]

### Architecture

| Term | Working definition | Explain it through |
|---|---|---|
| RMS | Square root of mean squared feature values | A small vector |
| RMSNorm | Feature-wise root-mean-square rescaling with learned gain | Comparison with LayerNorm |
| Accumulation dtype | Precision used for intermediate reductions/arithmetic | Norm computation under reduced precision |
| SiLU / Swish | Activation equal to input multiplied by its sigmoid | Its distinction from a sigmoid gate alone |
| GLU | Elementwise gating of one projected branch by another | A two-branch drawing |
| SwiGLU | SiLU-gated feed-forward construction | Three projection matrices |
| FFN inner width | Hidden size inside the feed-forward sublayer | Parameter-count derivation |
| RoPE | Position-dependent rotations of query/key feature pairs | A two-dimensional rotation |
| Rotary base / theta | Constant controlling the spread of rotation frequencies | Pair index versus frequency |
| Relative-position dependence | Attention score dependence on positional differences | Two rotated vectors' dot product |
| Head dimension | Width of an individual attention head | D divided by head count |
| Pre-norm | Normalization before a residual sublayer's transformation | Block diagram |
| Bias-free projection | Linear transform without an additive bias parameter | Stored weights and output shape |
| Registered buffer | Module tensor state not treated as a trainable parameter | Fixed rotary tables |
| Initialization | Starting distribution/values of model parameters | The pinned handout's recipes |

RMSNorm, gated FFN variants, and rotary positions come from distinct architectural ideas; understanding their roles is more useful than grouping them under one model-family label. [web:384][web:385][web:386]

### Optimization and numerical correctness

| Term | Working definition | Explain it through |
|---|---|---|
| Logit | Unnormalized vocabulary score | One next-token output row |
| Log-normalizer | Logarithm of the sum of exponentiated scores | Stable cross-entropy derivation |
| Negative log-likelihood | Negative log probability assigned to a target | One observed next token |
| Reduction | How element losses become a reported scalar | Total loss divided by scored targets |
| First moment | Exponential moving estimate of gradients | Adam state trace |
| Second moment | Exponential moving estimate of squared gradients | Adam denominator |
| Bias correction | Correction for zero-initialized moving averages | Early optimizer steps |
| Decoupled weight decay | Parameter shrinkage separated from adaptive gradient normalization | Difference from adding L2 to gradients |
| Optimizer state | Persistent per-parameter update history | Checkpoint continuation |
| Global gradient clipping | Rescaling gradients using their joint norm | Two-parameter example |
| Warm-up | Initial learning-rate increase | Schedule boundary test |
| Cosine decay | Cosine-shaped reduction between schedule endpoints | Learning-rate plot |
| Epsilon | Small stabilizing constant whose placement affects arithmetic | Exact pinned formula |

The exact optimizer convention, stability rules, schedule, and clipping requirements must come from the pinned handout and tests rather than a remembered library default. [web:382][web:383]

### Experiment and reproducibility

| Term | Working definition | Explain it through |
|---|---|---|
| Adapter | Bridge from a supplied test interface to your implementation | One wired component test |
| Fixture | Known test input/reference artifact | What an independent check provides |
| Ablation | Controlled removal or replacement of a design choice | One Session 12 experiment |
| Parameter-matched comparison | Comparing alternatives at approximately equal parameter count | SwiGLU versus a two-matrix FFN |
| Learning curve | Loss plotted against a declared progress measure | Tokens and wall-clock plots |
| Resume fidelity | Agreement after restoring a stopped run's needed state | Split versus uninterrupted CPU run |
| Artifact provenance | Record connecting weights, config, tokenizer, and data | Manifest and IDs |
| Smoke test | Small run checking that a pipeline functions | Not a final training result |
| Resource track | Explicit standard, low-resource, or adapted experiment conditions | Correct interpretation of numeric targets |
| Leaderboard eligibility | Compliance with that table's dataset, hardware, and time rules | Separate OpenWebText submission checklist |

The public leaderboard's protocol is an additional external contract, not simply another name for passing local tests. [web:381]

## 7. First-principles oral defense

Answer these without notes; use your own implementation to demonstrate a point afterward.

1. What exactly changed between your Month 5 tokenizer and the assignment tokenizer?
2. Why do regex boundaries and special-token boundaries affect learned merges?
3. Why can a correct decoder coexist with an incorrect encoder?
4. How does RMSNorm differ from LayerNorm mathematically and computationally?
5. Why does SwiGLU have three matrices, and how should width be chosen for a fair comparison?
6. How does rotating Q and K inject position information into their dot product?
7. Why is V not automatically rotated too?
8. Does RoPE make long-context extrapolation guaranteed? Why not?
9. What are the shapes of every intermediate in one attention block?
10. Why is stable cross-entropy not just a formatting change to the same naive arithmetic?
11. Which optimizer states are required after a restart?
12. Why does decoupled decay differ from adding an L2 term to adaptive gradients?
13. What changes if weight decay is applied before versus after the adaptive update?
14. Why is global gradient clipping different from independently clipping every tensor?
15. What is one exact schedule boundary case your tests cover?
16. How do you know the model learned rather than merely that the script ran?
17. Which validation loss target applies to your chosen resource track?
18. What conclusion can your one ablation support, and what cannot it support?
19. What is still incomplete in the full pinned assignment?
20. Does your TinyStories experiment qualify for the public OpenWebText leaderboard? What would still be needed?

## 8. Start here

Begin with Session 0 only. Before editing implementations, answer these three diagnostic questions in your daily log:

- Which parts of your current model would violate the assignment's permitted-operations rules?
- Which tokenizer behaviors are missing or different from the required CS336 contract?
- How many focused hours and how much training runtime can you realistically allocate each week?

Then freeze the edition, collect the tests, and work top to bottom. The goal is a model whose architecture, numerical behavior, state transitions, and training evidence you can explain—not another month expanded into an entire systems course.
