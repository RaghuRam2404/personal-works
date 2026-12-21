[← Month 5 overview](<../Month5.md>) · [← Session 10](<Month5CurrSession10.md>)

## Session 11 — Complete Project B1 (4 h 30 min, two sittings)

### The story of this session

Session 10 ended with every piece of Project B1 in place: a frozen BPE tokenizer, an ~11M-parameter GPT trained on it (11,425,280 parameters in the 6-layer, `C = 384` configuration), two generators that Session 8 proved compute the same logits, raw timings at 50, 200 and 800 new tokens, and `notes/session-10-analysis.md` explaining them. But those pieces were built over eleven sessions, in notebooks and shells that still hold state, and the tests live in seven separate files written across Sessions 1–8. "It works on my machine, in this session" is not the same as "it works".

This session turns the pieces into a finished project. **Reproducible** means someone else, or you in three months, can rebuild every result from the saved files and written instructions alone, with no memory of how you got there. So you reload everything in a new Python process, rerun every test in one go, regenerate a saved sample, rerun one benchmark pair, and only then write the README and the report.

There are three traps. First, a notebook can hide state: a tokenizer object or model weights that are in memory but were never loaded from disk. Only a **fresh process** (a new `python` run that starts with nothing in memory) shows whether the saved files are enough. Second, a wrong tokenizer raises no error. The model still produces text, but every ID now means a different token. That is why the tamper test checks that the fingerprint refuses even a one-merge change. Third, "project complete" can hide unmet targets. The overview separates a **functional gate** (does everything work and reload?) from the **numeric targets** (did each number reach its bar?), and you report both, so a missed 1.6 nats/token or a missed 3× stays visible. A fourth trap concerns you, not the code: explaining something with notes open is not the same as rebuilding it without notes. That is why the memory exercise and oral defense sit in their own sitting, ideally on a different day.

**Sitting 1** reproduces, then writes: fresh-process reload with a tamper test, the full test suite, the sample and a greedy parity check, one benchmark pair, then the README, the report and the target status table. **Sitting 2** checks *you* instead of the code: attention from memory in 10 minutes, the 16-question oral defense, then one recorded uncertainty and the `month5-final` tag.

**What you leave with:** `scripts/reproduce.py` and a tamper test that pass in a fresh process, a clean full test run, a reproduced sample and benchmark pair, `README.md`, a one- to two-page `report.md` with a met/unmet table, a timed attention rebuild, a scored oral defense with a review list, and the `month5-final` tag.

### What you should have working at the end

- The tokenizer and model reloaded in a **fresh process** from saved artifacts only, with fingerprint and config compatibility enforced.
- All tests passing from a clean run; a short cached and uncached generation reproduced; one benchmark pair rerun.
- `README.md` with reproduction steps someone else could follow, and a one- to two-page `report.md`.
- A status table marking each original numeric target as met or unmet.
- The 10-minute attention exercise and the 16-question oral defense, both done and recorded.
- A `month5-final` git tag.

### Time plan

| Sitting | Part | What | Type | Minutes |
|---|---|---|---|---|
| 1 | 1 | Reload everything in a fresh process and prove a wrong tokenizer is refused | Coding 30, Testing 10 | 40 |
| 1 | 2 | Rerun every correctness test and regenerate saved outputs | Testing 25, Coding 10 | 35 |
| 1 | 3 | Rerun one benchmark pair to confirm the timings reproduce | Testing | 20 |
| 1 | 4 | Write a README someone else can follow | Coding 15, Deep thinking 20 | 35 |
| 1 | 5 | Write the report | Deep thinking | 50 |
| 1 | 6 | Mark every target met or unmet | Deep thinking | 15 |
| **1** | | **Sitting 1 total** | | **195** |
| 2 | 7 | Write attention from memory in 10 minutes | Coding 10, Testing 15 | 25 |
| 2 | 8 | Defend the project out loud without notes | Deep thinking | 40 |
| 2 | 9 | Record one uncertainty and tag the month | Deep thinking 5, Coding 5 | 10 |
| **2** | | **Sitting 2 total** | | **75** |
| | | **Session total** | | **270** |

The Month 5 overview budgets this session at 2–3 hours. The honest estimate above is higher, mostly because the report (Part 5) draws on ten sessions of notes. If Part 3's rerun disagrees with your table, add time to find out why. If Part 7 fails, the repeat happens on another day and is not counted here.

Sitting 2 can happen on a different day. That is a better test of memory.

### What carries over and what is new

| From earlier sessions | New in this session |
|---|---|
| `load_artifacts` (Session 9) | Run in a fresh process, with a tamper test |
| Tests from Sessions 1–8 | Run together, from a clean state |
| The Session 5 sample, Session 9 table, Session 10 analysis | Reproduced, then gathered into the report |
| Month 4's 15-minute attention rebuild | The Phase B 10-minute target |

### Final package

This maps deliverables to files in your existing `Month 5/` folder. It is not a demand for a new directory layout. Use it as a checklist: every file named in the README and the report should appear here.

```text
Month 5/
  README.md                     reproduction instructions (Part 4)
  report.md                     final report (Part 5)
  bpe/        pairs.py, tokenizer.py, train_tokenizer.py
  gpt/        config.py, model.py, data.py, evaluate.py, train.py, checkpoint.py,
              artifacts.py, generate.py
  benchmarks/ benchmark.py, make_table.py, raw_times.csv, results.csv, per_step.csv
  tests/      test_pairs.py, test_bpe_train.py, test_tokenizer.py, test_generate.py,
              test_evaluate.py, test_attention_cache.py, test_kv_cache.py
  artifacts/  tokenizer.json, model_config.json, train_log.csv, best_checkpoint.pt
  samples/    sample_200_tokens.txt, sample_200_token_ids.json
  notes/      month5-start.md, session-00.md ... session-11.md, bug log, analysis
```

`best_checkpoint.pt` stays out of git. Record its sha256 in the README so a copy can be verified. Without the hash, someone holding a different checkpoint with the same file name has no way to tell.

---

#### Sitting 1 (Parts 1–6): reproduce, then write (195 min)

### Part 1 — Reload everything in a fresh process and prove a wrong tokenizer is refused (40 min: Coding 30, Testing 10)

**Why:** Every result so far was produced in an environment that might have held objects that were never saved. A new Python process starts empty, so if `reproduce.py` works there, the files on disk are enough and nothing depends on leftover notebook state. The tamper test matters for a different reason. A tokenizer that doesn't match the checkpoint never crashes: the model still runs and the text still decodes, but every ID means a different token. Session 9 Part 3 added the fingerprint check to `load_artifacts` to catch exactly this. A check that has never been seen to fail is not yet evidence, so this Part makes it fail on purpose. The completion gate's line "artifacts reload in a fresh process; a mismatched tokenizer is refused" is checked off here and nowhere else.

**What to do:** Write `scripts/reproduce.py` and run it as a **new** Python process (not from a notebook with existing state):

1. Call `load_artifacts("artifacts", device)` from Session 9.
2. Print the tokenizer fingerprint, `vocab_size`, the parameter count, `block_size`, and the checkpoint step. *Why:* each printed value should match a number you already recorded (fingerprint in Session 3, parameter count in Session 4, best step in Session 5). A mismatch means the files on disk are not the ones your results came from.
3. Add a **tamper test** to `tests/`: copy `tokenizer.json` to a temporary directory, change one merge, and check that `load_artifacts` raises the fingerprint-mismatch error. A model must never run silently with the wrong tokenizer. *Why one merge:* it is the smallest change that still makes the tokenizer different. If the fingerprint misses it, it would miss realistic mismatches too. *Rules out:* a fingerprint check that was removed, bypassed, or computed from something that doesn't include the merges.

### Part 2 — Rerun every correctness test and regenerate saved outputs (35 min: Testing 25, Coding 10)

**Why:** Each test file passed when you wrote it, but later sessions changed shared code: `model.py` in Sessions 6 and 7, `generate.py` in Session 7. A change in Session 7 can break a Session 4 test without you noticing, because you were running only the newest file. One run of the whole suite from a clean state is the only proof that every earlier guarantee still holds. The two generation checks go a step further: they show that the code and the saved files together still produce the *exact* outputs you reported, not only outputs that pass a tolerance.

**What to do:**

```bash
python -m pytest tests -q
```

All tests from Sessions 1–8 must pass in one run. Record the count and the runtime in your notes. *Rules out:* a test that passes only when run alone, because it depends on state another test leaves behind, or a test file that a later change broke silently.

Then, in `reproduce.py`:

1. Regenerate the Session 5 sample from `sample_200_token_ids.json`'s seed, temperature, and prompt. The new IDs must equal the saved IDs. If they differ only on a different device, record that and the reason (sampling is sensitive to tiny logit differences). *Why it is sensitive:* a seeded generator always draws the same random number, but which token that number selects depends on the probabilities. If two tokens' probabilities differ by less than the device's rounding error, one draw can pick a different token. After that one change, every later token is conditioned on a different prefix, so the rest of the sequence differs too. *Rules out:* a checkpoint, tokenizer or sampling function that changed since Session 5.
2. Run a short greedy generation (`N = 50`) with both generators and check the IDs are identical. *Why greedy:* it takes the largest logit and involves no randomness, so the two generators can only disagree if their logits differ enough to change the top choice. *Rules out:* a cache that matched the uncached path in Session 8's tests but not on the trained checkpoint loaded from disk in a new process.

### Part 3 — Rerun one benchmark pair to confirm the timings reproduce (20 min, Testing)

**Why:** The headline table is the main number in your report, and it was measured once in Session 9. Rerunning one pair from the written instructions shows whether those instructions are complete. If the same command gives a very different number, either your environment changed (another device, other software versions, another load on the machine) or a condition that mattered was never written down. Either way, the report can't present the table as reproducible until you know which. One pair is enough for this purpose. You are checking the instructions, not measuring again.

**What to do:** Run the Session 9 benchmark for `N = 200` only, both modes, at least 3 repeats. Compare the medians with your headline table. Agreement within normal run-to-run variation (about 10–20%) confirms the instructions work. A large difference means the environment changed, or something in the instructions is missing. Find out which.

*Why `N = 200`:* it is the middle length, long enough that the cache matters and much shorter to run than 800. *Why compare medians:* the headline table reports medians (Session 9), so comparing anything else would compare different statistics.

### Part 4 — Write a README someone else can follow (35 min: Coding 15, Deep thinking 20)

**Why:** Parts 1–3 proved the project reproduces for *you*, using knowledge in your head. The README moves that knowledge onto paper. Every step you leave out is a step the reader has to guess, and a wrong guess (a different PyTorch version, retraining the tokenizer instead of using the frozen one) gives different numbers with no error. The first exit criterion, "another person can run the project using the written instructions", is judged on this file.

**What to do:** Write the instructions so another person could follow them in order:

1. Environment: Python and PyTorch versions, device, and how to install (`requirements.txt` or `pyproject.toml`). *Why:* a different PyTorch version or device can change timings and the last digits of logits. Part 2's sample check depends on this.
2. Data: where `data/tinyshakespeare.txt` comes from.
3. Tokenizer: the train command, or "use the frozen `artifacts/tokenizer.json`" with its fingerprint. *Why the fingerprint:* it lets the reader confirm they hold exactly your tokenizer before training or loading anything.
4. Training: the command, the expected runtime on your hardware, and the checkpoint sha256. *Why the hash:* the checkpoint isn't in git, so the hash is the only way to verify a copy.
5. Tests: `python -m pytest tests -q`.
6. Generation: the commands for the sample and for the two generators.
7. Benchmark: `python benchmarks/benchmark.py`, then `python benchmarks/make_table.py`. *Why both:* the table must always be rebuilt from the raw CSV (Session 9), never typed by hand.

The order matters: each step uses what the previous one produced. Before finishing, check each command against what you ran in Parts 1–3.

### Part 5 — Write the report (50 min, Deep thinking)

**Why:** Your results are spread over ten sessions of notes, CSV files and test output. The report puts them in one place, in the order a reader needs them: what was built, how well it works, whether it is correct, how fast it is, and why. Each section answers one question a sceptical reader would ask. The units matter most in the Training section. Loss in nats per BPE token is a different unit from Month 4's nats per character (Session 5), so a report that leaves the unit out invites exactly the wrong comparison. Linking the larger files instead of pasting them keeps the report to two pages and keeps a single source for each number.

**What to do:** Link to the larger files instead of pasting them in.

| Section | Contents |
|---|---|
| Environment | GPU/CPU, PyTorch/CUDA versions, precision, parameter count, context capacity |
| Tokenizer | Byte-level BPE, actual vocabulary, training split, tie rule, fingerprint, bytes/token on the fixed excerpt |
| Training | Configuration, budget, fixed validation protocol, best NLL in **nats/BPE token**, stopping status (plateau / overfitting / budget) |
| Quality | The fixed 200-new-token sample, with honest observations |
| Correctness | Parity-test coverage, tolerances, the bug log, any numerical caveats on the final device |
| Performance | Location of raw timings, timing boundary, repeat count, prompt length, the three-length table |
| Interpretation | The Session 10 analysis: removed computation, remaining work, the KV memory formula with your numbers |
| Target status | The table from Part 6 |
| Remaining uncertainty | One item for next month (Part 9) |

Most sections reuse work you have already done: Tokenizer from Session 3, Training and Quality from Session 5, Correctness from Session 8 and the bug log, Performance from Session 9, Interpretation from `notes/session-10-analysis.md`. Add the Part 2 and Part 3 results from today to Correctness and Performance.

### Part 6 — Mark every target met or unmet (15 min, Deep thinking)

**Why:** "Project complete" sounds like every target was hit, even when some weren't. Listing each target on its own line, with the measured value next to its bar, makes a miss impossible to hide. The overview keeps two separate questions on purpose. The **functional gate** asks whether everything works, is tested and reloads. The **numeric targets** ask whether each number reached its bar. They can disagree. For example, the overview says a BPE loss above 1.6 nats/token can be a correct, honest result, because that bar was set for characters, and a 3× speedup is a measured goal, not something the cache guarantees. Reporting both tells the reader exactly what was achieved and what wasn't.

**What to do:** Mark each original target individually. Do not hide any of them behind "project complete":

| Target | Original bar | Measured | Status |
|---|---|---|---|
| Model size | ~10M (8–15M) | ___ parameters | met / unmet |
| Validation loss | ≤ 1.6 nats/token (BPE units, as measured) | ___ | met / unmet |
| Cache speedup | ≥ 3× at 800 new tokens | ___× | met / unmet |
| Attention from memory | < 10 minutes, correct | ___ min | met / unmet |
| 200-token sample | Generated and saved | | met / unmet |

The "Attention from memory" row stays blank until Part 7. Fill it in then.

**Functional completion gate** (all must hold for Project B1 to be functionally complete): tokenizer tests pass; tokenizer frozen and fingerprinted; BPE model trained with an honest stopping status; cache parity suite passes, including the three injected-bug detections; real raw timings for all six cases; artifacts reload in a fresh process. A numeric target can be unmet while the functional gate passes. Report both.

Sitting checkpoint: Sitting 1 ends here. If you can, start Sitting 2 on another day.

---

#### Sitting 2 (Parts 7–9): show you understand it without notes, then close the month (75 min)

### Part 7 — Write attention from memory in 10 minutes (25 min: Coding 10, Testing 15)

**Why:** Attention is the part of the model the whole cache depends on. If you can't write the uncached version from scratch, the cached one is a memorised pattern, not something you understand. The time limit tests whether the steps come from understanding: with 10 minutes, there's no time to reconstruct the order by trial and error. This is the Phase B target, tighter than Month 4's 15 minutes, and it is the one numeric target you can't meet by measuring code. Running your old tests on the result turns "I think it's right" into a checked result. Recording every mistake lets you compare with your previous attempt on 2026-11-19, when the daily log recorded one mistake and a look at the older file.

**What to do:** Set a 10-minute timer. With no notes, no external code, and no AI assistance, write a standard **uncached causal multi-head self-attention module** in a blank file (`scripts/attention_from_memory.py`). It needs Q/K/V projections, a head split, scaling by `sqrt(D)`, the causal mask, softmax over keys, a head merge, and the output projection.

After the timer:

1. Point your Month 4 shape and causality tests at it (and the Session 6 no-cache fixture, if the module's weights can be copied in). *Why the fixture:* the shape and causality tests can pass with a wrong scale or a wrong head merge. Matching the fixture's saved output cannot.
2. Record the time, every mistake, and the date. Your daily log on 2026-11-19 recorded one mistake on the previous attempt; compare.

The exercise does **not** require writing the cache API in 10 minutes. If it fails, identify the missing concept, not the missing punctuation, and repeat once on another day. *Why concept, not punctuation:* a typo is fixed on the next attempt by itself. A missing concept (for example, the softmax axis, or which dimension the heads split) comes back every time until you name it.

### Part 8 — Defend the project out loud without notes (40 min, Deep thinking)

**Why:** The report shows you can write the explanations with every file open. The oral defense shows which ones you can rebuild from nothing. The 16 questions follow the readiness chain in the Month 5 overview: tokenizer (1–5), cache validity (6–8), prefill, decode and positions (9–12), the context-limit policy (13), and measurement (14–16). Answering out loud matters because when you only read an answer, you recognise it and feel you know it. A gap shows up only when you have to produce the answer yourself. Marking each answer clear, partial or missed turns that into a concrete list for next month, instead of a general feeling that "most of it made sense".

**What to do:** Answer out loud without notes. Mark each answer clear, partial, or missed. The session in brackets covers the topic, for your review list:

1. How does tokenizer training differ from GPT training? *(Sessions 2, 5)*
2. Why does encoding use merge rank instead of new input-pair frequency? *(Session 3)*
3. Why must token bytes be concatenated before UTF-8 decoding? *(Sessions 1, 3)*
4. Why can a tokenizer represent text that the language model cannot model well? *(Session 1)*
5. Why does changing tokenization change the meaning of nats/token? *(Session 5)*
6. Why can old per-layer K/V remain valid in a causal decoder? *(Session 6, Parts 1–2)*
7. Why are old queries not needed to produce the next token? *(Session 6, Part 1)*
8. Why does every layer need its own cache? *(Session 6, Part 2)*
9. How do prefill and decode differ in input shape and work? *(Sessions 7, 10)*
10. What position IDs are assigned after a prompt has been cached? *(Session 7)*
11. Why does the cached one-token query see all valid past keys? *(Session 6, the `[P:S, :S]` mask slice)*
12. What fails if the model restarts position IDs at zero on every call? *(Session 7; injected in Session 8)*
13. Why is "crop the oldest KV" not automatically equivalent to the Month 4 generator's crop-and-renumber policy? *(Session 0; overview, "Eight hundred tokens need context")*
14. What exactly is included in the reported tokens/second? *(Session 9)*
15. Why is 3× a measured goal rather than a universal theorem? *(Sessions 9, 10)*
16. How much logical KV memory does your actual configuration need at the largest tested length? *(Session 10, Part 3)*

Target: at least 13 of 16 answered clearly. Each partial or missed answer goes on a review list for next month, together with the session that covers it.

### Part 9 — Record one uncertainty and tag the month (10 min: Deep thinking 5, Coding 5)

**Why:** A month always ends with something still unclear. If you write it down as one specific item, it becomes the first thing next month picks up. If you don't, it either disappears or turns into an unplanned extra week now. One item keeps it small enough to act on. The tag freezes the exact state of the code that the report describes. Session 0 started Month 5 from the `month4-final` tag for the same reason: a fixed point you can always return to, however much the code changes afterwards.

**What to do:**

1. Record **one** remaining uncertainty in the report and in your daily log. Do not add an unplanned study block.
2. Commit, then `git tag month5-final`.

---

### Exit criteria

- [ ] Another person can run the project using the written instructions.
- [ ] The artifacts reload in a fresh process, and a mismatched tokenizer is refused.
- [ ] The explanation connects tokenizer units, model predictions, cache validity, and measurement.
- [ ] Each original numeric target is marked met or unmet, not hidden behind "project complete".

### After Month 5

Return to the [Month 5 overview](<../Month5.md>) and check the core acceptance checklist and the Project B1 completion gate. Anything unchecked becomes the first item of next month's plan, not a silent carry-over.
