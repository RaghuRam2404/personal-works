[← Month 5 overview](<../Month5.md>) · [← Session 10](<Month5CurrSession10.md>)

## Session 11 — Complete Project B1

### What you should have working at the end

- The tokenizer and model reloaded in a **fresh process** from saved artifacts only, with fingerprint and config compatibility enforced.
- All tests passing from a clean run; a short cached and uncached generation reproduced; one benchmark pair rerun.
- `README.md` with reproduction steps someone else could follow, and a one- to two-page `report.md`.
- A status table marking each original numeric target as met or unmet.
- The 10-minute attention exercise and the 16-question oral defense, both done and recorded.
- A `month5-final` git tag.

Budget: 2–3 hours across two sittings.

- **Sitting 1 (Parts 1–6):** reproduce and write.
- **Sitting 2 (Parts 7–9):** memory exercise and oral defense. These can happen on a different day, which is a better test of memory.

### What carries over and what is new

| From earlier sessions | New in this session |
|---|---|
| `load_artifacts` (Session 9) | Run in a fresh process, with a tamper test |
| Tests from Sessions 1–8 | Run together, from a clean state |
| The Session 5 sample, Session 9 table, Session 10 analysis | Reproduced, then gathered into the report |
| Month 4's 15-minute attention rebuild | The Phase B 10-minute target |

### Final package

This maps deliverables to files in your existing `Month 5/` folder. It is not a demand for a new directory layout.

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

`best_checkpoint.pt` stays out of git. Record its sha256 in the README so a copy can be verified.

### Part 1 — Fresh-process reload

Write `scripts/reproduce.py` and run it as a **new** Python process (not from a notebook with existing state):

1. Call `load_artifacts("artifacts", device)` from Session 9.
2. Print the tokenizer fingerprint, `vocab_size`, the parameter count, `block_size`, and the checkpoint step.
3. Add a **tamper test** to `tests/`: copy `tokenizer.json` to a temporary directory, change one merge, and check that `load_artifacts` raises the fingerprint-mismatch error. A model must never run silently with the wrong tokenizer.

### Part 2 — Rerun everything that proves correctness

```bash
python -m pytest tests -q
```

All tests from Sessions 1–8 must pass in one run. Record the count and the runtime in your notes. Then, in `reproduce.py`:

1. Regenerate the Session 5 sample from `sample_200_token_ids.json`'s seed, temperature, and prompt. The new IDs must equal the saved IDs. If they differ only on a different device, record that and the reason (sampling is sensitive to tiny logit differences).
2. Run a short greedy generation (`N = 50`) with both generators and check the IDs are identical.

### Part 3 — Rerun one benchmark pair

Run the Session 9 benchmark for `N = 200` only, both modes, at least 3 repeats. Compare the medians with your headline table. Agreement within normal run-to-run variation (about 10–20%) confirms the instructions work. A large difference means the environment changed, or something in the instructions is missing. Find out which.

### Part 4 — `README.md`

Write the instructions so another person could follow them in order:

1. Environment: Python and PyTorch versions, device, and how to install (`requirements.txt` or `pyproject.toml`).
2. Data: where `data/tinyshakespeare.txt` comes from.
3. Tokenizer: the train command, or "use the frozen `artifacts/tokenizer.json`" with its fingerprint.
4. Training: the command, the expected runtime on your hardware, and the checkpoint sha256.
5. Tests: `python -m pytest tests -q`.
6. Generation: the commands for the sample and for the two generators.
7. Benchmark: `python benchmarks/benchmark.py`, then `python benchmarks/make_table.py`.

### Part 5 — `report.md` (one to two pages)

Link to the larger files instead of pasting them in.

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

### Part 6 — Target status

Mark each original target individually. Do not hide any of them behind "project complete":

| Target | Original bar | Measured | Status |
|---|---|---|---|
| Model size | ~10M (8–15M) | ___ parameters | met / unmet |
| Validation loss | ≤ 1.6 nats/token (BPE units, as measured) | ___ | met / unmet |
| Cache speedup | ≥ 3× at 800 new tokens | ___× | met / unmet |
| Attention from memory | < 10 minutes, correct | ___ min | met / unmet |
| 200-token sample | Generated and saved | | met / unmet |

**Functional completion gate** (all must hold for Project B1 to be functionally complete): tokenizer tests pass; tokenizer frozen and fingerprinted; BPE model trained with an honest stopping status; cache parity suite passes, including the three injected-bug detections; real raw timings for all six cases; artifacts reload in a fresh process. A numeric target can be unmet while the functional gate passes. Report both.

Sitting checkpoint.

### Part 7 — Attention memory exercise

Set a 10-minute timer. With no notes, no external code, and no AI assistance, write a standard **uncached causal multi-head self-attention module** in a blank file (`scripts/attention_from_memory.py`). It needs Q/K/V projections, a head split, scaling by `sqrt(D)`, the causal mask, softmax over keys, a head merge, and the output projection.

After the timer:

1. Point your Month 4 shape and causality tests at it (and the Session 6 no-cache fixture, if the module's weights can be copied in).
2. Record the time, every mistake, and the date. Your daily log on 2026-11-19 recorded one mistake on the previous attempt; compare.

The exercise does **not** require writing the cache API in 10 minutes. If it fails, identify the missing concept, not the missing punctuation, and repeat once on another day.

### Part 8 — Oral defense

Answer out loud without notes. Mark each answer clear, partial, or missed:

1. How does tokenizer training differ from GPT training?
2. Why does encoding use merge rank instead of new input-pair frequency?
3. Why must token bytes be concatenated before UTF-8 decoding?
4. Why can a tokenizer represent text that the language model cannot model well?
5. Why does changing tokenization change the meaning of nats/token?
6. Why can old per-layer K/V remain valid in a causal decoder?
7. Why are old queries not needed to produce the next token?
8. Why does every layer need its own cache?
9. How do prefill and decode differ in input shape and work?
10. What position IDs are assigned after a prompt has been cached?
11. Why does the cached one-token query see all valid past keys?
12. What fails if the model restarts position IDs at zero on every call?
13. Why is "crop the oldest KV" not automatically equivalent to the Month 4 generator's crop-and-renumber policy?
14. What exactly is included in the reported tokens/second?
15. Why is 3× a measured goal rather than a universal theorem?
16. How much logical KV memory does your actual configuration need at the largest tested length?

Target: at least 13 of 16 answered clearly. Each partial or missed answer goes on a review list for next month, together with the session that covers it.

### Part 9 — Close the month

1. Record **one** remaining uncertainty in the report and in your daily log. Do not add an unplanned study block.
2. Commit, then `git tag month5-final`.

### Exit criteria

- [ ] Another person can run the project using the written instructions.
- [ ] The artifacts reload in a fresh process, and a mismatched tokenizer is refused.
- [ ] The explanation connects tokenizer units, model predictions, cache validity, and measurement.
- [ ] Each original numeric target is marked met or unmet — not hidden behind "project complete".

### After Month 5

Return to the [Month 5 overview](<../Month5.md>) and check the core acceptance checklist and the Project B1 completion gate. Anything unchecked becomes the first item of next month's plan, not a silent carry-over.
