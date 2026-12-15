[← Month 5 overview](<../Month5.md>) · [← Session 2](<Month5CurrSession2.md>) · [Session 4 →](<Month5CurrSession4.md>)

## Session 3 — Encode, decode, persist

### What you should have working at the end

- `BasicBPETokenizer` with `encode`, `decode_bytes`, `decode`, `from_merges`, `save`, `load`, and `fingerprint`.
- `tests/test_tokenizer.py`, including a merge-priority test that would fail if encoding used fresh pair frequencies.
- A **frozen** `artifacts/tokenizer.json` whose fingerprint is recorded in `notes/month5-start.md`.
- Compression measurements on a fixed held-out excerpt: UTF-8 bytes, BPE tokens, and bytes per token.
- Lecture notes on regex pre-tokenization, special tokens, SentencePiece, and tokenizer quirks, as concepts rather than implementations.

Budget: 4–5 hours across three sittings.

- **Sitting 1 (Parts 1–5):** watch decoding and encoding (15 min of video), then build them. Checkpoint after Part 5.
- **Sitting 2 (Parts 6–9):** persist, test, freeze, measure. No video.
- **Sitting 3 (Parts 10–12):** watch the concept chapters (about 70 min of video), take notes, compare with minbpe, explain.

### What carries over and what is new

| From Session 2 | New in this session |
|---|---|
| `merges`: ordered dict, insertion order = rank | Rank is the **encoding priority**: lower new ID is applied first |
| `vocab[id]` = bytes, built from parents | `decode` concatenates these bytes, then decodes UTF-8 once |
| Training uses the most frequent pair in the training text | Encoding uses the **earliest-learned** applicable merge in the new text |
| The table exists only in memory (retrain to get it back) | A versioned JSON artifact plus a fingerprint, loaded with identical token IDs |

### Lecture plan for this session

Video: [Karpathy — Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE). This session continues from [00:42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s), where Session 2 stopped, and finishes the video. The one exception is the 01:43:27 chapter, which opens Session 4.

| Block | Watch | Chapters | Then do |
|---|---|---|---|
| A | [00:42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s) → 00:48:21 | decoding tokens to strings | Part 2 |
| B | [00:48:21](https://www.youtube.com/watch?v=zduSFxRajkE&t=2901s) → 00:57:36 | encoding strings to tokens | Parts 3–5 |
| — | *no video* | | Parts 6–9 |
| C | [00:57:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=3456s) → 01:18:26 | regex patterns to force splits · tiktoken, GPT-2 vs GPT-4 regex · OpenAI's GPT-2 `encoder.py` | Part 10 |
| D | [01:18:26](https://www.youtube.com/watch?v=zduSFxRajkE&t=4706s) → 01:43:27 | special tokens · minbpe exercise · SentencePiece and Llama 2 | Part 10 |
| E | [01:48:11](https://www.youtube.com/watch?v=zduSFxRajkE&t=6491s) → 02:12:50 | training new tokens · multimodal tokenization · LLM tokenization quirks explained · final recommendations | Part 10 |
| *Session 4* | [01:43:27](https://www.youtube.com/watch?v=zduSFxRajkE&t=6207s) → 01:48:11 | how to set vocabulary size, revisiting `gpt.py` | Session 4, Part 1 |

Blocks C–E are **concept-only**: you take notes and answer questions, but you implement none of them.

### Before coding: predict

In `notes/session-03.md`:

1. During encoding, should the most frequent pair in the *new input* be merged first?
2. Can a token contain only part of an emoji's UTF-8 encoding?
3. Is a saved dictionary `{id: bytes}` enough to encode new text if the merge **order** is lost?

### Part 1 — Compare his decoder with the plan before writing yours

You will watch block A in Part 2. While watching, note these differences between the lecture and this plan, so you know which choices are his and which are yours:

| | Lecture | This plan |
|---|---|---|
| Decode error handling | `errors="replace"` always | `errors="strict"` by default, `"replace"` for model output (Part 2) |
| Encode loop guard | `while len(tokens) >= 2` | Same |
| Choosing the next merge | `min(stats, key=lambda p: merges.get(p, float("inf")))` | Same idea (Part 4) |
| Tests | Round-trip on the training text and on unseen web text | Round-trip plus **token-ID** reload and merge-priority tests (Part 7) |

### Part 2 — `decode_bytes` and `decode`

Watch block A: [00:42:47 → 00:48:21](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s). He builds `vocab` from `merges`, decodes by joining bytes, then hits `UnicodeDecodeError: invalid start byte` when decoding the single token 128. He traces it to UTF-8's byte patterns, which you saw in Session 1, Part 2, observation 2, and fixes it with `errors="replace"`. Pause when he invites you to write `decode` yourself.

Decoding is simpler than encoding and you need it to test encoding, so build it first.

```python
def decode_bytes(self, ids: list[int]) -> bytes: ...
def decode(self, ids: list[int], errors: str = "strict") -> str: ...
```

1. `decode_bytes` looks up `self.vocab[id]` for each ID and joins them with `b"".join(...)`. An unknown or negative ID raises a clear `ValueError` that names the bad ID.
2. `decode` calls `decode_bytes(ids).decode("utf-8", errors=errors)`, so all bytes are concatenated **before** UTF-8 decoding happens once.
3. Document the two modes:
   - `errors="strict"` (default) raises on invalid UTF-8. Use it for round-trip tests, where invalid bytes would mean a bug.
   - `errors="replace"` substitutes `"�"` (�). Use it for **model-generated** IDs, which can form invalid byte sequences. His token-128 example is exactly this case.

Experiment: build a tiny tokenizer with no merges (so every byte is its own token) and encode `"👋"` as `[240, 159, 145, 139]`. Then:

- Decode each ID separately with `errors="replace"` and print the four results.
- Decode the list together.

Write one sentence on why per-token decoding produces garbage while joint decoding is correct. This is the same reason a streaming generator must buffer incomplete UTF-8 sequences.

### Part 3 — Why encoding needs merge priority

Watch block B: [00:48:21 → 00:57:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=2901s). Pause at the start, when he invites you to write `encode`. Do this part on paper and attempt Part 4 yourself, then watch his solution. He explains the key rule: perform "the early merges before we work our way to the late merges." This example shows what goes wrong otherwise.

Suppose training produced exactly two merges, in this order:

```text
rank 0:  (98, 99)  -> 256     i.e. "bc"
rank 1:  (97, 98)  -> 257     i.e. "ab"
```

Encode `"abcab"` = `[97, 98, 99, 97, 98]` in two ways:

| Method | Steps | Result |
|---|---|---|
| **Rank-based** (correct) | `(98, 99)` has the lowest rank, giving `[97, 256, 97, 98]`; then `(97, 98)` gives `[97, 256, 257]` | `[97, 256, 257]` |
| **Frequency-based** (wrong) | `(97, 98)` appears twice, `(98, 99)` once, so it merges `"ab"` first: `[257, 99, 257]`; no `(98, 99)` is left | `[257, 99, 257]` |

Both outputs decode to `"abcab"`, so a round-trip test **cannot** catch the wrong method. The token IDs differ, and the model was trained on the rank-based IDs. Rule: encoding replays the training procedure's decisions in the order they were made. It never makes new decisions from the input's statistics.

### Part 4 — Implement `encode`

```python
def encode(self, text: str) -> list[int]: ...
```

1. `ids = list(text.encode("utf-8"))`.
2. Loop while `len(ids) >= 2`:
   1. `counts = get_pair_counts(ids)`. Only the keys are needed here; the counts are not used.
   2. Choose the pair with the **lowest merge ID**: `min(counts, key=lambda p: self.merges.get(p, float("inf")))`.
   3. If that pair is not in `self.merges` (every candidate maps to `inf`), no learned merge applies: stop.
   4. `ids = merge_pair(ids, pair, self.merges[pair])`.
3. Return `ids`.

The merge ID works as the rank because IDs were assigned in increasing order during training. The `len(ids) >= 2` guard is the fix he shows for empty and single-character strings, where `min` would otherwise receive an empty dict.

Quick checks: `encode("")` is `[]`; `decode(encode(s)) == s` for a few strings; on the `"aaabdaaabac"` toy tokenizer from Session 2, `encode("aaabdaaabac")` is `[262]`.

### Part 5 — `from_merges`: build a tokenizer without training

The Part 3 example needs a tokenizer with exactly two hand-chosen merges, and `load` (Part 6) needs to rebuild a tokenizer from a saved list. Both need the same constructor:

```python
@classmethod
def from_merges(cls, merges: list[tuple[int, int, int]]) -> "BasicBPETokenizer": ...
```

Validate as you build: new IDs are consecutive from 256, both parents already exist when a merge is added, and no pair appears twice. Then rebuild `vocab` from parents in order.

Now write the merge-priority test from Part 3: `from_merges([(98, 99, 256), (97, 98, 257)]).encode("abcab") == [97, 256, 257]`. Temporarily change `encode` to the frequency-based method and confirm the test fails. Then restore it.

Sitting checkpoint (end of Sitting 1).

### Part 6 — `save`, `load`, `fingerprint`

Use a small, versioned, human-readable JSON format:

```json
{
  "format": "basic-byte-bpe",
  "version": 1,
  "tie_rule": "first_seen",
  "pretokenization": null,
  "special_tokens": {},
  "merges": [[left_id, right_id, new_id], "..."],
  "training": {
    "text_sha256": "...",
    "split": "text[:1003854] of data/tinyshakespeare.txt",
    "requested_vocab_size": 512
  }
}
```

1. `save(path, training_meta)` writes this file. `merges` is the ordered list of triples. The vocabulary is **not** saved, because `from_merges` rebuilds it.
2. `load(path)` checks `format` and `version`, raising a clear error on a mismatch, then calls `from_merges`.
3. `fingerprint()` returns the sha256 of the canonical JSON of `{"format", "version", "merges"}` (`json.dumps(..., sort_keys=True, separators=(",", ":"))`).
4. Explicitly record `"pretokenization": null` and `"special_tokens": {}`. The artifact should state that these features are absent, not leave the reader to guess.

Two different fingerprints exist, and they answer different questions:

| Fingerprint | Answers |
|---|---|
| Training-text sha256 (Session 2) | Was the tokenizer trained on exactly this text? |
| Tokenizer fingerprint (this part) | Will this tokenizer produce exactly these token IDs? |

Only the second must match between a model checkpoint and the tokenizer used with it (Sessions 4, 5, 11).

### Part 7 — Required tests

Create `tests/test_tokenizer.py`. Use a tokenizer trained on a short fixed text inside the test (no dataset download), plus the toy tokenizer from `from_merges`:

- [ ] Empty string and single-character string round-trip.
- [ ] English text round-trips.
- [ ] Repeated spaces, tabs, newlines, and punctuation round-trip.
- [ ] Emoji and Tamil text round-trip, even though the training text contained neither.
- [ ] Unseen words remain encodable through bytes and learned merges, and every ID is `< vocab_size`.
- [ ] Reloading preserves exact **token IDs** for the same text, not only the decoded text, and preserves the fingerprint.
- [ ] Invalid token IDs (negative, `>= vocab_size`) raise a clear error.
- [ ] The merge-priority case from Part 5.
- [ ] `load` rejects a file with an unknown `version`.
- [ ] `decode(..., errors="replace")` on a lone continuation byte returns `"�"`, while strict mode raises.

### Part 8 — Freeze the project tokenizer

1. Retrain on the training region with `vocab_size=512` and check that the merge table equals `artifacts/merge_log_512.txt` from Session 2. This confirms the training is deterministic.
2. Save `artifacts/tokenizer.json`.
3. In a fresh Python process, load it and check that `encode` on a fixed paragraph gives identical IDs to the in-memory tokenizer.
4. Add a row to the **Frozen artifacts** table in `notes/month5-start.md`: `tokenizer.json`, path, fingerprint, Session 3.

From this point, the tokenizer is a fixed dependency. Any change produces a new fingerprint, and Session 4's model will refuse to train or generate with a tokenizer whose fingerprint does not match.

### Part 9 — Measure compression

Use a fixed held-out excerpt: the first 10,000 characters of `val_text`. This is like his test on web text the tokenizer had never seen. Record:

| Text | UTF-8 bytes | BPE tokens | Bytes per token |
|---|---:|---:|---:|
| Validation excerpt (first 10,000 chars) | | | |
| `"வணக்கம்"` | 21 | | |
| A fixed English sentence of your choice | | | |

Also encode the full `train_text` and `val_text` once and record their token counts. Session 4 needs them, and Session 0's overfitting prediction uses them to estimate steps per pass over the training data.

Answer the Session 1 Part 1 question with numbers: how many characters of Shakespeare does a 1024-token context now hold, compared with 1024 bytes?

Bytes per token measures **compression**, not model quality. Write one sentence on why a tokenizer with better compression does not automatically give a better language model.

Sitting checkpoint (end of Sitting 2): the tokenizer is frozen. Everything after this is understanding, not code.

### Part 10 — Watch the concept chapters and take notes

Watch blocks C, D, and E (about 70 minutes). After each chapter, fill one row of this table in `notes/session-03.md`: **what problem it solves** and **why this project does not implement it**.

| Chapter | Watch | Write down | Why not here |
|---|---|---|---|
| Regex patterns to force splits | [00:57:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=3456s) | What the GPT-2 pattern splits text into, and which merges it prevents (e.g. `"dog."`, `"dog!"`, `"dog?"` becoming separate tokens) | Basic BPE is the required path |
| tiktoken, GPT-2 vs GPT-4 regex | [01:11:38](https://www.youtube.com/watch?v=zduSFxRajkE&t=4298s) | The two GPT-4 regex changes he points out (case-insensitive matching and limiting numbers to 3 digits), and why GPT-4 merges runs of spaces | Exact GPT-4 compatibility is deferred |
| GPT-2 `encoder.py` | [01:14:59](https://www.youtube.com/watch?v=zduSFxRajkE&t=4499s) | `encoder.json` + `vocab.bpe` are the same as your `vocab` + `merges` | — |
| Special tokens | [01:18:26](https://www.youtube.com/watch?v=zduSFxRajkE&t=4706s) | `<|endoftext|>`: what it delimits, why it is handled outside BPE, what adding one does to the embedding table and output head | No document boundaries this month; your artifact says `"special_tokens": {}` |
| minbpe exercise | [01:25:28](https://www.youtube.com/watch?v=zduSFxRajkE&t=5128s) | Which step you completed (Step 1) and what Steps 2–4 would add | Steps 2–4 deferred |
| SentencePiece | [01:28:42](https://www.youtube.com/watch?v=zduSFxRajkE&t=5322s) | BPE on code points vs bytes; byte fallback for rare characters; why he warns that its many settings are easy to misconfigure | Your tokenizer is byte-level from the start |
| Training new tokens | [01:48:11](https://www.youtube.com/watch?v=zduSFxRajkE&t=6491s) | Adding tokens to a trained model: which rows are new, which weights can be frozen | No fine-tuning this month |
| Multimodal tokenization | [01:49:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=6598s) | One sentence: other modalities are turned into tokens too | — |
| Tokenization quirks explained | [01:51:41](https://www.youtube.com/watch?v=zduSFxRajkE&t=6701s) | For each oddity from Session 1, Part 1, the tokenizer cause he gives (spelling, reversal, non-English, arithmetic, trailing space, SolidGoldMagikarp, YAML vs JSON) | — |
| Final recommendations | [02:10:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=7820s) | His advice: for applications, reuse GPT-4's vocabulary with tiktoken. To train your own vocabulary today, use SentencePiece BPE, carefully. He prefers byte-level BPE, and the ideal would be tiktoken-quality training code, which minbpe is an attempt at | You train your own to understand it, not for production |

Required: understand regex pre-tokenization and special tokens well enough to answer the Part 12 questions. Not required: implementing any row.

### Part 11 — Compare with minbpe (only now)

Open [`minbpe/basic.py`](https://github.com/karpathy/minbpe/blob/master/minbpe/basic.py) and the [repository](https://github.com/karpathy/minbpe). Write down:

- How its training loop and tie behavior compare with yours.
- How its `encode` chooses the next merge, and whether that matches Part 4.
- How its `decode` handles bytes, and its `errors` choice.
- One thing you did differently, and whether yours or theirs is clearer.

Write down any assumption you missed. Do not replace your file with theirs.

### Part 12 — Explain

Answer without notes:

- Why does BPE encoding use learned rank rather than fresh pair counts? (Use the Part 3 example.)
- Why can decoding one token at a time produce broken Unicode? (Use his token-128 example.)
- What problem does regex pre-tokenization solve, and why is it not needed for this basic project?
- Why should special-token handling be an explicit policy rather than a surprise? What could happen if a user-typed string such as `"<|endoftext|>"` were silently treated as a control token?
- Pick two quirks from Part 10 and explain each from how the tokenizer splits text.

### Deliverable

- `bpe/tokenizer.py` with the full API.
- `tests/test_tokenizer.py` (all required tests passing).
- `artifacts/tokenizer.json`, frozen and fingerprinted.
- The compression table and the train/validation token counts.
- The concept table, the minbpe comparison, and the explanations in `notes/session-03.md`.

### Exit criteria

- [ ] All tokenizer tests pass.
- [ ] The tokenizer is frozen, reloadable, and fingerprinted.
- [ ] You have watched the whole lecture except the 01:43:27 chapter (Session 4), and turned none of the concept chapters into an implementation.

### Bridge to Session 4

The tokenizer turns text into IDs in `0..V-1`. Your Month 4 GPT has 65 embedding rows and 65 output columns, each meaning a character. Session 4 opens with the one lecture chapter you skipped, where he resizes `gpt.py` for a new vocabulary. It then rebuilds your model with `V` rows meaning **these** byte sequences and a 1024-position table, and writes the uncached generator that the cache will later be measured against.
