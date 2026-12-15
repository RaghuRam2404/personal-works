[← Month 5 overview](<../Month5.md>) · [← Session 1](<Month5CurrSession1.md>) · [Session 3 →](<Month5CurrSession3.md>)

## Session 2 — Train BPE merges

### What you should have working at the end

- `bpe/tokenizer.py` with a `BasicBPETokenizer` class whose `train(text, vocab_size)` learns an **ordered** merge table, deterministically, from training text only.
- A hand-checked merge log for a toy string, matched exactly by your code.
- `gpt/data.py: split_text(...)`, which splits TinyShakespeare into fixed training and validation regions **before** any merge is learned.
- The project tokenizer trained on the training region with a requested vocabulary of 512, plus a record of its actual vocabulary size, data split, tie rule, and training-text fingerprint.

Budget: 3–4 hours. Checkpoint: stop after Part 5 (the toy tokenizer is tested) if you split the session.

### What carries over and what is new

| From Session 1 | New in this session |
|---|---|
| `get_pair_counts(ids)`: counts in first-seen order | Choosing the **most frequent** pair, with a documented tie rule |
| `merge_pair(ids, pair, new_id)`: one replacement pass | Repeating count → choose → merge until the vocabulary is full |
| IDs 0–255 = single bytes | IDs 256+ = learned byte sequences, each the concatenation of its two parents |
| Month 4's 90/10 character split (`encode_and_split`) | The same split point, applied to **raw text** before tokenizer training |

### Before coding: predict

In `notes/session-02.md`:

1. After a merge, why must the adjacent-pair statistics change? Which pairs disappear, and which new pairs appear?
2. What distinguishes training the tokenizer from training GPT? Think about gradients, what is learned, and whether the result is a set of numbers or a set of rules.
3. Should validation text help select the tokenizer's merges?

### Lecture plan for this session

Video: [Karpathy — Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE). This session covers **00:34:58 → 00:42:47**, about 8 minutes, in two blocks. It continues exactly where Session 1 stopped.

| Block | Watch | Chapter | Then do |
|---|---|---|---|
| A | [00:34:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=2098s) → 00:39:20 | training the tokenizer: the while loop, compression ratio | Parts 2–5 |
| B | [00:39:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=2360s) → 00:42:47 | tokenizer/LLM diagram: it is a completely separate stage | Parts 6–7 |
| optional | [01:25:28](https://www.youtube.com/watch?v=zduSFxRajkE&t=5128s) → 01:28:42 | minbpe exercise introduction (3 min) | Part 1 reading |

**Stop at [00:42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s)** (decoding). Session 3 starts there.

### Part 1 — Watch block A and read the exercise

Watch [00:34:58 → 00:39:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=2098s). Note his setup, so you can tell what is his choice and what is yours:

| | Lecture | This plan |
|---|---|---|
| Training text | A ~24,000-byte blog post | TinyShakespeare training region (~1,000,000 bytes) |
| Vocabulary | 276 (256 bytes + 20 merges) | 512 (256 bytes + up to 256 merges) |
| Result | 24,000 bytes → 19,000 tokens, ratio ≈ 1.27 | You measure it in Part 7 and Session 3 |
| Merges stored as | `merges[(p0, p1)] = idx` dict | The same idea: `self.merges`, insertion order = rank |

He describes the result as a "forest": every new token has two parents, and merged tokens can be merged again. Your Part 2 table shows this in miniature.

Then read **only Step 1** of the [minbpe exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) (optionally watch its 3-minute introduction at [01:25:28](https://www.youtube.com/watch?v=zduSFxRajkE&t=5128s)). Steps 2–4 cover the regex tokenizer, GPT-4 compatibility, and special tokens, which this month treats as concepts only (Session 3). Do not open `minbpe/basic.py` yet; you compare against it in Session 3, after your own attempt.

### Part 2 — Trace a toy string by hand

Before writing the loop, trace BPE on `"aaabdaaabac"` on paper, with `vocab_size = 300`. Bytes: `a=97, b=98, c=99, d=100`. Use the **first-seen** tie rule: when several pairs share the highest count, pick the one that first appears earliest in the current sequence. Python's `max(counts, key=counts.get)` does exactly this when `counts` comes from your Session 1 function.

Write each step as: current IDs → pair counts → chosen pair → new ID → bytes of the new token. Then check yourself against this table:

| Rank | New ID | Merged pair | Count | Bytes |
|---:|---:|---|---:|---|
| 0 | 256 | `(97, 97)` | 4 | `b"aa"` |
| 1 | 257 | `(256, 97)` | 2 | `b"aaa"` |
| 2 | 258 | `(257, 98)` | 2 | `b"aaab"` |
| 3 | 259 | `(258, 100)` | 1 | `b"aaabd"` |
| 4 | 260 | `(259, 258)` | 1 | `b"aaabdaaab"` |
| 5 | 261 | `(260, 97)` | 1 | `b"aaabdaaaba"` |
| 6 | 262 | `(261, 99)` | 1 | `b"aaabdaaabac"` |

After rank 6 the sequence is `[262]`. No adjacent pair remains, so training stops at 263 tokens even though 300 were requested.

Three lessons to write down:

1. **Rank 1 is a tie.** After the first merge the IDs are `[256, 97, 98, 100, 256, 97, 98, 97, 99]`. Both `(256, 97)` and `(97, 98)` have count 2. First-seen picks `(256, 97)`. A lexicographic rule picks `(97, 98)` instead, since 97 < 256. Then the whole table diverges: merge 1 becomes `b"ab"`, merge 2 becomes `(256, 257) = b"aaab"`, and so on. The Wikipedia walkthrough in the lecture (Session 1, Part 4: `aa → Z`, `ab → Y`, `ZY → X`) follows the lexicographic branch, so your table **should** differ from it after the first merge. That is the tie rule at work, not a bug. This is why tokenizers with different tie rules must not be expected to produce identical IDs.
2. **Count-1 merges memorize.** Ranks 3–6 each merge a pair that occurs only once, until the whole string is one token. On a large corpus with a 512 vocabulary, the most frequent pair never drops to 1, but write down what a merge with count 1 means.
3. **Stopping early is normal.** The requested vocabulary size is a maximum. Always record the **actual** size.

### Part 3 — Implement `BasicBPETokenizer.train`

In `bpe/tokenizer.py`:

```python
class BasicBPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}   # insertion order == merge rank
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.tie_rule = "first_seen"

    @property
    def vocab_size(self) -> int: ...

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> list[dict]:
        """Learn merges from text. Returns the merge log (one record per merge)."""
```

Steps inside `train`:

1. Reject `vocab_size < 256` with a clear `ValueError`. `vocab_size == 256` is valid and learns zero merges.
2. Reset `merges` and `vocab`, so that calling `train` twice never mixes two tables.
3. Start from `ids = list(text.encode("utf-8"))`.
4. For `new_id` in `256, 257, ..., vocab_size - 1`:
   1. `counts = get_pair_counts(ids)`. If it is empty, stop.
   2. `pair = max(counts, key=counts.get)`: first-seen tie rule.
   3. `ids = merge_pair(ids, pair, new_id)`.
   4. `self.merges[pair] = new_id` and `self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]`.
   5. Append a log record: `rank`, `new_id`, `pair`, `count`, `bytes`.
5. Return the log.

Write a small `format_merge_log(log)` helper that prints one readable line per merge, for example `rank 0  id 256  (97, 97)  count 4  b'aa'`.

Keep the code simple. Do not add an incremental pair-count update or a heap. The naive loop recounts every pair after every merge, which is fine at this vocabulary size.

### Part 4 — Reproduce the toy table

Run `train("aaabdaaabac", 300)` and save `format_merge_log` output to `notes/session-02-toy-merge-log.txt`. It must equal your Part 2 table line for line. If it does not, find which of the two is wrong before continuing.

### Part 5 — Tests

Create `tests/test_bpe_train.py`:

- The `"aaabdaaabac"` merge table equals the Part 2 table exactly, and `vocab_size == 263` afterwards.
- Two fresh tokenizers trained on the same text and `vocab_size` produce identical `merges` (same pairs, same IDs, same order).
- Empty text: no merges, `vocab_size == 256`, no exception.
- A one-character text: no merges.
- `vocab_size=256`: no merges. `vocab_size=255`: raises `ValueError`.
- For every learned ID, `vocab[new_id] == vocab[left] + vocab[right]`.
- Every merge's parents have smaller IDs than the merge itself (a parent always exists before its child).
- The actual vocabulary size is ≤ the requested size.
- Calling `train` twice on different texts leaves only the second table.

Sitting checkpoint.

### Part 6 — Split the raw text before learning anything

Watch block B first: [00:39:20 → 00:42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2360s). The point of the diagram is that the tokenizer is a **completely separate stage**, with its own training set, trained before the LLM and then frozen. Its training text decides how densely each kind of text is compressed, which is why he says it should contain the mix of languages and code you care about. Write one sentence on what this means for a tokenizer trained only on Shakespeare (recall Session 1, Part 2, observation 4).

The separate-stage idea is the reason for this part: the tokenizer's training set has to be fixed before merges are learned, and it must not include validation text.

Add to `gpt/data.py`:

```python
def split_text(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    ...
```

Use the same split point as Month 4: `split_index = int(train_fraction * len(text))`, so the training region is `text[:split_index]` and validation is `text[split_index:]`. Month 4 split the encoded character IDs at this same index, because there one character was one ID. Your BPE model's validation **text** is therefore exactly the text your Month 4 model was validated on. That keeps the later comparison honest, even though the losses are in different units.

TinyShakespeare is ASCII, so character index = byte index. In general, split on characters and then UTF-8-encode each region separately. Never split a byte string in the middle of a multi-byte character.

Record the training-text fingerprint, so any later change to the training text is detectable:

```python
hashlib.sha256(train_text.encode("utf-8")).hexdigest()
```

Write a test: `train_text + val_text == text`, `len(train_text) == 1_003_854`, and the split is contiguous (no shuffling).

### Part 7 — Train the project tokenizer

Create `bpe/train_tokenizer.py`:

1. Load `data/tinyshakespeare.txt` and call `split_text`.
2. **Pilot:** train on `train_text[:100_000]` with `vocab_size=512`. Time it with `time.perf_counter()`, then estimate the full run (the cost per merge is roughly proportional to the sequence length).
3. **Full run:** train on all of `train_text` with `vocab_size=512`. Expect a few minutes in pure Python.
4. Save the full merge log to `artifacts/merge_log_512.txt`.
5. Inspect the result and write in your notes:
   - The first 10 merges. Are they spaces, common letter pairs, `"\n\n"`?
   - The 20 longest tokens by byte length. Do you see whole words, speaker-name fragments, or `":\n"`?
   - The count of the last merge. How rare is the 256th most useful pair?
6. Record: requested vocabulary 512, **actual** vocabulary size, the split (`text[:1003854]` / `text[1003854:]`), tie rule `first_seen`, the training-text sha256, and the training time.
7. Compare with the lecture: compute your compression ratio on the training text (`len(train_bytes) / len(final_ids)`). Optional: also train with `vocab_size=276`, his 20 merges, and compare with his ≈ 1.27. Shakespeare is a different text, so expect a different number. Write down whether it is higher or lower, and why repetitive speaker labels might help.

The tokenizer is saved properly in Session 3. Until then, retraining reproduces exactly the same table. Session 3 uses that fact as a check.

### Part 8 — Explain

Answer without notes:

- Why is a token ID an identifier rather than a number the model multiplies directly? (Recall Month 4: `nn.Embedding` uses the ID only to select a row.)
- Why do token IDs stay fixed after tokenizer training? What would change in a trained GPT if merge 300 meant something different tomorrow?
- Why is using validation text to choose merges a form of validation leakage? Which validation statistic would it make look better than it really is?

### Deliverable

- `bpe/tokenizer.py` with `BasicBPETokenizer.train` and `format_merge_log`.
- `tests/test_bpe_train.py`.
- `gpt/data.py: split_text` and its test.
- `bpe/train_tokenizer.py`.
- `notes/session-02-toy-merge-log.txt` and `artifacts/merge_log_512.txt`.
- `notes/session-02.md` with the hand trace, the tie-rule observation, and the project tokenizer record.

### Exit criteria

- [ ] Two runs with the same training input and tie rule produce the same merge table.
- [ ] The tokenizer stops safely when it cannot make another merge, and reports its actual size.
- [ ] No validation text was used to learn merges.

### Bridge to Session 3

You can now *learn* merges, but you cannot yet *use* them on new text. Encoding is not "run training again on the new string": it must apply the learned merges in the order they were learned. Session 3 builds `encode`, `decode`, and a saved artifact, and Part 4 there proves with a constructed example why the order matters.
