[← Month 5 overview](<../Month5.md>) · [← Session 0](<Month5CurrSession0.md>) · [Session 2 →](<Month5CurrSession2.md>)

## Session 1 — Bytes before BPE

### What you should have working at the end

- A byte-observation table showing how Python characters and UTF-8 bytes differ for English, whitespace, accented Latin, emoji, and Tamil text.
- `bpe/pairs.py` with `get_pair_counts(ids)` and `merge_pair(ids, pair, new_id)`.
- `tests/test_pairs.py` covering empty, tiny, nonmatching, repeated, overlapping, and end-of-sequence cases.
- A five-line explanation of character count versus byte count versus token count.

Budget: about 3 hours: 35 minutes of video (about 1 hour with pauses and notes) and 2 hours of code and tests. Checkpoint: stop after Part 3 if you split the session.

### What carries over and what is new

| Month 4 `CharTokenizer` | Session 1 |
|---|---|
| One ID per distinct character seen in the corpus (65 IDs) | One ID per possible byte value (256 IDs), fixed before seeing any corpus |
| An unknown character raises an error | No text is unknown: every string has a UTF-8 byte sequence |
| Token = one character | Token = a byte sequence: one byte now, merged sequences from Session 2 |
| Vocabulary is learned only in the sense of "which characters appear" | Vocabulary will grow by learned merges (Session 2) |

The utilities in this session involve no neural network. They are plain functions on lists of integers.

### Lecture plan for this session

Video: [Karpathy — Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) (2h13m in total). This session covers **00:00:00 → 00:34:58**, about 35 minutes, in three blocks. Code after each block, not after the whole video.

| Block | Watch | Chapters in the block | Then do |
|---|---|---|---|
| A | [00:00:00](https://www.youtube.com/watch?v=zduSFxRajkE&t=0s) → 00:14:56 | intro, GPT-2 paper, tokenization issues · tokenization by example in a web UI (tiktokenizer) | Part 1 |
| B | [00:14:56](https://www.youtube.com/watch?v=zduSFxRajkE&t=896s) → 00:23:50 | Python strings, Unicode code points · UTF-8/16/32 byte encodings · daydreaming: deleting tokenization | Parts 2–3 |
| C | [00:23:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s) → 00:34:58 | BPE walkthrough · starting the implementation · counting pairs · merging the most common pair | Parts 4–7 |

**Stop at [00:34:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=2098s)**, where he adds the training while-loop. Session 2 starts from that exact point.

### Before coding: predict

In `notes/session-01.md`:

1. Are a Python character, a UTF-8 byte, and a model token the same thing?
2. Why can the same number of visible characters require different numbers of bytes?
3. If every byte already has an ID, what does a learned merge add?
4. Guess the byte count of `"வணக்கம்"` and of `"👋🏽"` before Part 2 measures them.

### Part 1 — Watch block A: why tokenization matters

Watch [00:00:00 → 00:14:56](https://www.youtube.com/watch?v=zduSFxRajkE&t=0s). He opens on the 65-character Shakespeare tokenizer from the GPT lecture, which is your Month 4 `CharTokenizer`, and explains why real models need something else.

Write in `notes/session-01.md`:

1. His list of oddities caused by tokenization: spelling, string reversal, non-English languages, arithmetic, Python indentation, trailing-whitespace warnings, "SolidGoldMagikarp". You will see why each happens in Session 3.
2. GPT-2's numbers from the paper: a vocabulary of 50,257 and a context of 1,024 tokens. Your Month 5 model uses the same context length with a vocabulary about 100× smaller.
3. In the web-UI demo, why do the same word with and without a leading space, or with different capitalization, get different tokens?
4. *If the model used only the 256 byte IDs, what would happen to the amount of text a 1024-position context can hold?* You answer this with a measured bytes-per-token value in Session 3, Part 9.

Optional, 10 minutes: open [tiktokenizer](https://tiktokenizer.vercel.app), paste the Part 2 strings, and compare token counts for `gpt2` and `cl100k_base`.

### Part 2 — Look at the bytes yourself

Watch block B first: [00:14:56 → 00:23:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=896s). He uses `ord()` and `list(text.encode("utf-8"))`, explains why UTF-16 and UTF-32 waste bytes on English, and why a raw 256-byte vocabulary would stretch text into very long sequences. The "deleting tokenization" chapter is a short aside: note it, but do not act on it. Then reproduce what he showed on your own strings.

Create `bpe/explore_bytes.py`. For each string below, print `repr(text)`, `len(text)`, `len(text.encode("utf-8"))`, and `list(text.encode("utf-8"))`. For the non-ASCII strings, also print each byte in binary (`f"{b:08b}"`).

```text
"hello"   "Hello, world!"   "  " (two spaces)   "\n"   "\t"
"naïve"   "👋"   "👋🏽"   "வணக்கம்"   "First Citizen:\n"
```

Fill this table in your notes:

| Text | `len(text)` | UTF-8 bytes | Bytes per character |
|---|---:|---:|---:|
| `"hello"` | | | |
| ... | | | |

Then write down these observations:

1. Every ASCII character is one byte, and that byte's value equals `ord(c)`.
2. In the binary output of `"ï"` and the Tamil bytes, find the lead-byte patterns: `110xxxxx` starts a 2-byte character, `1110xxxx` a 3-byte one, `11110xxx` a 4-byte one, and every continuation byte is `10xxxxxx`. Explain how a decoder can always find where a character starts.
3. `"👋🏽"` is **two** code points (the hand plus a skin-tone modifier). What you see as one symbol is two characters to Python and eight bytes to UTF-8.
4. Load the full `data/tinyshakespeare.txt`. Check `text.isascii()` and whether `len(text) == len(text.encode("utf-8"))`. It is pure ASCII: 1,115,394 characters and 1,115,394 bytes. Consequence: a tokenizer trained on this file never sees a byte ≥ 128, so it cannot learn any merge for Tamil or emoji. You will use this fact in the Part 8 questions and measure it in Session 3.

Done when: you can predict the byte count of a new string that mixes ASCII, an accented letter, and an emoji, before running it.

### Part 3 — Draw the whole pipeline once

On paper, draw both directions:

```text
encode:  str ──utf-8──▶ bytes ──list()──▶ IDs in 0..255 ──learned merges──▶ token IDs in 0..V-1 ──embedding lookup──▶ vectors
decode:  token IDs ──vocab[id] gives bytes──▶ concatenate ──utf-8 decode──▶ str
```

Mark which arrows are **learned** (only the merges, in Session 2), which are **fixed rules** (UTF-8, `list()`, concatenation), and which belong to the **model** (the embedding lookup, Session 4). Session 3 implements the decode row exactly as drawn: concatenate first, then decode UTF-8 once.

Sitting checkpoint.

### Part 4 — Watch block C, pausing where he asks you to

Watch [00:23:50 → 00:34:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s):

- [00:23:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s) **BPE walkthrough** on the Wikipedia example `aaabdaaabac`: `aa → Z`, then `ab → Y`, then `ZY → X`. Session 2, Part 2 asks you to trace this string with your own tie rule. Write down the Wikipedia result now so you can compare.
- [00:28:35](https://www.youtube.com/watch?v=zduSFxRajkE&t=1715s) **Counting consecutive pairs.** He invites you to write the function yourself before he shows his. **Pause the video here and do Part 5.** Then watch his `get_stats` and compare.
- [00:30:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=1836s) **Merging the most common pair.** **Pause again, do Part 6**, then watch his `merge`. Check it against his toy example: `[5, 6, 6, 7, 9, 1]` with `(6, 7) → 99` gives `[5, 6, 99, 9, 1]`.

His names map to yours as follows: `get_stats` → `get_pair_counts`, `merge` → `merge_pair`. His first merge on a long text shortens the token list by exactly the number of occurrences of the top pair (616 → 596, so 20 occurrences). Make Part 7 check the same invariant.

Stop at 00:34:58.

### Part 5 — Implement `get_pair_counts`

In `bpe/pairs.py`:

```python
def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    ...
```

Rules:

1. Count every adjacent pair `(ids[i], ids[i + 1])`, **including overlapping ones**: `[7, 7, 7]` gives `{(7, 7): 2}`.
2. Return a plain `dict` whose insertion order is first-appearance order. Session 2's tie rule depends on this order, so do not sort the keys and do not use a `set` or `Counter.most_common`.
3. An empty or single-element input returns `{}`.
4. Do not modify `ids`.

Counting allows overlaps, but merging does not. The next part shows why the two differ.

### Part 6 — Implement `merge_pair`

```python
def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    ...
```

Scan left to right. When `(ids[i], ids[i + 1]) == pair`, emit `new_id` and jump to `i + 2`. Otherwise emit `ids[i]` and move to `i + 1`. Return a new list.

Trace these by hand before running anything:

| Input | Pair → new ID | Output |
|---|---|---|
| `[a, a, a]` | `(a, a) → X` | `[X, a]`: the first two elements are consumed, so the third cannot pair with the second |
| `[a, a, a, a]` | `(a, a) → X` | `[X, X]` |
| `[1, 2, 1, 2]` | `(1, 2) → 9` | `[9, 9]` |
| `[3, 1, 2]` | `(1, 2) → 9` | `[3, 9]`: the pair at the very end |

So `get_pair_counts([a, a, a])` reports `(a, a)` twice, yet one merge pass replaces it only once. Write one sentence explaining why this is not a contradiction: one counts possible positions, the other commits to non-overlapping replacements.

### Part 7 — Tests

Create `tests/test_pairs.py`:

- `get_pair_counts([]) == {}` and `get_pair_counts([5]) == {}`.
- `get_pair_counts([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}`, and its key order is first-seen: `[(1, 2), (2, 3), (3, 1)]`.
- Overlapping counts: `[7, 7, 7]` → `{(7, 7): 2}`.
- `merge_pair` on an empty list and on a single element returns them unchanged.
- A nonmatching pair leaves the sequence unchanged.
- The four traces from Part 6, plus the lecture's example: `merge_pair([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]`.
- When the pair cannot overlap with itself (`a != b`), the merged length is `len(ids) - counts[pair]`, the invariant from the lecture's 616 → 596. Write down why `(a, a)` pairs break this equation.
- The input list is not mutated by either function.

Run `python -m pytest tests/test_pairs.py -q` from inside `Month 5/`.

### Part 8 — Explain

Write the five-line explanation of **character count vs byte count vs token count**, using numbers from your Part 2 table.

Answer without notes:

- Why does a byte tokenizer trained only on English still have a representation for valid Tamil text?
- Does being representable imply equal compression or equal model quality across languages? (Use Part 2, observation 4.)
- Why must whitespace survive tokenization? What would the model fail to learn about TinyShakespeare's speaker labels and line breaks if it did not?

### Deliverable

- `bpe/explore_bytes.py` and the byte-observation table.
- `bpe/pairs.py` and `tests/test_pairs.py`.
- `notes/session-01.md` with predictions, observations, the pipeline drawing, and the explanations.

### Exit criteria

- [ ] Pair counts (overlapping) and non-overlapping replacement are correct and tested.
- [ ] You can draw the string → UTF-8 bytes → token IDs pipeline in both directions.
- [ ] No neural-network training is involved in these utilities.

### Bridge to Session 2

`get_pair_counts` followed by `merge_pair` is **one step** of BPE training. Session 2 puts these two calls in a loop: count, choose the most frequent pair, give it the next ID, replace it, record the merge, and repeat until the vocabulary reaches 512. The first-appearance order you preserved in Part 5 becomes the tie rule for that loop.
