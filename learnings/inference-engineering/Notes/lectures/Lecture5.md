# Lecture 5 — From Bytes to a Cached GPT

Revision notes for Month 5 (Sessions 0–11). Read them top to bottom to rebuild the chain from memory. Text becomes UTF-8 bytes, a byte-level BPE tokenizer turns the bytes into 512 token IDs, and those tokens train a larger GPT with a 1,024-token context. The same GPT is then made to generate without recomputing its past: first on paper, then in one attention layer, then in the whole model. Tests show that the cached path gives the same numbers as the full recomputation, and a benchmark with per-step timings explains how much time that saves and where the rest goes. Every number is a real output recorded in the scripts, notebooks, run logs or notes, or simple arithmetic on one. A few short checks were run while these notes were compiled, and each one is labelled where it appears.

**How to use these notes:** Parts 1–19 give the ideas, the code and the results in learning order. Part 20 collects the results, Part 21 the mistakes that were hit and fixed, and Part 22 is a self-check.

| Part | Topic | Source files |
|---|---|---|
| 1 | The starting point: a verified GPT package | [month4_baseline.py](../../Month%205/scripts/month4_baseline.py), [gpt/config.py](../../Month%205/gpt/config.py) |
| 2 | Text as bytes, and the two list operations BPE repeats | [bpe/pairs.py](../../Month%205/bpe/pairs.py), [test_pairs.py](../../Month%205/test/test_pairs.py) |
| 3 | Training the merge table | [bpe/tokenizer.py](../../Month%205/bpe/tokenizer.py), [bpe/train_tokenizer.py](../../Month%205/bpe/train_tokenizer.py), [merge_log_512.txt](../../Month%205/artifacts/merge_log_512.txt) |
| 4 | Encode by rank, decode through bytes, save and reload | [bpe/tokenizer.py](../../Month%205/bpe/tokenizer.py), [bpe.json](../../Month%205/artifacts/bpe.json) |
| 5 | BPE tokens meet the GPT | [scripts/bpe_model.py](../../Month%205/scripts/bpe_model.py), [gpt/model.py](../../Month%205/gpt/model.py), [month4_baseline.py](../../Month%205/scripts/month4_baseline.py) |
| 6 | Training with a fixed validation protocol | [gpt/evaluate.py](../../Month%205/gpt/evaluate.py), [gpt/train.py](../../Month%205/gpt/train.py), [session5.md](../../Month%205/session5.md), [biggermodel_session5.md](../../Month%205/biggermodel_session5.md) |
| 7 | Tying the checkpoint to its tokenizer | [session11.ipynb](../../Month%205/scripts/session11.ipynb), [session11_stamp_tokenizer.ipynb](../../Month%205/scripts/session11_stamp_tokenizer.ipynb), [gpt/checkpoint.py](../../Month%205/gpt/checkpoint.py), [gpt/artifacts.py](../../Month%205/gpt/artifacts.py), [test_fingerprint.py](../../Month%205/test/test_fingerprint.py) |
| 8 | A fair uncached generator | [gpt/generate.py](../../Month%205/gpt/generate.py), [test_generate.py](../../Month%205/test/test_generate.py) |
| 9 | Why old keys and values can be reused: one layer | [session6 - why kv cache.md](../Month5Notes/session6%20-%20why%20kv%20cache.md), [make_attn_fixture.ipynb](../../Month%205/scripts/make_attn_fixture.ipynb) |
| 10 | The same argument through every layer, and what breaks it | [session 6.md](../Month5Notes/session%206.md) |
| 11 | The cached attention layer and the offset mask | [gpt/model.py](../../Month%205/gpt/model.py), [attention_block_kvcache.ipynb](../../Month%205/scripts/attention_block_kvcache.ipynb), [test_attention_cache.py](../../Month%205/test/test_attention_cache.py) |
| 12 | SDPA with a cache: three mask cases | [gpt/model.py](../../Month%205/gpt/model.py), [session8_test_parity.ipynb](../../Month%205/scripts/session8_test_parity.ipynb) |
| 13 | The cache through the whole model | [gpt/model.py](../../Month%205/gpt/model.py), [forwarding_cache.ipynb](../../Month%205/scripts/forwarding_cache.ipynb), [session7_checkpoint.py](../../Month%205/scripts/session7_checkpoint.py) |
| 14 | `generate_cached`: one prefill, then one token at a time | [gpt/generate.py](../../Month%205/gpt/generate.py), [generate_cached.ipynb](../../Month%205/scripts/generate_cached.ipynb), [session 7.md](../Month5Notes/session%207.md) |
| 15 | Proving that the two paths agree | [test_kv_cache.py](../../Month%205/test/test_kv_cache.py), [session8_test_parity.py](../../Month%205/scripts/session8_test_parity.py), [session 8.md](../Month5Notes/session%208.md) |
| 16 | The benchmark | [benchmark.py](../../Month%205/benchmarks/benchmark.py), [make_table.py](../../Month%205/benchmarks/make_table.py), [session 9.md](../Month5Notes/session%209.md) |
| 17 | Counting the work that was removed | [session9_flop_compare.ipynb](../../Month%205/scripts/session9_flop_compare.ipynb), [session10_count_calls_part1.ipynb](../../Month%205/scripts/session10_count_calls_part1.ipynb) |
| 18 | Where the time goes | [per_step.py](../../Month%205/benchmarks/per_step.py), [per_step.csv](../../Month%205/benchmarks/per_step.csv), [session 10.md](../Month5Notes/session%2010.md) |
| 19 | What the cache costs: memory and copying | [session10_count_calls_part1.ipynb](../../Month%205/scripts/session10_count_calls_part1.ipynb), [session 10.md](../Month5Notes/session%2010.md) |
| 20 | Results (real numbers, from the recorded outputs) | all |
| 21 | Mistakes hit and fixed | all |
| 22 | Self-check | all |

The month has two halves. **Parts 1–7 change what one token is.** That sets the vocabulary, the context length and the model that gets trained. **Parts 8–19 change what one new token costs.** A token's keys and values never change once they are computed, so they can be stored instead of recomputed. The stored version must first give the same logits, and only then is its speed worth measuring.

---

## Part 1 — The starting point: a verified GPT package

Almost every result this month is a comparison: a new tokenizer against the old one, a cached model against an uncached one. A comparison needs a fixed starting point. Session 0 moved the Month 4 GPT into a package and checked that it still behaves as it did.

### 1.1 The layout

```text
Month 5/
  bpe/         pairs.py, tokenizer.py, train_tokenizer.py
  gpt/         config.py, tokenizer.py (characters), data.py, model.py, generate.py,
               evaluate.py, checkpoint.py, artifacts.py, train.py
  scripts/     one notebook or script per experiment
  test/        pytest files
  benchmarks/  benchmark.py, make_table.py, per_step.py and their CSV files
  artifacts/   bpe.json, the token files, the checkpoints
```

Two notes from the daily log of 21 November:

- Splitting the code into packages makes it easier to concentrate on the one place that matters for the current task.
- `.vscode/settings.json` points the notebook root and `sys.path` at the current month's folder. After that, a cell run interactively behaves like the same file run in the terminal: `from gpt.model import ...` and `./artifacts/...` resolve the same way in both.

### 1.2 One configuration object

```python
@dataclass
class GPTConfig:
    vocab_size:int
    block_size:int
    n_embd:int
    n_head:int
    n_layer:int
    dtype:torch.dtype
    device:str = "cpu"
    dropout:float = 0.2

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_head:{self.n_head} is not a divisor of n_embd:{self.n_embd}"
```

Every module reads its shape from this one object, so a new tokenizer or a longer context is a change of two numbers here. The symbols used from now on:

| Symbol | Meaning |
|---|---|
| `V` | vocabulary size |
| `T` | sequence length of one forward call; also the context length `block_size` |
| `C`, `H`, `D` | embedding width, number of heads, head size `C / H` |
| `L` | number of layers |
| `P` | prompt length; inside a cached attention call, the number of positions already stored |
| `N` | number of new tokens to generate |
| `S` | number of keys a query can be compared with, `P + T` |

### 1.3 The baseline numbers

`month4_baseline.py` loads the Month 4 Run 4.2 checkpoint into the package model (`V = 65, T = 256, C = 128, H = 4, L = 6`) and records what it does:

| Check | Value |
|---|---|
| Parameters | 1,236,289, equal to a formula function that counts them from the config |
| Train loss, 200 random batches of 64, seed 1337 | 1.0514765977859497 |
| Validation loss, same protocol | 1.4422640800476074 (Run 4.2 logged 1.444) |
| Generation of 100,000 characters, CPU | 127.94776677417994 tokens/s, about 13 minutes |

The random batches differ from the ones Run 4.2 used, so agreement within about 0.02 is the expected result, not an exact match. The script runs again in Part 13, after the attention code has been rewritten, and gives exactly the same values. That second run is the reason for recording them.

> **Rule to remember:** before changing a system, record a few numbers that must stay the same. Rerun them after every change that is supposed to preserve behaviour.

---

## Part 2 — Text as bytes, and the two list operations BPE repeats

### 2.1 Why start from bytes

The Month 4 `CharTokenizer` builds its vocabulary from the characters of one text and raises `ValueError` for any other character. Bytes remove that problem. UTF-8 writes every character as 1 to 4 bytes, and a byte has only 256 possible values. So 256 base tokens can spell any text in any language, and every input can be encoded.

| Character | `ord` | UTF-8 bytes |
|---|---:|---|
| `a` | 97 | `[97]` |
| `안` | 50504 | `[236, 149, 136]` |
| `👋` | 128075 | `[240, 159, 145, 139]` |

The same `안` in the three Unicode encodings:

```text
utf-8   [236, 149, 136]
utf-16  [255, 254, 72, 197]
utf-32  [255, 254, 0, 0, 72, 197, 0, 0]
```

UTF-16 and UTF-32 begin with a byte-order mark (`255, 254`) and pad small code points with zeros. UTF-8 keeps plain English at one byte per character with no padding, which makes it the best raw material for a tokenizer.

### 2.2 Why bytes alone are a poor vocabulary

One token is one step of sequence length. With raw bytes, a 1,024-token context holds 1,024 English characters, and attention pays for every one of them. **Byte Pair Encoding (BPE)** gives frequent neighbouring pairs an ID of their own. The sequence gets shorter and the vocabulary gets larger. That is the whole trade.

BPE needs only two operations on a list of IDs: count the neighbouring pairs, and replace one pair with a new ID.

### 2.3 Count the pairs

```python
def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    counts = {}
    for a, b in zip(ids, ids[1:]):               # each ID with its right neighbour
        counts[(a,b)] = counts.get((a,b), 0) + 1
    return counts
```

A Python dictionary keeps insertion order, so the pairs are stored in the order in which they first appear. That detail decides ties in Part 3.

### 2.4 Merge one pair

```python
def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2                               # both members are consumed
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids
```

- `i += 2` after a merge means that a token can take part in only one merge.
- `i < len(ids) - 1` is tested first, so `ids[i + 1]` never reads past the end.
- The result goes into a new list. Deleting inside the list being walked shifts every later index, and the tests also check that the input list is left as it was.

The example at the bottom of `pairs.py`:

```text
ids                          [7, 1, 2, 7, 7, 7, 1]
get_pair_counts(ids)         {(7, 1): 2, (1, 2): 1, (2, 7): 1, (7, 7): 2}
max(counts, key=counts.get)  (7, 1)          tie with (7, 7): the first one seen wins
merge_pair(ids, (7, 1), 8)   [8, 2, 7, 7, 8]
```

### 2.5 The overlap case

`[7, 7, 7]` contains the pair `(7, 7)` at positions 0–1 and at positions 1–2, so its count is 2. Both occurrences share the middle 7, so only one merge is possible and the result is `[99, 7]`.

When the two IDs differ, two occurrences can never share a token. Each merge then removes exactly one element:

$$\text{length after} = \text{length before} - \text{count}(a, b) \qquad \text{when } a \ne b$$

`test_pairs.py` checks this rule for pairs of different IDs, and checks separately that it breaks for `(7, 7)`.

> **Rule to remember:** a pair count says how often a pair is *seen*. For a pair of equal IDs that is more than how often it can be *merged*.

---

## Part 3 — Training the merge table

Training a BPE tokenizer uses no gradients. It repeats one step: count all neighbouring pairs, take the most frequent one, give it the next free ID, and replace it everywhere.

### 3.1 The loop

```python
num_merges = vocab_size - self.vocab_size                  # 512 - 256 = 256 merges
ids = list(map(int, text.encode("utf-8")))

for i in range(num_merges):
    counts = get_pair_counts(ids)
    if len(counts) == 0:
        break
    max_occurence_pair = max(counts, key=counts.get)       # most frequent pair
    new_token = self.vocab_size                            # a property: len(self.vocab)
    self.vocab[new_token] = self.vocab[max_occurence_pair[0]] + self.vocab[max_occurence_pair[1]]
    self.merges[max_occurence_pair] = new_token
    ids = merge_pair(ids, max_occurence_pair, new_token)
```

It fills two tables:

| Table | Maps | Used by |
|---|---|---|
| `merges` | (left ID, right ID) → new ID, in training order | `encode` |
| `vocab` | ID → its bytes | `decode` |

Line by line:

- **`new_token = self.vocab_size`.** `vocab` grows by one entry per merge, so its current length is always the next free ID.
- **`vocab[a] + vocab[b]` joins bytes.** Every ID, however many merges deep, expands to its full bytes with one lookup.
- **The next count runs on the merged list.** That is how a later merge can be built from an earlier one.
- **Ties go to the pair seen first.** `max` returns the first maximum, and the dictionary is in order of first appearance. The same text therefore always gives the same table.

The loop was first written flat on a sample text of 24,533 bytes (`bpe/train_tokenizer.txt`) with a vocabulary of 276, which is 20 merges, and then moved into the class.

### 3.2 What it learned

The first merges in `bpe.json`, trained on TinyShakespeare (`␣` marks a space, `\n` a newline):

| ID | Pair | Bytes |
|---:|---|---|
| 256 | (101, 32) | `e␣` |
| 257 | (116, 104) | `th` |
| 258 | (116, 32) | `t␣` |
| 259 | (115, 32) | `s␣` |
| 260 | (100, 32) | `d␣` |
| 261 | (44, 32) | `,␣` |
| 262 | (111, 117) | `ou` |
| 263 | (101, 114) | `er` |
| 264 | (105, 110) | `in` |
| 265 | (121, 32) | `y␣` |
| 266 | (97, 110) | `an` |
| 267 | (58, 10) | `:\n` |

The list describes the text. Half of these merges are the end of a word plus the space after it. ID 267 closes the line with the speaker's name, and every speech in a play starts with one.

Later merges stand on earlier ones: 273 is `␣th`, made from (32, 257), and 479 is `␣that␣`, made from (273, 311). The longest tokens have 6 bytes, and there are four of them: `␣this␣` (477), `␣that␣` (479), `,␣and␣` (503) and `,\nAnd␣` (422).

### 3.3 Two training runs

| | `train_tokenizer.py` | `bpe.json` |
|---|---|---|
| Trained on | the 90 % training split | the full text |
| Saved as | `merge_log_512.txt` | `artifacts/bpe.json` |
| Characters per token, training split | 1.96 | 1.96 |
| Characters per token, validation split | 1.94 | 1.96 |

The two tables agree on the first 11 merges and part at ID 267, which is `or` in the split-trained table and `:\n` in `bpe.json`. Every model from Part 5 on uses `bpe.json`. Its merges were chosen on a text that includes the validation part, by pair frequency alone. The model weights were trained on the training split only.

`train_tokenizer.py` also timed itself: 28.448 seconds for 256 merges, about 0.11 seconds per merge. Each iteration counts every pair again, in a list that starts at about one million IDs.

> **Rule to remember:** a BPE tokenizer *is* its ordered list of merges. The same pairs in a different order are a different tokenizer.

---

## Part 4 — Encode by rank, decode through bytes, save and reload

### 4.1 Encode

New text must be merged in the order in which training created the merges. The ID doubles as the rank: a lower ID was learned earlier.

```python
def encode(self, text: str) -> list[int]:
    tokens = list(map(int,text.encode('utf-8')))
    while len(tokens) >= 2:
        pair = get_pair_counts(tokens)
        min_pair = min(pair.keys(), key=lambda p: self.merges.get(p, float("inf")))
        if min_pair not in self.merges:
            break
        new_token = self.merges[min_pair]
        tokens = merge_pair(tokens, min_pair, new_token)
    return tokens
```

- Here `get_pair_counts` is used only for the set of pairs that are present. The counts do not matter, because the frequencies were settled during training.
- `self.merges.get(p, inf)` ranks unknown pairs last. If even the best pair is unknown, then all of them are, and the loop stops.
- One pass merges every occurrence of one pair.

**Why the earliest merge first?** A later merge is defined in terms of earlier ones. ID 484 is the pair (280, 258), so it can form only after 280 and 258 exist. Replaying in training order gives new text the same treatment that the training text got.

### 4.2 A worked trace

Encoding `test th`, recorded in `session11.ipynb` as `[116, 484, 257]`:

| Pass | IDs | Known pairs present | Chosen (lowest ID) |
|---:|---|---|---|
| 1 | `[116, 101, 115, 116, 32, 116, 104]` | `es` 280, `st` 296, `t␣` 258, `␣t` 391, `th` 257 | `th` → 257 |
| 2 | `[116, 101, 115, 116, 32, 257]` | `es` 280, `st` 296, `t␣` 258, `␣th` 273 | `t␣` → 258 |
| 3 | `[116, 101, 115, 258, 257]` | `es` 280, `st␣` 310 | `es` → 280 |
| 4 | `[116, 280, 258, 257]` | `est␣` 484 | `est␣` → 484 |
| 5 | `[116, 484, 257]` | none | stop |

The result reads `t` + `est␣` + `th`. Pass 2 shows what "by rank" means. The longer token `␣th` was available, but `t␣` was learned earlier, so it goes first and takes the space. Encoding follows training order. It does not search for the longest match.

### 4.3 Decode

```python
def decode(self, tokens: list[int]) -> str:
    out = b"".join(self.vocab[t] for t in tokens)
    out = out.decode('utf-8', errors="replace")
    return out
```

All bytes are joined **before** the UTF-8 decoding. One token may hold only part of a character: `👋` is four byte tokens here, and none of them is valid text on its own. `errors="replace"` turns an impossible byte sequence into `�`. An untrained model prints many of them, because it emits byte tokens in random order (Part 6.6).

### 4.4 Save and load

```python
# save
for (a,b), ntoken in self.merges.items():
    merges_list.append([a,b,ntoken])             # JSON keys cannot be tuples, so store triples
file_content['merges'] = merges_list
file_content['training_text_hash'] = hash        # sha256 of the training text

# load
self.merges = {(a,b):new_token for a,b,new_token in loaded_data['merges']}
self.vocab = {i:bytes([i]) for i in range(256)}
for idx, (key, value) in enumerate(self.merges.items()):
    self.vocab[idx+256] = self.vocab[key[0]] + self.vocab[key[1]]
```

Only `merges` is stored. `vocab` is rebuilt from it. That works in one pass because the list keeps training order, so each merge refers only to IDs that are already in the table. The rebuild has a side effect that becomes important in Part 7: after a load, `merges` and `vocab` always agree with each other.

### 4.5 What the merges buy

The recorded compression with `bpe.json`:

| Text | Bytes | Tokens | Bytes per token |
|---|---:|---:|---:|
| First 10,000 validation characters | 10,000 | 5,053 | 1.98 |
| `To be, or not to be, that is the question.` | 42 | 17 | 2.47 |
| `வணக்கம்` | 21 | 21 | 1.00 |
| Training split | 1,003,854 | 511,316 | 1.96 |
| Validation split | 111,540 | 56,894 | 1.96 |

- 1,024 tokens now hold about 2,010 characters of this text. With raw bytes they held 1,024.
- The Tamil word has 7 code points and 21 bytes, and it stays at 21 tokens. The merges were learned from Shakespeare, so none of them applies. The word still encodes and decodes correctly, which is the benefit of starting from bytes.

The round trip `decode(encode(x)) == x` was asserted for both full splits, for a plain English sentence, and for a line of full-width letters, boxed letters, flags and an emoji.

> **Rule to remember:** encode by merge rank, decode by bytes. Join all the bytes first, then turn them into text once.

---

## Part 5 — BPE tokens meet the GPT

### 5.1 What a new tokenizer changes in the model

The Transformer sees only integer IDs, so a new tokenizer reaches it in two places:

| Change | Affects |
|---|---|
| `V`: 65 → 512 | rows of the token embedding, columns of the output layer |
| `T`: 256 → 1,024 | rows of the position embedding, size of the causal mask |

The attention and feed-forward weights depend only on `C`. Their code stayed as it was in Month 4.

Encoding counts all pairs again for every merge, which takes time on a million characters. So both splits were encoded once and pickled: 511,316 training IDs and 56,894 validation IDs. When they are loaded, `assert max(train_tokens) < tokenizer.vocab_size` confirms that every ID has a row in the embedding table.

### 5.2 Counting parameters by formula

`month4_baseline.py` holds a function that computes the count from a config. It was checked on the Month 4 model and then used to size the new one. The totals below equal the counts that the training runs printed:

| Block | Formula | Month 4 model | Small BPE model | Big BPE model |
|---|---|---:|---:|---:|
| `V / T / C / H / L` | | 65 / 256 / 128 / 4 / 6 | 512 / 256 / 128 / 4 / 6 | 512 / 1,024 / 384 / 6 / 6 |
| Token embedding | `V·C` | 8,320 | 65,536 | 196,608 |
| Position embedding | `T·C` | 32,768 | 32,768 | 393,216 |
| One block | `12C² + 9C` | 197,760 | 197,760 | 1,772,928 |
| All blocks | `L(12C² + 9C)` | 1,186,560 | 1,186,560 | 10,637,568 |
| Final LayerNorm | `2C` | 256 | 256 | 768 |
| Output layer | `C·V + V` | 8,385 | 66,048 | 197,120 |
| **Total** | | **1,236,289** | **1,351,168** | **11,425,280** |

Where `12C² + 9C` comes from: four attention matrices without bias give `4C²`, the feed-forward pair `C → 4C → C` with biases gives `8C² + 5C`, and two LayerNorms give `4C`.

Two things to read from the table:

- The new vocabulary alone adds only 114,879 parameters to the small model. Almost all of the growth to 11.4 million comes from tripling `C`, because the blocks grow with `C²`.
- `H` is not in the formula. Heads split `C` into parts. They add no weights.

### 5.3 Shape ledger for the big model

| Step | Shape |
|---|---|
| Token IDs | `[B, T]` |
| Token + position embedding | `[B, T, 384]` |
| Q, K, V split into heads | `[B, 6, T, 64]` |
| Attention scores | `[B, 6, T, T]` |
| Heads joined, output projection | `[B, T, 384]` |
| Feed-forward | `[B, T, 1536]` → `[B, T, 384]` |
| Logits | `[B, T, 512]` |

### 5.4 The first loss

A fresh model should guess uniformly over 512 tokens, which costs `ln 512 = 6.238` nats. The recorded first loss is `6.3984`, and every gradient is finite after `backward()`. The two training runs in Part 6 start between 6.40 and 6.42. A start close to uniform means that the pipeline is wired correctly: the right vocabulary size, the right targets, and an output layer without strong preferences.

### 5.5 `last_logits_only`

Generation reads only the last row of logits, so the model can skip the output layer for all the other rows:

```python
out = self.repeated_attention(out, kv_cache=kv_cache)
if last_logits_only: #take only the last row to create a prob
    out = out[:, -1, :]                          # [B, T, C] -> [B, C]
out = self.last_linear(out)                      # [B, V] instead of [B, T, V]
```

A test compares the result with the last row of the full logits, and they match. This saves work in the **head** only. The blocks still process every position, because the last position attends to all of them. Removing that larger cost is the subject of Parts 9–14.

### 5.6 The first smoke test

The BPE model ran 40 training steps on the CPU, was saved, reloaded and sampled. That checkpoint stored the `GPTConfig` object itself. `torch.load(..., weights_only=True)` accepts only tensors and plain Python types, so loading it needed an exception:

```python
with torch.serialization.safe_globals([GPTConfig]):
    details = torch.load("bpe_model_base.pth", weights_only=True)
```

Part 6.7 stores plain values instead, and the exception is gone.

---

## Part 6 — Training with a fixed validation protocol

### 6.1 A validation number that can be compared with itself

Month 4 estimated the validation loss from random batches. This month the lowest validation loss decides which checkpoint is kept, so two evaluations should differ only because the *model* changed. The windows are therefore fixed:

```python
def make_val_windows(val_ids: torch.Tensor, T: int) -> list[int]:
    n_windows = (len(val_ids) - 1) // T          # a window needs T + 1 IDs: inputs and shifted targets
    return [i * T for i in range(n_windows)]     # 0, T, 2T, ... without overlap
```

```python
loss_sum = F.cross_entropy(
    logits.reshape(-1, logits.size(-1)).float(),
    y.reshape(-1),
    reduction="sum",  # sum, NOT mean: each token counts once
)
total_nll += loss_sum.item()
n_targets += y.numel()
...
return total_nll/n_targets
```

- **Why sum, then divide once?** The last batch can be smaller. A mean of batch means gives the tokens in that batch extra weight. A sum over all tokens treats every token the same.
- **What does the number average over?** Inside a window, target `t` sees `t` earlier tokens. The result covers contexts of every length from 1 to `T`.
- The evaluation sets `eval()` and restores the previous mode in a `finally` block, so training continues in the right mode even if the evaluation fails.

For the big model this gives `(56,894 − 1) // 1,024 = 55` windows, or 56,320 scored tokens, the same ones every time. The window starts are saved inside the checkpoint as `val_meta`.

### 6.2 The setup of the big run

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.95), weight decay 0.1 on tensors with 2 or more dimensions |
| Schedule | linear warm-up for 200 steps, then cosine down to 0.1 × lr |
| Gradient clipping | norm 1.0 |
| Batch, context, dropout, seed | 32, 1,024, 0.2, 100 |
| Evaluation | every 250 steps, on both splits |
| Patience | 3 evaluations without an improvement of at least 0.01 |

The manual attention lines were replaced with `F.scaled_dot_product_attention` (SDPA) in this session "for better memory management" (daily log, 10 December). The reason is one tensor. The manual path builds `[32, 6, 1024, 1024]` scores in every layer, which is 805 MB in float32. SDPA returns the same output without keeping that tensor.

### 6.3 Two runs

The logs print "Epoch", but each one is a single optimizer step.

**Small model:** `V 512, T 256, C 128, H 4, L 6`, 1,351,168 parameters, 0.17 s per step, start 6.41240 / 6.41612.

| Step | Train | Validation |
|---:|---:|---:|
| 2,000 | 2.46185 | 3.00293 |
| **4,000** | 2.17042 | **2.96252** |
| 6,000 | 1.98744 | 2.97677 |
| 10,000 | 1.70117 | 3.09382 |
| 14,000 | 1.53221 | 3.16436 |
| 20,000 | 1.42061 | 3.22487 |

**Big model:** `V 512, T 1,024, C 384, H 6, L 6`, 11,425,280 parameters, 0.97 s per step, start 6.40263 / 6.41223.

| Step | Train | Validation |
|---:|---:|---:|
| 250 | 3.56658 | 3.83377 |
| 500 | 3.13604 | 3.58174 |
| 750 | 2.56774 | 3.19286 |
| **1,000** | 2.20892 | **3.11763** |
| 1,250 | 1.89536 | 3.19574 |
| 2,000 | 0.98510 | 3.80661 |
| 3,000 | 0.32847 | 4.76249 |
| 5,000 | 0.09305 | 5.87067 |
| 7,750 | 0.05289 | 6.69038 |

### 6.4 Reading the curves

- **The big model memorizes.** Validation is best at step 1,000. After that, train falls toward 0.05 while validation more than doubles. It has 11.4 million parameters for 511,316 training tokens, about 22 parameters per token.
- **One step covers a lot of this dataset.** A batch holds `32 × 1,024 = 32,768` tokens, so the whole training set passes by every 15.6 steps. Step 1,000 is already the 64th pass.
- **The small model turns more gently**, at step 4,000, and its best validation loss (2.96252) is the lower of the two.
- **Two different questions, two different tests.** `va < best_val` decides whether to save the checkpoint. `va < best_val - min_delta` decides whether training is still making progress. Patience ran out at step 1,750. The run continued to step 7,750, and the best checkpoint from step 1,000 was safe on disk the whole time.

### 6.5 Nats per token against nats per character

The loss is counted per token, and a token now covers about two characters. To compare models with different tokenizers, divide by the characters per token:

$$\text{nats per character} = \frac{\text{nats per token}}{\text{characters per token}}$$

| Model | Split | Nats per token | Characters per token | Nats per character |
|---|---|---:|---:|---:|
| Small, step 4,000 | train | 2.17042 | 1.96 | 1.107 |
| Small, step 4,000 | validation | 2.96252 | 1.96 | 1.511 |
| Big, step 1,000 | validation | 3.1176 | 1.96 | 1.591 |
| Month 4 character model | validation | 1.4423 | 1 | 1.4423 |

A loss of 2.96 looks twice as bad as 1.44, but per character the gap is small. The run log marks its own target of 1.6 nats per token as not met.

### 6.6 What it writes

Before training, the output is random byte tokens and pieces of words, full of `�`. After training, both samples start from the prompt `Romeo:\n`.

The best checkpoint, step 1,000:

```text
Prevent at to-night?
Your voiced, and from me with suspe and ye,
And dry all dispose so.
Know as appart and think soul to enemy?

LADY CAPULET:
Now shall do so.
```

The latest checkpoint, step 7,750:

```text
What sorrow father? art thou dost thou Romeo?
Dost thou, think'st thou to till my vice in thine:
And what thou hadst the torture
Shall become your country and against the sea?

ROMEO:
Ay, if thou wilt swear not swear it:
```

The step-7,750 sample reads better, and its validation loss is more than twice as high. A sample shows what the model can repeat. The validation loss shows how well it predicts text it was not trained on.

### 6.7 The checkpoint

```python
def save_checkpoint(path, model, optimizer, scheduler, step, config,
                    best_val_nll, val_meta, tokenizer_fingerprint):
    ...
    cfg = dataclasses.asdict(config)
    cfg["dtype"] = str(config.dtype).removeprefix("torch.")   # "float32": a plain string
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "config": cfg,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "best_val_nll": best_val_nll,
        "val_meta": val_meta,
    }, path)
```

The config is a plain dictionary and the dtype is a string, so `weights_only=True` loads the file without exceptions. `config_from_checkpoint` turns `"float32"` back into `torch.float32` with `getattr(torch, ...)` and sets the device of the machine that is loading. A checkpoint trained on a GPU therefore opens on a Mac. The `tokenizer_fingerprint` entry is the subject of Part 7.

> **Rule to remember:** keep the checkpoint with the best validation loss, not the last one. Between different tokenizers, compare losses per character.

---

## Part 7 — Tying the checkpoint to its tokenizer

### 7.1 Two files that only work together

During training, row 257 of the embedding table was used wherever the text had `th`. The *weights* of that row are in `best_checkpoint.pt`. The *meaning* of the row is in `bpe.json`. If the two files stop matching, every shape still fits, loading succeeds and generation runs. Only the meaning of the IDs is wrong.

### 7.2 The experiment: swap two merges

`session11.ipynb` exchanges the IDs of the first two merges, in memory:

```python
tokenizer.merges[(116, 104)] = 256     # th   was 257
tokenizer.merges[(101, 32)] = 257      # e␣   was 256
```

```text
before the swap
  tokenizer.encode('test th') --> [116, 484, 257]
  decoding the same --> test th
  both are same? True

after the swap
  tokenizer.encode('test th') --> [116, 484, 256]
  decoding the same --> test e
  both are same? False
```

The round trip failed because only `merges` was edited. `vocab` still says that 256 is `e␣`.

Now make the same swap in the **file**. `load` rebuilds `vocab` from the merges (Part 4.4), so the two tables agree again:

| Tokenizer | `encode("test th")` | Its own `decode` | What the trained model reads |
|---|---|---|---|
| Real `bpe.json` | `[116, 484, 257]` | `test th` | `test th` |
| Swapped file | `[116, 484, 256]` | `test th` | `test e␣` |

(The second row was run while these notes were compiled.) The round trip passes and `vocab_size` is still 512. The test that caught the swap in memory passes for the swap in the file. A round trip compares the tokenizer with itself. The check that is needed compares it with the tokenizer used in training.

### 7.3 The fingerprint

```python
def fingerprint(self):
    merges_str = str(list(self.merges.items()))
    return hashlib.sha256(merges_str.encode("utf-8")).hexdigest()
```

| Merges | Fingerprint |
|---|---|
| Real `bpe.json` | `08476faa7f38…` |
| After the swap in memory | `3fe9f1531a85…` |

It hashes the merges and their order, because those decide every ID. The other fields in `bpe.json`, such as `training_text_hash`, describe the file. Changing them changes no ID, so they stay out of the fingerprint.

### 7.4 Two values from two places

| Value | Where it comes from |
|---|---|
| Expected | stored in the checkpoint when the model is saved |
| Actual | recomputed from the merges at every load |

The first idea was to paste the hash into `bpe.json`. Then the file vouches for itself: an edit to the merges leaves the old hash sitting next to them, and the checkpoint is never asked. The expected value belongs with the weights, because the weights are what depends on it. The actual value must be computed from the merges in use, because a stored copy describes the file as it once was.

### 7.5 In the code

```python
# gpt/checkpoint.py
def load_checkpoint(path, device, expected_fingerprint=None) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    assert "tokenizer_fingerprint" in ckpt and ckpt["tokenizer_fingerprint"] is not None, "Need a proper fingerprint in the file."
    if expected_fingerprint is not None and ckpt["tokenizer_fingerprint"] != expected_fingerprint:
        raise ValueError("checkpoint was trained with a different tokenizer: "
                         f"{ckpt['tokenizer_fingerprint'][:12]} != {expected_fingerprint[:12]}")
    return ckpt

# gpt/artifacts.py
tokenizer.load(str(tokenizer_path))
...
chkpt = load_checkpoint(str(model_path), device, expected_fingerprint=tokenizer.fingerprint())
```

`train.py` passes `tokenizer.fingerprint()` to every `save_checkpoint` call. `load_artifacts` loads the tokenizer and the model together, so it is the natural place for the comparison, and the benchmark loads everything through it.

### 7.6 Stamping the checkpoint that already existed

The step-1,000 checkpoint was saved before `fingerprint()` was written. A one-off notebook added one key to the loaded dictionary and saved it as a new file:

```python
ckpt = load_checkpoint("artifacts/best_checkpoint.pt", device)
ckpt['tokenizer_fingerprint'] = tokenizer.fingerprint()

torch.save(ckpt, "artifacts/best_checkpoint_tokenizer_stamped.pt")
```

A stamp is a claim: *this* tokenizer produced the training tokens. The evidence, checked in Session 11, is that encoding both splits with `bpe.json` gives exactly the token files the model was trained on, all 511,316 and 56,894 IDs. Adding one key also leaves the weights and the config exactly as they were.

### 7.7 The tests

| Test | What it shows |
|---|---|
| `test_real_artifacts_load` | the real pair of files loads; without this control, a check that always fails passes the next test too |
| `test_swapped_merges_are_refused` | the swapped file raises `ValueError` ("different tokenizer") |
| `test_metadata_change_keeps_fingerprint` | a changed `training_text_hash` still loads |
| `test_checkpoint_without_fingerprint_is_refused` (2 cases) | an absent or `None` fingerprint fails with a clear message |

> **Rule to remember:** a check needs two values from two places. Store the expected value with the thing that depends on it, and compute the actual value from what is really in use.

---

## Part 8 — A fair uncached generator

The second half of the month makes generation faster. That needs a slow generator which is certainly correct, because it plays two roles: the reference for every correctness test, and the baseline for every timing.

### 8.1 Choosing one token

```python
def select_next(logits: torch.Tensor, *, greedy: bool, temperature: float = 1.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [V] for one position. Returns a 0-d long tensor."""
    if greedy:
        return torch.argmax(logits)

    assert temperature > 0, f"temperature must be > 0 when sampling, got {temperature}"
    logits = logits / temperature
    probs = torch.softmax(logits, dim=0)
    return torch.multinomial(probs, num_samples=1, replacement=True, generator=generator)[0]
```

- **Greedy** always takes the largest logit. It has no randomness, so every comparison between two generators uses it.
- **Temperature** divides the logits before the softmax. Below 1 it sharpens the distribution toward the top token, and above 1 it flattens it.
- **`generator`** makes a sampled run repeatable and leaves PyTorch's global random state alone.

### 8.2 The contract

`validate_prompt_input` runs before any forward pass, in both generators:

| Rule | On violation | Reason |
|---|---|---|
| `prompt_ids` is one-dimensional | assert | one request at a time, so no padding is involved |
| `P ≥ 1` | `ValueError("empty prompt")` | the first new token is predicted from the last prompt position |
| `N ≥ 1` | `ValueError` | there must be something to generate |
| `P + N ≤ block_size` | `ValueError`, "inputs are never cropped" | see 8.3 |
| the model is in `eval()` mode | assert | dropout must be off; the function refuses instead of switching the caller's model |

### 8.3 Why cropping had to go

In Sessions 4–7 this generator worked like the one from Month 4: when the text grew past `block_size`, it kept the last `block_size` tokens. In Sessions 8–9 that became a hard limit, for two reasons.

- **Cropping moves every token.** Dropping the first token shifts all the others one position to the left. Each of them gets a different position embedding, so all of their keys and values change. A cache built from the old positions is then wrong for every token.
- **Cropping changes the task.** Past `block_size`, an uncached step stops growing. Timing it against a cache compares two generators that see different inputs.

### 8.4 The generator

```python
P = len(prompt_ids)
new_tokens = torch.zeros(P + max_new_tokens, dtype=prompt_ids.dtype, device=prompt_ids.device)
new_tokens[:P] = prompt_ids

with torch.no_grad():
    for i in range(max_new_tokens):
        end = P + i
        input_ids = new_tokens[:end]       # full, uncropped prefix
        logits = model(input_ids.unsqueeze(0), last_logits_only=True)[0]  # [1, V] -> [V]
        ...
        new_token = select_next(logits, greedy=greedy, temperature=temperature, generator=generator)
        new_tokens[end] = new_token
return new_tokens[P:]                      # the N new IDs only
```

The model receives the whole prefix again at every step, with lengths `P, P+1, …, P+N−1`. The output buffer is allocated once, and only the last row goes through the output layer. The cached generator in Part 14 does both of these things too, so the cache is the only difference between the two.

### 8.5 What its tests check

`test_generate.py` has 39 tests. The ones worth remembering:

| Idea | How it is tested |
|---|---|
| Correct tokens | a separate loop written inside the test, using the full-logits path, must give the same IDs, for greedy and for sampling |
| Sampling follows the softmax | 20,000 draws are counted and compared with the probabilities |
| The model really sees the full prefix | a forward hook records the input shapes: `(1, P), (1, P+1), …` |
| Overflow costs nothing | `P + N = block_size + 1` raises, and a hook counts 0 forward calls |

> **Rule to remember:** a baseline should contain every improvement except the one being measured. Then the measured difference belongs to that one idea.

---

## Part 9 — Why old keys and values can be reused: one layer

This is the handwritten derivation from the Session 6 notes: one attention head, three tokens, `d = n_embd`.

### 9.1 Projections work row by row

Each token is one row of `X`, and each projection is a matrix multiplied from the right:

$$K = X W_k = \begin{bmatrix} x_1 W_k \\ x_2 W_k \\ x_3 W_k \end{bmatrix} = \begin{bmatrix} k_1 \\ k_2 \\ k_3 \end{bmatrix}$$

`Q` and `V` have the same form. Row `j` uses only token `j`'s own `x`. **Adding `x_4` cannot change `k_1, k_2, k_3` or `v_1, v_2, v_3`.**

### 9.2 What each output row needs

The causal mask makes the attention matrix lower-triangular, so the output is

$$A V = \begin{bmatrix} p_{11} & 0 & 0 \\ p_{21} & p_{22} & 0 \\ p_{31} & p_{32} & p_{33} \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix} = \begin{bmatrix} p_{11} v_1 \\ p_{21} v_1 + p_{22} v_2 \\ p_{31} v_1 + p_{32} v_2 + p_{33} v_3 \end{bmatrix}$$

| Output row | Queries | Keys | Values |
|---|---|---|---|
| `o_1` | `q_1` | `k_1` | `v_1` |
| `o_2` | `q_2` | `k_1, k_2` | `v_1, v_2` |
| `o_3` | `q_3` | `k_1, k_2, k_3` | `v_1, v_2, v_3` |

Each row uses **one** query, its own, and **all** keys and values up to its position.

### 9.3 Token 4 arrives

Rows 1 to 3 never look at position 4, so they stay as they are. The only new work is row 4:

$$o_4 = \text{softmax}\left(\frac{q_4 \begin{bmatrix} k_1^\top & k_2^\top & k_3^\top & k_4^\top \end{bmatrix}}{\sqrt{d}}\right) \begin{bmatrix} v_1 \\ v_2 \\ v_3 \\ v_4 \end{bmatrix}$$

| Quantity | Status |
|---|---|
| `q_4`, `k_4`, `v_4` | new, computed from `x_4` |
| `k_1…k_3`, `v_1…v_3` | old and unchanged: read them from a store |
| `q_1…q_3` | never used again |

The score matrix of this step is `1 × 4`. Recomputing everything means a `4 × 4` matrix and four rows of `Q`, `K` and `V`.

This also answers why it is a **KV** cache and not a QKV cache. An old query was used once, to compute its own output row, and that row is final. Storing it saves nothing.

### 9.4 Checked on the real layer

`make_attn_fixture.ipynb` runs the attention module on the first 3 tokens and on the first 2 tokens, and compares the two rows they share:

```python
y1 = csa(x[:, :3])[:, :2]        # outputs of tokens 0-1 when token 2 is present
y2 = csa(x[:, :2])               # outputs of tokens 0-1 alone
assert torch.allclose(y1, y2)

wk1 = csa.Wk(x[:, :3])[:, :2]    # the same comparison for the keys
wk2 = csa.Wk(x[:, :2])
assert torch.allclose(wk1, wk2)
```

Both assertions hold, and the printed values are identical. Appending a token changed nothing before it.

> **Rule to remember:** each new token needs its own query against *every* past key and value. So store `K` and `V`, and compute one new row per token.

---

## Part 10 — The same argument through every layer, and what breaks it

In layer 2, the key of token `j` is made from the *output* of layer 1 at position `j`, and that output already mixes in other tokens. The one-layer argument needs one more step.

### 10.1 What depends on what

Write `h⁰_j` for the embedding of token `j` and `h¹_j` for the output of block 1 at position `j`. For two layers and three tokens:

```text
            pos 0            pos 1                 pos 2
h⁰          h⁰_0             h⁰_1                  h⁰_2
k¹,v¹       ← h⁰_0           ← h⁰_1                ← h⁰_2
h¹          ← k¹v¹_0         ← k¹v¹_0,1            ← k¹v¹_0,1,2
k²,v²       ← h¹_0           ← h¹_1                ← h¹_2
h²          ← k²v²_0         ← k²v²_0,1            ← k²v²_0,1,2
```

Every dependency comes from the same position or from the left. Nothing at position 0 or 1 depends on position 2.

### 10.2 The induction

1. **Keys and values use one position.** $k^\ell_j$ and $v^\ell_j$ are projections of $\text{LN}(h^{\ell-1}_j)$. LayerNorm works on one row, so only position $j$ enters.
2. **A block's output looks only backward.** $h^\ell_j$ attends to positions $\le j$. The residual addition, LayerNorm and the feed-forward network all work on row $j$ alone.
3. **Base case and step.** $h^0_j$ depends only on token $j$. If $h^{\ell-1}_i$ depends only on tokens $0..i$ for every $i$, then by points 1 and 2 $h^\ell_j$ depends only on tokens $0..j$.
4. **Conclusion.** In every layer, the keys and values of position $j$ depend only on tokens $0..j$. Appending token $j+1$ cannot change them, as long as the same input always gives the same output.

A point about direction from the notes: `h¹_j` *does* depend on earlier tokens. That is fine. What matters is that it depends on no **later** token, so it can be computed once and kept.

### 10.3 Every layer stores its own pair

`k²_j` is a different tensor from `k¹_j`: it has different weights and a different input. With only layer 1 cached, layer 2 needs `h¹` for the whole prefix again, which means running layer 1 over the whole prefix. So the cache is a dictionary with one entry per layer: `kv_cache[layer_id] = (K, V)`.

### 10.4 What breaks the argument

| Change | Which step fails | What happens to stored K and V |
|---|---|---|
| Dropout in train mode | the "same input, same output" condition in 4 | layer 1 survives, because the embedding has no dropout; from layer 2 on, a recomputed value differs from the stored one |
| BatchNorm in train mode | 1 | its mean and variance mix all positions, so a new token changes every earlier row |
| Bidirectional attention (an encoder) | 2 | layer 1 survives; from layer 2 on everything is stale, and so are the earlier outputs |
| A weight update | the "same input, same output" condition in 4 | everything is stale after each optimizer step |

BatchNorm in eval mode uses fixed running statistics, so it treats each row on its own again and the argument holds. The encoder row explains why KV caching belongs to causal decoders.

Causality and eval mode do different jobs. **Causality makes old K and V independent of the future. Eval mode makes them repeatable.** Reuse needs both.

### 10.5 `eval()` and `inference_mode()` are two switches

| Switch | What it changes | Which problem it solves |
|---|---|---|
| `model.eval()` | how layers behave: dropout becomes the identity, BatchNorm uses its running statistics | stored values equal recomputed values |
| `torch.inference_mode()` or `no_grad()` | whether autograd records a graph | cached tensors do not keep a growing graph alive in memory |

Neither one implies the other, so generation sets both.

---

## Part 11 — The cached attention layer and the offset mask

### 11.1 Which row of the mask does a new token use?

With `P` tokens stored and `T` new ones, new query `i` sits at absolute position `P + i`. It may see key `j` when `j ≤ P + i`. For `P = 3` and `T = 2` there are `S = 5` keys:

```text
keys:                0 1 2 3 4
query at position 3: 1 1 1 1 0
query at position 4: 1 1 1 1 1
```

Those are rows 3–4 and columns 0–4 of the full lower-triangular mask, so the slice is `mask[P:P+T, :P+T]`. With `P = 0` it becomes the Month 4 slice `mask[:T, :T]`.

### 11.2 The slice that looks right

`mask[:T, :P+T]` has the same shape and the wrong rows:

```text
query at position 3: 1 0 0 0 0        sees only key 0
query at position 4: 1 1 0 0 0        sees keys 0 and 1
```

Nothing crashes. The values are simply wrong. How well a test can see this depends on `T`:

- **One new token (`T = 1`):** the correct row is all ones, so even code that applies no mask at all passes.
- **Several new tokens after a prefix (`T > 1`):** the only case where the correct mask holds both ones and zeros, so it tests the offset rule itself.

`attention_block_kvcache.ipynb` prints this case for `P = 2, T = 2`, where `True` means hidden:

```text
mask=tensor([[False, False, False,  True],
             [False, False, False, False]])
scaled_scores.shape=torch.Size([1, 3, 2, 4])
```

The first new token (position 2) cannot see the second one (position 3), and everything older is visible to both.

### 11.3 The code

```python
def forward(self, x, *, kv_cache=None, layer_id=None):
    ...
    P = 0 # previously attended tokens
    if kv_cache is not None:
        assert layer_id is not None, "kv_cache given without layer_id: layers would share one cache entry"
        assert not self.training, "kv_cache requires eval mode: dropout makes stored K/V differ from recomputed K/V"

    use_kv_cache = kv_cache is not None and layer_id in kv_cache
    prefill = kv_cache is not None and layer_id not in kv_cache

    if use_kv_cache:
        P = kv_cache[layer_id][0].shape[2]           # how many positions are stored
        K_cache = kv_cache[layer_id][0]
        V_cache = kv_cache[layer_id][1]

    B, T, C = x.shape                                # T counts the NEW tokens only
    assert P+T <= self.block_size, f"{P=}+{T=} exceeds {self.block_size=}"
    ...                                              # Qh, Kh, Vh from x, each [B, H, T, D]

    if prefill:
        kv_cache[layer_id] = (Kh, Vh)  # only the dict entry outlives this call

    if use_kv_cache:
        Kh = torch.cat([K_cache, Kh], dim=2)         # [B, H, P+T, D]
        Vh = torch.cat([V_cache, Vh], dim=2)
        kv_cache[layer_id] = (Kh, Vh)
```

The manual attention path then uses the offset slice:

```python
    scores = Qh @ Kh.transpose(2,3)                  # [B, H, T, P+T]
    scaled_scores = scores / Dk ** 0.5
    mask = ~self.get_buffer("mask")[P:P+T, :P+T]
    masked_scores = torch.masked_fill(scaled_scores, mask, value=float("-inf"))
    weights = torch.softmax(masked_scores, dim=3)
    ...
    pre_out = attention_weights @ Vh                 # [B, H, T, D]
```

One function serves four kinds of call:

| Call | `kv_cache` | `P` | `T` | What happens |
|---|---|---|---|---|
| Training or uncached generation | `None` | 0 | whole sequence | same computation as in Month 4 |
| Prefill | given, with no entry for this layer | 0 | prompt length | `K` and `V` are stored |
| Decode | has an entry | stored length | 1 | one row is appended and used |
| Chunk after a prefix | has an entry | stored length | more than 1 | several rows are appended; the offset mask matters |

Details worth remembering:

- **`is not None`, not truthiness.** An empty dictionary is falsy in Python. `if kv_cache:` treats the first cached call, where the cache is `{}`, as "caching is off" and stores nothing. The logits are still right on that call, so only a check on the cache itself reveals it.
- **`dim=2` is the axis that grows.** `K` and `V` are `[B, H, S, D]`, and `S` is the sequence axis. `Q` is never stored. The scores also get wider, but they are thrown away after each call.
- **The capacity check uses `P + T`**, because the stored positions count against `block_size` too.

### 11.4 Shape ledger for one decode step of the big model

| Tensor | Shape |
|---|---|
| `x`, one new token | `[1, 1, 384]` |
| `Qh` | `[1, 6, 1, 64]` |
| new `Kh`, `Vh` | `[1, 6, 1, 64]` |
| stored `K_cache`, `V_cache` | `[1, 6, P, 64]` |
| `Kh`, `Vh` after `cat` | `[1, 6, P+1, 64]` |
| scores and weights | `[1, 6, 1, P+1]` |
| output | `[1, 1, 384]` |

### 11.5 Tests, and the bug each one rules out

`test_attention_cache.py` has 67 tests. The reference is the uncached call on the whole prefix, in float64, with a tolerance of `1e-12`:

| Test | Bug it rules out |
|---|---|
| `test_no_cache_path_unchanged` | the rewrite changed training; compared with a frozen copy of the Month 4 forward |
| `test_stepwise_from_empty_matches_full_and_cache_grows` | appending twice, never, or along the wrong axis |
| `test_empty_dict_stores_an_entry` | `if kv_cache:` ignoring an empty dictionary |
| `test_prefix_then_chunk` for (3, 2), (1, 4), (5, 5) | a wrong offset in the mask |
| `test_decode_weights_cover_all_keys` | a new token that sees only key 0 |
| `test_overflow_raises` | indexing past the end of the mask |
| `test_layer_entries_are_independent` | layers reading or growing each other's entry |

> **Rule to remember:** a wrong mask slice has the right shape. Only a comparison of *values* with the full computation can find it, and a chunk of 2 or more tokens after a prefix tests it best.

---

## Part 12 — SDPA with a cache: three mask cases

### 12.1 What `is_causal=True` means when `T` and `S` differ

`F.scaled_dot_product_attention(..., is_causal=True)` builds its own mask of shape `[L, S]`, with `L` queries and `S` keys. It aligns the triangle to the **upper left**. The Session 8 notebook rebuilds that mask for one query and five keys:

```python
L, S = 1, 5
temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
# tensor([[ True, False, False, False, False]])
```

That is the wrong slice from Part 11.2. A decode step with `is_causal=True` lets the new token see only the very first token. No error is raised.

### 12.2 The dispatch

```python
is_causal, attn_mask = False, None
if P == 0:      # prefill & training
    is_causal = True
elif T == 1:    # decode
    pass
else:           # chunk after a prefix: needs the bottom-right offset mask
    attn_mask = self.get_buffer("mask")[P:P+T, :P+T]

self.last_weights = None  # SDPA never builds the weights; don't keep stale ones

pre_out = nn.functional.scaled_dot_product_attention(
    Qh, Kh, Vh,
    is_causal=is_causal,
    attn_mask = attn_mask,
    dropout_p=self.dropout if self.training else 0.0
)
```

| Case | Mask passed | Why it is right |
|---|---|---|
| `P == 0` (training, prefill) | `is_causal=True` | the matrix is square, so upper-left alignment is the normal causal mask |
| `P > 0, T == 1` (decode) | nothing | the new token is the latest one and may see every key; its row is all ones |
| `P > 0, T > 1` (chunk) | the offset slice | the only case with a mixture of ones and zeros |

In the boolean mask given to SDPA, `True` means **may attend**. In `masked_fill`, `True` means **fill with −inf**. That is why the manual path inverts the buffer with `~` and this one does not.

### 12.3 On, off, on again

| When | Attention path | Reason |
|---|---|---|
| Session 5 | SDPA with `is_causal=True` | less memory in training; the matrix is always square there |
| Sessions 6–7 | manual path with the offset slice | the notes record the trap: "Keep SDPA off on the cached path" |
| Sessions 8–9 | SDPA with the three-case dispatch | one attention path for every call; the manual path stays behind `use_sdpa=False`, because it keeps the weights open to inspection |

Two tests guard the pair. `test_sdpa_matches_manual_no_cache` compares both paths for `T = 1, 5, 16`. `test_sdpa_matches_manual_cached` runs the call patterns `(5, 1, 1, 1)`, `(3, 2, 4, 1)` and one token at a time, so every branch of the dispatch is exercised.

> **Rule to remember:** `is_causal=True` is only for `P = 0`. After a prefix, one new token needs no mask, and several new tokens need the offset slice.

---

## Part 13 — The cache through the whole model

The attention layer now works with a cache. Three things around it have to follow: positions, the block, and one place that knows how long the cache is.

### 13.1 Positions continue where the cache ends

```python
def forward(self, x, start_pos=0):
    B, T = x.shape
    assert start_pos+T <= self.position_emb_table.num_embeddings, ...
    out = self.emb_table(x)
    out += self.position_emb_table(torch.arange(start_pos, start_pos+T, 1, device=x.device))
    return out
```

In a decode step `T` is 1. Without `start_pos`, every generated token gets the position embedding of position 0. The shapes fit and nothing fails, but the model reads the text as if every new word stood at the beginning. The mask and the position are two separate offsets. Both are `P`, and both must be right.

### 13.2 `cache_length`: one source of truth

```python
def cache_length(self, kv_cache):
    n_layer = self.config.n_layer
    if kv_cache is not None:
        if len(kv_cache) == 0:
            return 0
        assert len(kv_cache) == n_layer, ...                              # one entry per layer
        assert sorted(kv_cache.keys()) == list(range(0,len(kv_cache))), ...   # keys 0 .. n_layer-1
        past_length = kv_cache[0][0].shape[2]
        for i in range(0, len(kv_cache)):
            ...                                                           # K and V of layer i have this length
        return past_length
    else:
        return 0
```

The position offset is read from the cache itself. A separate counter can drift away from what is stored, and this cannot. The assertions turn a half-filled or inconsistent cache into an immediate error.

### 13.3 The block

Month 4 wrapped LayerNorm and attention in an `nn.Sequential`, and a `Sequential` passes one positional input from module to module. It cannot hand `kv_cache` and `layer_id` to the attention inside it. The block now calls the two modules itself:

```python
def forward(self, x, *, kv_cache=None, layer_id=None):
    ln, csa = self.masked_attn_block[0], self.masked_attn_block[1]
    csa_out = csa(ln(x), kv_cache=kv_cache, layer_id=layer_id)
    out = x + csa_out

    ffn = out + self.feed_forward_block(out)
    return ffn
```

The `Sequential` container stays in `__init__`, so every key in the `state_dict` keeps its name and the trained checkpoint loads with `strict=True`.

### 13.4 The path of one call

```text
ids [1, T]
  │   past_length = cache_length(kv_cache)
  ▼
embedding(ids, start_pos=past_length)       positions past_length … past_length+T−1
  ▼
block 0   reads and extends   kv_cache[0] = (K, V)
block 1   reads and extends   kv_cache[1] = (K, V)
  ⋮
block 5   reads and extends   kv_cache[5] = (K, V)
  ▼
last row only → LayerNorm → Linear → logits [1, V]
```

`past_length` is read once, before any block runs. The first block extends its entry during the call, so a length read in the middle of the call gives different answers for different layers.

### 13.5 Checked before writing the generator

`session7_checkpoint.py` compares a prefill of 3 tokens plus one decode with a full forward over 4 tokens, on a small random model:

```python
logits = model(ids)                                    # full forward, 4 tokens
cache = {}
a = model(ids[:,:P], kv_cache=cache)                   # prefill, P = 3
b = model(ids[:,P:P+1], kv_cache=cache)                # one decode

assert torch.allclose(a[:,-1], logits[:, P-1])
assert torch.allclose(b, logits[:, P])
assert model.cache_length(cache) == P+1
```

All three hold. The Month 4 baseline from Part 1.3 was also run again after these edits, and the notes record exactly the same values as before.

---

## Part 14 — `generate_cached`: one prefill, then one token at a time

### 14.1 The loop

```python
cache = {}                                               # one fresh cache per request
input = prompt_ids[0:P].unsqueeze(dim=0)                 # first call: the whole prompt, [1, P]
count = 0

while count < max_new_tokens:
    ...
    logits = model(input, kv_cache=cache, last_logits_only=True)
    ...
    new_token = select_next(logits[0], greedy=greedy, temperature=temperature, generator=generator)
    input = new_token.unsqueeze(0).unsqueeze(0)          # every later call: one token, [1, 1]
    new_tokens[P+count] = new_token
    ...
    count += 1
```

The cache is created **inside** the function, so two requests can never share one. The first call is the **prefill**. Every call after it is a **decode**.

### 14.2 The trace

A small random model (`V = 8`, 2 layers, seed 10) with prompt `[3, 5]` and `N = 6`:

| Call | Input shape | Start position | Cache length after | Token selected |
|---|---|---:|---:|---:|
| prefill | `[1, 2]` | 0 | 2 | 3 |
| decode 1 | `[1, 1]` | 2 | 3 | 4 |
| decode 2 | `[1, 1]` | 3 | 4 | 4 |
| decode 3 | `[1, 1]` | 4 | 5 | 4 |
| decode 4 | `[1, 1]` | 5 | 6 | 6 |
| decode 5 | `[1, 1]` | 6 | 7 | 4 |

`generate_uncached` with the same seed returns the same tokens: `[3, 4, 4, 4, 6, 4]`.

### 14.3 Selection runs one step ahead of the cache

The logits at position `t` predict the token at position `t + 1`. After the prefill of `P = 4` tokens, the cache holds positions 0–3 and the token just selected belongs at position 4. Its own `K` and `V` do not exist until it is fed in on the next call.

| After | Cache holds positions | The selected token sits at |
|---|---|---:|
| Prefill | 0–3 | 4 |
| Decode 1 | 0–4 | 5 |
| Decode `k` | 0–(3+k) | 4+k |

The last token is selected and returned, and it is never fed back, because nobody asks for the token after it. That gives the accounting:

- forward calls: 1 prefill + (`N` − 1) decodes = **`N`**
- final cache length: **`P + N − 1`**

The trace agrees: `2 + 6 − 1 = 7`.

### 14.4 Right output, wrong work

The notes ask what happens when a "cached" generator feeds the whole prompt again at every step. With `P = 4` and `N = 5`:

| Variant | What happens | Output |
|---|---|---|
| The cache is kept | the prompt enters a second time at positions 4–8, and the cache grows 4 → 9 → 15 | wrong: the model continues a different text |
| The cache is reset to `{}` each step | every position is recomputed: 4 + 5 + 6 + 7 + 8 = 30 per layer | correct |
| The real thing | 4 + 1 + 1 + 1 + 1 = 8 positions per layer | correct |

The middle row passes every comparison of outputs and saves nothing. Matching outputs show that the *result* is right. The trace shows that the *work* is right: input lengths 4, 1, 1, 1, 1 and cache lengths 4, 5, 6, 7, 8.

### 14.5 Prefill and decode are different workloads

| | Prefill | Decode |
|---|---|---|
| Input | `[1, P, C]` | `[1, 1, C]` |
| Scores | `[1, H, P, P]` | `[1, H, 1, P+k]` |
| Shape of the work | matrix × matrix | matrix × vector |
| Uses of each weight per load | `P` times | once |
| Also reads | nothing stored | the whole K/V cache of every layer |
| Tends to be limited by | arithmetic (compute-bound) | memory reads (memory-bandwidth-bound) |

A prefill does a lot of arithmetic for every byte it loads. A decode loads the same weights to process a single row. It is the same model with two different workloads.

### 14.6 The first speed measurement

`generate_cached.ipynb` timed one request on a larger random model (`V = 512`, context 2,048, `C = 256`, `H = 8`, `L = 6`, float64, manual attention) with `P = 256` and `N = 1,024`:

```text
generate_cached time: 2197.069708ms
generate_uncached time: 76692.593042ms
cached speed: 34.91x fast
both cached & uncached generations are equal? True
```

An earlier run of the same cell gave 36.02×. This is an encouraging single number from one configuration. Parts 16–18 measure the trained model properly and explain why its number is different.

> **Rule to remember:** a KV cache is a promise about work: each token's `K` and `V` are computed exactly once. Check the output *and* the trace.

---

## Part 15 — Proving that the two paths agree

### 15.1 What to compare

A broken cache can still produce fluent text. As the Session 8 notes put it, text is only the output of the model, and reading it tells you nothing about how it was computed. So the tests compare **logits**, and they do it on a **fixed** sequence of tokens fed to both paths.

Why fixed? If each path chooses its own next token, one different choice gives the two paths different inputs from then on, and every later comparison is meaningless. The opposite problem exists too: two different sets of logits can lead to the same chosen token, so equal text does not show equal logits.

### 15.2 How close is close enough?

The two paths multiply matrices of different shapes, so they add the same numbers in a different order. Floating-point addition gives slightly different last digits when the order changes. Exact equality is therefore the wrong test. `assert_close` accepts a difference when

$$|\text{got} - \text{ref}| \le \text{atol} + \text{rtol} \cdot |\text{ref}|$$

`atol` covers logits near 0, and `rtol` scales with the size of the logit. The policy was fixed **before** any test ran:

| dtype | `atol` | `rtol` | Allowed at logit 0 | Allowed at logit ±10 |
|---|---:|---:|---:|---:|
| float64 | 1e-8 | 1e-6 | 1e-8 | 1.001e-5 |
| float32 | 1e-5 | 1e-4 | 1e-05 | 0.00101 |

The order matters. A tolerance chosen after a failure tends to be the one that makes the failure pass, and a real bug passes with it.

`eps`, the relative spacing between neighbouring numbers, explains the choice of dtype:

| dtype | `eps` |
|---|---:|
| float64 | 2.22045e-16 |
| float32 | 1.19209e-07 |
| float16 | 0.0009765625 |
| bfloat16 | 0.0078125 |

In float64, rounding noise lies far below `1e-8`, so a difference above the tolerance points to a real bug. The tests run there first. The checks are then repeated in float32, the type that is benchmarked.

### 15.3 The tests

`test_kv_cache.py` has 146 tests on a small three-layer model, for 3 seeds and prompt lengths 1, 2, 7 and 16:

| Group | Test | What it shows, or which bug it catches |
|---|---|---|
| Parity | `test_no_cache_preservation` | the uncached path equals a frozen copy of the Month 4 forward, so the reference itself can be trusted |
| | `test_prefill_parity` | the prompt in one cached call; also checks that the cache was filled |
| | `test_stepwise_parity` | one token at a time from an empty cache |
| | `test_prefix_plus_suffix_parity` | prefill, then decodes: the pattern used in generation |
| Regression | `test_position_offset_regression` | positions that restart at 0; it records `start_pos` and expects `[0, P]` |
| | `test_mask_regression` | the naive mask slice; every key must have a weight above 0 |
| | `test_sdpa_matches_manual` | the two attention paths, in float64 and float32 |
| | `test_layer_isolation` | layers sharing a tensor or overwriting each other |
| Generator | `test_request_isolation` | traces of request A in request B |
| | `test_boundary_handling` | `P + N = block_size` works; one more raises after 0 forward calls |
| | `test_generator_accounting` | `N` calls, final cache length `P + N − 1` |
| | `test_greedy_agreement` | identical greedy IDs |
| Mode | `test_eval_matters_inside_inference_mode` | in train mode, two passes on the same input differ by more than 1e-3 even inside `inference_mode()` |

One regression test per known bug means that the name of a failing test already says where to look.

### 15.4 Near ties

Greedy selection takes the largest logit. If the two largest are closer than the rounding noise, either choice is legitimate and the IDs may differ without a bug. The greedy test measures the gap between the top two logits at every step and treats a gap below `1e-6` as a tie. A difference in the IDs with a larger gap is a real failure.

### 15.5 The trained checkpoint

`session8_test_parity.py` repeats the checks on the real 11.4M model, in float32, with the prompt `Romeo:\n` (5 tokens) and 64 fixed tokens. The numbers below come from running that script while these notes were compiled. "Ratio" is the largest difference divided by the allowed difference, so 1 or less passes.

| Check | CPU max difference | CPU ratio | MPS max difference | MPS ratio |
|---|---:|---:|---:|---:|
| Prefill, 5 tokens | 0 | 0 | 0 | 0 |
| One token at a time, 69 positions | 2.575e-05 | 0.731 | 2.384e-05 | 0.759 |
| Prefill, then 64 fixed tokens | 2.575e-05 | 0.846 | 2.384e-05 | 0.759 |
| Greedy, 200 tokens, all logits | 7.629e-06 | 0.386 | 7.629e-06 | 0.433 |

All 200 greedy IDs are identical on both devices. The smallest gap between the top two logits is 9.483e-03, at step 171, which is far from a tie. The prefill difference is exactly 0 because an empty cache runs the same operations as the uncached call. The other rows show real rounding differences, within the limits set in advance.

> **Rule to remember:** decide the tolerance first, compare logits on fixed inputs, and test in float64 before float32. Equal text alone proves little.

---

## Part 16 — The benchmark

With parity established, speed is worth measuring. The question: how much faster is the cached generator for the trained model, on which hardware, and at which length?

### 16.1 Rules for a fair timing

| Rule | In the code | What it prevents |
|---|---|---|
| Wait for the device | `sync(device)` before both clock reads | a GPU call returns before the work is finished, so the clock stops too early |
| Same request | same prompt (5 tokens), dtype, device, greedy | comparing two different tasks |
| Same answer | the IDs of both generators are compared once at `N = 50` | timing a wrong generator |
| Warm-up | one untimed request per mode, for each `N` | first-call costs in the measurement |
| Alternate the order | `generators[(g+r)%2]` | one mode always running second, on a warmer machine |
| Median of 3 | in `make_table.py` | one disturbed run setting the result |
| Raw data first | every request is a row in `raw_times.csv`; the table is computed from that file | a table that cannot be checked |

```python
def time_request(generate_fn, model, prompt_ids, n: int, device, seed=10) -> tuple[float, torch.Tensor]:
    with torch.inference_mode():
        sync(device)
        start = time.perf_counter_ns()

        out = generate_fn(model, prompt_ids, n, greedy=True)

        sync(device)
        elapsed = time.perf_counter_ns() - start

    return elapsed, out
```

Throughput is `N / t`. The numerator counts only the new tokens, never `N + P`, and the time includes the prefill.

### 16.2 The result

Median seconds per request, trained model, float32, `P = 5`:

| Device | `N` | Uncached s | Cached s | Speedup |
|---|---:|---:|---:|---:|
| Mac CPU | 50 | 0.138 | 0.051 | 2.70× |
| | 200 | 0.906 | 0.265 | 3.42× |
| | 800 | 7.108 | 1.099 | **6.47×** |
| Mac GPU (MPS) | 50 | 0.045 | 0.042 | 1.07× |
| | 200 | 0.235 | 0.163 | 1.44× |
| | 800 | 2.462 | 0.674 | **3.65×** |
| Colab CPU | 50 | 0.342 | 0.164 | 2.09× |
| | 200 | 2.144 | 0.696 | 3.08× |
| | 800 | 21.018 | 2.937 | **7.16×** |
| Colab GPU (CUDA) | 50 | 0.158 | 0.171 | 0.92× |
| | 200 | 0.642 | 0.689 | 0.93× |
| | 800 | 2.549 | 2.736 | **0.93×** |

### 16.3 Three patterns that need an explanation

1. **The speedup grows with `N`** on both CPUs and on MPS.
2. **It is far below the work saved.** Part 17 counts about 402 times less work at `N = 800`, and the best speedup is 7.16×.
3. **On CUDA the cache is slightly slower**, at every length.

The target was at least 3× at `N = 800`. It was met on the Mac CPU, on MPS and on the Colab CPU, and missed on CUDA. Parts 17 and 18 explain all three patterns.

> **Rule to remember:** synchronize, warm up, alternate, take the median, and keep the raw rows. A speedup without its device, prompt length and output length is not a result.

---

## Part 17 — Counting the work that was removed

### 17.1 Token-forwards

A **token-forward** is one token position going through the whole model once. It is a count of work that needs no clock.

$$\text{uncached} = \sum_{i=0}^{N-1} (P + i) = N P + \frac{N(N-1)}{2} \qquad\qquad \text{cached} = P + (N - 1)$$

| `N` (with `P = 5`) | Uncached | Cached | Ratio |
|---:|---:|---:|---:|
| 50 | 1,475 | 54 | 27.31× |
| 200 | 20,900 | 204 | 102.45× |
| 800 | 323,600 | 804 | 402.49× |

Counted this way, uncached work grows with `N²` and cached work grows with `N`. That is why longer outputs gain more. The attention scores show the same thing at the last step of `N = 800`: the uncached step fills an `804 × 804` table per head (646,416 entries), and the cached step fills one row of 804.

### 17.2 FLOPs

`FlopCounterMode` around one 800-token request:

| | Uncached | Cached | Ratio |
|---|---:|---:|---:|
| Total FLOPs | 6,871,528,243,200 | 17,386,438,656 | 395.22× |
| Output layer (`last_linear`) | 0.315 billion | 0.315 billion | 1× |

The printed table lists two operations, `mm` and `addmm`, which are the matrix multiplications of the linear layers. The totals can be rebuilt by hand from them:

- one token-forward through the blocks: `L · 24C² = 6 × 24 × 384² = 21,233,664` FLOPs. The four attention matrices give `8C²` and the feed-forward pair gives `16C²`, counting one multiplication and one addition as 2.
- one output-layer row: `2 · C · V = 393,216` FLOPs, once per call in **both** modes, because of `last_logits_only`.

```text
cached      804 × 21,233,664  +  800 × 393,216  =         17,386,438,656
uncached    323,600 × 21,233,664  +  800 × 393,216  =  6,871,528,243,200
```

That is why the FLOP ratio (395.22) is a little below the token-forward ratio (402.49): the output layer costs the same on both sides.

### 17.3 Operations

A second counter, `OpCounterMode`, counts how many PyTorch operations are *called*, whatever their size:

| | Uncached | Cached |
|---|---:|---:|
| Total operations | 193,604 | 203,194 |
| Per forward call | about 242 | about 254 |
| `cat` | 0 | 9,588 |
| Ratio | 1 | 1.0495 |

`9,588 = 12 × 799`: two `cat` calls (`K` and `V`) in each of 6 layers, in each of 799 decode steps.

Put the two counts side by side:

> The cache cuts the arithmetic by a factor of 395 and **adds** about 5 % more operations.

Whether that is fast depends on what the hardware is waiting for: arithmetic, or the start of the next operation.

---

## Part 18 — Where the time goes

### 18.1 A model of one step

$$\text{step time} \approx \text{fixed cost of the call} + \text{work} \times \text{time per unit of work}$$

The cache makes the second term tiny. It cannot touch the first one. The token-forward ratio is therefore a ceiling. It becomes the speedup only when the fixed cost is negligible.

### 18.2 Step by step on the Mac CPU

`per_step.py` runs timed copies of both generators, checks that their output matches the originals, and writes one row per step. For `N = 800`:

| Step | Uncached ms | Cached ms | Ratio |
|---:|---:|---:|---:|
| 0 (prefill) | 2.289 | 2.430 | 0.94× |
| 1 | 1.944 | 1.229 | 1.58× |
| 10 | 2.418 | 1.004 | 2.41× |
| 50 | 3.267 | 1.065 | 3.07× |
| 100 | 5.540 | 1.330 | 4.17× |
| 200 | 5.994 | 1.452 | 4.13× |
| 400 | 9.184 | 1.443 | 6.36× |
| 600 | 12.674 | 1.504 | 8.43× |
| 799 | 15.166 | 1.502 | 10.10× |

![Time per step on the Mac CPU for both generators, as log10 of nanoseconds](../Month5Notes/session9_step_vs_log10_elapsed_ns.png)

(The plot comes from an earlier run of the same script. Its y axis is log₁₀ of nanoseconds, so 6 is 1 ms and 7 is 10 ms.)

How to read it:

- **Step 0 is equal.** Both generators process the same 5 tokens. The cache has saved nothing at that point.
- **The uncached curve climbs**, because each step processes a longer prefix. It climbs slowly at first: from step 1 to step 799 the input grows from 6 to 804 tokens, which is 134 times as many, and the time grows 7.8 times. At the start, most of the time is the fixed cost.
- **The cached curve stays low.** One decode costs about 1.0 ms early in the run, and the median over all 799 decodes is 1.485 ms. The average per step is 9.644 ms uncached against 1.455 ms cached, which is 6.63× for the whole request. (The benchmark in Part 16 was a separate run and gave 6.47×.)

So even at the last step, where the cache saves a factor of 804 in token-forwards, the step is only 10.10× faster. The remaining 1.5 ms is mostly the cost of making the call.

### 18.3 The step in the cached curve

The cached curve does not rise evenly. In the CSV, its median is 1.004 ms for steps 1–81 and 1.493 ms for steps 82–799. The jump is visible in the plot too, just before step 100. The notes attribute the rise to `torch.cat` copying a longer cache and to attention reading more keys and values.

A check made while these notes were compiled shows how `cat` produces a jump and not a slope. PyTorch copies small tensors on one thread and splits a copy across threads once it reaches about 32,768 elements. At step 82 the stored `K` of one layer holds 86 positions, which is `86 × 6 × 64 = 33,024` elements, the first size above that limit. Timed alone, one `cat` takes about 3 µs below the limit and about 30 µs above it, and a step makes 12 of them. That is roughly 0.3 ms out of the 0.5 ms jump. With PyTorch set to one thread, the jump disappears and the step time climbs smoothly from about 0.71 ms to 1.16 ms, which is the growth the notes describe.

### 18.4 Four devices, one explanation

Divide each median by `N` to get milliseconds per token:

| Device | Mode | `N = 50` | `N = 200` | `N = 800` |
|---|---|---:|---:|---:|
| Mac CPU | uncached | 2.756 | 4.529 | 8.885 |
| | cached | 1.019 | 1.323 | 1.373 |
| MPS | uncached | 0.896 | 1.175 | 3.078 |
| | cached | 0.840 | 0.817 | 0.843 |
| Colab CPU | uncached | 6.846 | 10.722 | 26.272 |
| | cached | 3.272 | 3.479 | 3.671 |
| CUDA | uncached | **3.166** | **3.212** | **3.186** |
| | cached | 3.428 | 3.445 | 3.420 |

The CUDA row is the key. The uncached time per token is the **same** at 50 and at 800 tokens. Processing a few hundred tokens takes as long as processing five. The GPU finishes each small kernel almost at once and then waits for the CPU to launch the next one. With about 90 launches per call and about 3.2 ms per call, each launch costs around 35 µs.

| Regime | Time follows | Where it shows up here |
|---|---|---|
| **Overhead-bound** | the number of operations launched | CUDA in both modes; the early steps on the Mac CPU |
| **Compute-bound** | FLOPs | long uncached steps on the CPUs, and on MPS near `N = 800` |

Now all three patterns from Part 16 have a reason:

1. **The speedup grows with `N`** because the uncached work grows until it outweighs the fixed cost, while a cached step stays almost flat.
2. **It stays far below 402×** because the cached request still pays the fixed cost 800 times.
3. **CUDA is slightly slower with the cache** because the time there is launches, and the cache adds 12 of them per call. The arithmetic it removes was free on that GPU to begin with.

The slower CUDA result was checked before it was believed. The IDs match, the timing is synchronized, and the flat uncached time per token is independent evidence for the same cause. It is a property of a small model on a fast GPU.

### 18.5 What helps an overhead-bound GPU

From the Session 10 notes: *fewer launches* (`torch.compile`, CUDA Graphs), or *more work per launch* (a bigger model, a longer context, a larger batch). A preallocated cache buffer does not help here. It replaces 12 `cat` launches with 12 write launches. It removes bytes, and the time is in the launches.

> **Rule to remember:** ask what the hardware is waiting for. Removing arithmetic only helps when arithmetic is what takes the time.

---

## Part 19 — What the cache costs: memory and copying

### 19.1 Memory

Each layer stores two tensors of shape `[B, H, T, D]`, and `H · D = C`:

$$\text{KV bytes} = 2 \cdot L \cdot B \cdot T \cdot C \cdot s$$

The 2 is for `K` and `V`, and `s` is the number of bytes per element. After an 800-token request with a 5-token prompt, `T = 804`:

$$2 \cdot 6 \cdot 1 \cdot 804 \cdot 384 \cdot 4 = 14{,}819{,}328 \text{ bytes}$$

The formula was compared with the real tensors in the cache, and it matches to the byte:

```python
for key, one_kv in cache.items():
    k, v = one_kv[0], one_kv[1]
    k_bytes = k.numel() * k.element_size()
    v_bytes = v.numel() * v.element_size()
    total_memory += k_bytes + v_bytes
...
assert (total_memory == kv_memory)
```

An exact match is a useful test in itself: an extra copy or a wrong dtype changes the total.

| Quantity | Value |
|---|---:|
| One layer at `T = 804` | 2,469,888 bytes |
| Whole cache at `T = 804` | 14.819 MB |
| Whole cache at the full context, `T = 1,024` | 18.874 MB |
| Model weights | 45.701 MB |
| Batch size at which the cache outgrows the weights | 4 |

Why 804 and not 805? The last generated token is returned and never fed back, so its `K` and `V` are never stored (Part 14.3).

The weights are a fixed cost. The cache grows with batch size **and** with context length, and here four simultaneous requests are enough for it to exceed the model itself.

### 19.2 Copying

`torch.cat` cannot extend a tensor in place. It allocates a new one and copies the **whole** old cache into it, for `K` and `V`, in every layer, at every step. The notebook estimates the last step at an assumed memory speed of 100 GB/s:

| Quantity | Value |
|---|---:|
| Copied per layer | 2.470 MB |
| Copied in all 6 layers | 14.819 MB |
| Time for all layers, one way | 148.193 µs |
| Copied over the whole request | 5.965 GB |

Look at the last row again. It is a sum over the cache lengths `5 + 6 + … + 804 = 323,600` positions. That is exactly the number of uncached token-forwards in Part 17. **The quadratic did not disappear. It moved from computing into copying.** One unit is just far cheaper: copying a position moves `2 · L · C · s = 18,432` bytes, and computing it takes 21 million FLOPs.

For this model the trade is clearly good. For a large one the same series becomes the problem. The notebook runs the numbers for `C = 12,288`, 6 layers and a context of 64,000 tokens: 1.208 PB moved, which takes 6.71 hours at 100 GB/s when each byte is read and written. The verdict in the notes: `cat` is acceptable for this small model and unacceptable at a 64k context.

A preallocated buffer avoids this. It reserves space for the full context once and writes each new `K` and `V` into the next free slot, so the old part is never copied again.

> **Rule to remember:** the cache trades compute for memory. Memory grows with `B × T`, and with `cat` the copied bytes grow with `N²`.

---

## Part 20 — Results (real numbers, from the recorded outputs)

### 20.1 Tokenizer (`V = 512`, 256 merges)

| Measure | Value |
|---|---|
| Training split | 1,003,854 bytes → 511,316 tokens, 1.96 bytes per token |
| Validation split | 111,540 bytes → 56,894 tokens, 1.96 bytes per token |
| 1,024 tokens | about 2,010 characters |
| Longest tokens | 6 bytes: `␣this␣`, `␣that␣`, `,␣and␣`, `,\nAnd␣` |
| Training time on the 90 % split | 28.448 s |
| Fingerprint of `bpe.json` | `08476faa7f38…` |

### 20.2 Models

| Model | Parameters | Best validation loss | Per character |
|---|---:|---:|---:|
| Month 4 character model, `T = 256` | 1,236,289 | 1.4423 (baseline rerun) | 1.4423 |
| Small BPE model, `T = 256` | 1,351,168 | 2.96252 at step 4,000 | 1.511 |
| Big BPE model, `T = 1,024` | 11,425,280 | 3.11763 at step 1,000 | 1.591 |

The big model at step 1,000 is the checkpoint used in Parts 15–19.

### 20.3 Correctness

| Check | Result |
|---|---|
| Test files, all passing on 25 December | `test_pairs` 15, `test_generate` 39, `test_attention_cache` 67, `test_kv_cache` 146, `test_fingerprint` 5: 272 in total |
| Month 4 baseline after the cache edits | exactly the same values |
| Trained checkpoint, 200 greedy tokens, CPU and MPS | identical IDs |
| Trained checkpoint, largest logit difference | 2.575e-05 (CPU), 2.384e-05 (MPS), inside the float32 tolerance |

### 20.4 Speed at `N = 800`, `P = 5`, float32

| Device | Uncached tok/s | Cached tok/s | Speedup | Speedup at `N = 50` |
|---|---:|---:|---:|---:|
| Mac CPU | 112.5 | 728.3 | 6.47× | 2.70× |
| Mac GPU (MPS) | 324.9 | 1186.7 | 3.65× | 1.07× |
| Colab CPU | 38.1 | 272.4 | 7.16× | 2.09× |
| Colab GPU (CUDA) | 313.8 | 292.4 | 0.93× | 0.92× |

### 20.5 Work and memory for one 800-token request

| Measure | Uncached | Cached | Ratio |
|---|---:|---:|---:|
| Token-forwards | 323,600 | 804 | 402.49× less |
| FLOPs counted | 6,871,528,243,200 | 17,386,438,656 | 395.22× less |
| PyTorch operations called | 193,604 | 203,194 | 1.05× more |
| K/V memory held at the end | 0 | 14.819 MB | |

---

## Part 21 — Mistakes hit and fixed

Each one is phrased as something to recognize next time. A few are traps that the notes or a test caught before they reached the final code.

| What it looked like | Why it happened | Fix |
|---|---|---|
| Loading the first BPE checkpoint needed `safe_globals([GPTConfig])` | the checkpoint stored a `GPTConfig` *object*, and `weights_only=True` accepts only tensors and plain types | save the config as a dictionary with the dtype as the string `"float32"` ([gpt/checkpoint.py](../../Month%205/gpt/checkpoint.py)) |
| Big model: train loss 0.05, validation loss 6.69 | 11.4M parameters on 0.51M tokens memorize the text after about 64 passes | evaluate on fixed windows every 250 steps and keep the best checkpoint (step 1,000) |
| Two merges swapped in memory: decoding gave `test e` for `test th` | only `merges` was edited, and `vocab` still held the old bytes | rebuild `vocab` from `merges`; `load` always does this |
| The same swap in the file passed the round trip | after a load both tables agree with each other, so the tokenizer is consistent and still wrong for the model | compare a fingerprint of the merges with the one stored in the checkpoint |
| The hash was going to be stored in `bpe.json` | a file cannot vouch for itself | store the expected value in the checkpoint and recompute the actual one at load |
| The first stamping function rebuilt the config object and saved it again | that writes a `torch.float32` object where the loader expects the string `"float32"`, and the next load fails | load the dictionary, add one key, save it to a new file |
| `is_causal=True` on a cached decode: right shapes, wrong values | SDPA aligns the triangle to the upper left, so the new token sees only key 0 | three-case dispatch: `is_causal` for `P = 0`, no mask for one token, offset slice for a chunk |
| The block could not pass `kv_cache` to attention | `nn.Sequential` forwards a single positional input | take the two modules out of the container and call them directly; the `state_dict` keys stay the same |
| `if kv_cache:` treats the first cached call as "caching off" | an empty dictionary is falsy | `kv_cache is not None`, plus a test that `{}` gets filled |
| The uncached generator cropped long inputs, and the cached one could not follow | cropping shifts every position, and stored K/V belong to the old positions | reject `P + N > block_size` with a `ValueError` before any forward pass |
| The "before" outputs of attention had not been saved when the rewrite started | the reference existed only as old code | a frozen copy, `Month4Attention`, lives in the test file and serves as the reference |
| 0.92–0.93× on CUDA looked like a benchmark bug | the time there is the CPU launching small kernels, and the cache adds 12 launches per call | trust checks (same IDs, synchronized clock, flat ms per token), then accept it as a result |
| 34.91× in one notebook and 6.47× in the benchmark | different model, dtype, attention path, prompt (256 against 5 tokens) and length | state the setup with every speedup |

---

## Part 22 — Self-check (answer aloud, then compare)

### 22.1 Tokenizer and training

**1. Why does BPE start from UTF-8 bytes and not from characters?**
There are only 256 byte values and they can spell any text, so nothing is unknown. A character vocabulary covers only the characters it was built from. UTF-8 also keeps English at one byte per character (Part 2.1).

**2. `get_pair_counts([7, 7, 7])` reports 2 for `(7, 7)`. Why does merging remove only one element?**
The two occurrences overlap on the middle 7, and a merge consumes both of its members. For a pair of different IDs, occurrences cannot overlap, and the length drops by exactly the count (Part 2.5).

**3. Two pairs have the same count during training. Which one is merged, and why does it matter that this is fixed?**
The one seen first in the text, because `max` returns the first maximum and the dictionary keeps insertion order. The rule makes training deterministic: the same text gives the same IDs (Part 3.1).

**4. Why does `encode` merge the pair with the lowest ID and not the longest or most frequent one?**
Later merges are defined in terms of earlier ones, so they must be replayed in training order. In `test th`, `t␣` (258) goes before `␣th` (273), although `␣th` is longer (Part 4.2).

**5. Why does `decode` join bytes before decoding UTF-8?**
One token can hold part of a character. `👋` is four tokens, and none of them is valid text alone (Part 4.3).

**6. What should the first loss be with 512 tokens, and what does it tell you?**
About `ln 512 = 6.238`. The recorded 6.3984 is close, so the model starts near uniform and the pipeline is wired correctly (Part 5.4).

**7. Why does `evaluate_nll` sum the losses and divide once?**
So that every token has the same weight. The last batch can be smaller, and a mean of batch means gives its tokens too much weight (Part 6.1).

**8. The big model's best validation loss is at step 1,000 of 20,000. Why so early?**
One step reads 32,768 tokens, so step 1,000 is already the 64th pass over 511,316 tokens. With about 22 parameters per training token, the model then starts to memorize (Part 6.4).

**9. Is 2.96 nats per token worse than 1.44 nats per character?**
They have different units. Divided by 1.96 characters per token, 2.96252 becomes 1.511 nats per character, which is close to 1.4423 (Part 6.5).

**10. The swapped `bpe.json` passes the round trip. Why is the model still broken?**
The round trip checks the tokenizer against itself. The model learned row 257 as `th`, and the swapped file now sends `th` to row 256, which the model learned as `e␣` (Part 7.2).

**11. Why is the expected fingerprint stored in the checkpoint and not in `bpe.json`?**
A file cannot vouch for itself. The weights depend on the tokenizer, so the expected value travels with the weights, and the actual value is recomputed from the merges at each load (Part 7.4).

### 22.2 The KV cache

**12. Why does the generator reject long requests and not crop them?**
Cropping shifts every token to a new position, so all of its keys and values change and the cache is wrong. It also changes the task being timed (Part 8.3).

**13. Why are K and V cached and not Q?**
A new token compares its own query with every past key and mixes every past value. An old query was needed only for its own output row, which is final (Part 9.3).

**14. In layer 2, `k²_j` comes from `h¹_j`, which mixes several tokens. Why is it still safe to store?**
`h¹_j` mixes only tokens `0..j`. By induction, every layer's keys and values at position `j` depend on tokens `0..j`, so a later token cannot change them (Part 10.2).

**15. Why does each layer need its own cache entry?**
Each layer has its own weights and its own input, so the tensors differ. With only layer 1 stored, layer 2 needs the whole prefix recomputed through layer 1 (Part 10.3).

**16. Why does KV caching fail for a bidirectional encoder?**
Every position attends to later ones, so a new token changes the output of every earlier position. From layer 2 on, all stored keys and values are stale (Part 10.4).

**17. What is the difference between `eval()` and `inference_mode()`?**
`eval()` changes how layers behave, so dropout is off and results repeat. `inference_mode()` stops autograd from recording a graph. A cache needs the first for correctness and the second for memory (Part 10.5).

**18. With `P = 3` and `T = 2`, what is the correct mask, and what does `mask[:T, :P+T]` give?**
Correct: `1 1 1 1 0` and `1 1 1 1 1`. The naive slice gives `1 0 0 0 0` and `1 1 0 0 0`, which has the right shape and wrong values (Parts 11.1–11.2).

**19. When may `is_causal=True` be used, and what are the other two cases?**
Only when `P = 0`, where the matrix is square. One new token after a prefix needs no mask. Several new tokens need the offset slice (Part 12.2).

**20. What happens if decode positions restart at 0? Which test catches it?**
Every generated token gets the position embedding of position 0. Shapes fit and the logits are wrong. `test_position_offset_regression` records `start_pos` and expects `[0, P]` (Parts 13.1, 15.3).

**21. For `P = 4` and `N = 5`, how many forward calls are made, and how long is the final cache?**
5 calls (1 prefill and 4 decodes) and a cache of 8 positions, `P + N − 1`. The last token is returned and never fed back (Part 14.3).

**22. A "cached" generator resets its cache to `{}` at every step. Which check catches it?**
Not the output, which is correct. The trace catches it: the input lengths are 4, 5, 6, 7, 8 and not 4, 1, 1, 1, 1 (Part 14.4).

**23. Why are logits compared on a fixed sequence, and not two generated texts?**
After one different token the two paths have different inputs, and nothing after that is comparable. Different logits can also pick the same token, so equal text does not show equal logits (Part 15.1).

**24. Why is exact equality the wrong test, and why is the tolerance chosen first?**
Different matrix shapes add numbers in a different order, which changes the last digits. A tolerance chosen after a failure is chosen to make it pass (Part 15.2).

### 22.3 Speed and memory

**25. Why does a GPU timing need `synchronize()` before each clock read?**
GPU calls return before the work is done. Without the wait, the clock measures how fast the work was queued (Part 16.1).

**26. The cached generator does 402 times fewer token-forwards. Why is the best speedup only 7.16×?**
Every call has a fixed cost that the cache cannot remove, and a cached request still makes 800 calls. The work ratio is a ceiling (Parts 17.1, 18.1).

**27. Why is the cached generator slower on CUDA?**
The time there is the CPU launching small kernels: about 3.2 ms per call at `N = 50` and at `N = 800` alike. The cache removes arithmetic that cost almost nothing and adds 12 `cat` launches per call (Part 18.4).

**28. Does a preallocated buffer fix the CUDA result?**
No. It replaces 12 `cat` launches with 12 writes, so it removes bytes and not launches. Fewer launches, or more work per launch, is what helps (Part 18.5).

**29. How large is the cache after 800 tokens, and when does it outgrow the model?**
`2 · 6 · 1 · 804 · 384 · 4 = 14,819,328` bytes, against 45.701 MB of weights. At batch size 4 the cache is larger (Part 19.1).

**30. What does "the quadratic moved into copying" mean?**
`cat` copies the whole old cache at every step, so the copied positions add up to 323,600, the same sum as the uncached token-forwards. Each unit is far cheaper, and it still grows with `N²` (Part 19.2).

### 22.4 What you should be able to do

| Skill | Part |
|---|---|
| Record a baseline and use it as a regression test | 1, 13 |
| Write pair counting and merging, and explain the overlap case | 2 |
| Train a byte-level BPE tokenizer and explain its tie rule | 3 |
| Trace an encoding by merge rank, and decode through bytes | 4 |
| Count a GPT's parameters from its config | 5 |
| Evaluate on fixed windows, read an overfitting curve, convert nats per token to nats per character | 6 |
| Tie a checkpoint to its tokenizer with a fingerprint, and test the check | 7 |
| Write an uncached generator with a clear input contract | 8 |
| Prove that K and V can be reused, first for one layer and then for all of them | 9–10 |
| Write cached attention with the offset mask, and choose the right SDPA mask | 11–12 |
| Carry positions and per-layer entries through the whole model | 13 |
| Write `generate_cached` and account for its calls and its cache length | 14 |
| Set a tolerance policy and test parity | 15 |
| Run a fair benchmark | 16 |
| Count token-forwards, FLOPs and operations | 17 |
| Tell overhead-bound from compute-bound, and predict when a cache helps | 18 |
| Compute the size of a KV cache and the cost of growing it with `cat` | 19 |
