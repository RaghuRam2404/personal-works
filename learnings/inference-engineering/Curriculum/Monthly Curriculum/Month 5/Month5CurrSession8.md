[← Month 5 overview](<../Month5.md>) · [← Session 7](<Month5CurrSession7.md>) · [Session 9 →](<Month5CurrSession9.md>)

## Session 8 — Prove cache correctness

### The story of this session

Session 7 ended with your `generate_cached` in [gpt/generate.py](<../../../Month 5/gpt/generate.py>), first written in [scripts/generate_cached.ipynb](<../../../Month 5/scripts/generate_cached.ipynb>). In that notebook, cached and uncached generation agreed on every token: 6 sampled tokens on an 8-token-vocabulary model, and then 1,024 tokens from a 256-token prompt on a 6-layer model with a 512-token vocabulary, 34.91× faster. That sounds like a lot of evidence, but each of those 1,024 checks records only one fact: *which* of the 512 tokens was chosen. The 512 logit values behind each choice were never compared. Part 1 of this session notes that a wrong position or a wrong mask moves logits by about 0.1–1 or more (on this session's test model, the two bugs measured about 0.6–2.4). A shift like that changes the chosen token only when it is bigger than the gap between the top two logits. When the gap is wider, a broken cache picks the same token, and the check passes.

This session replaces "the text looks the same" with proof. Every cached step is compared with the uncached reference on the **full logit vector**, not just the `argmax`. The inputs are fixed continuations, so both paths always see the same tokens, and the tolerances are chosen before any test runs. A *logit* is the raw score the model gives each vocabulary token before softmax. *Parity* means the cached and uncached paths produce the same logits within that tolerance. This is the foundation Session 9 builds on: a speed comparison means something only if both generators compute the same thing.

The trap is that a test suite which passes is not evidence until you have seen it fail. Some tests are structurally blind to some bugs: for certain prefix lengths or modes, a broken code path produces exactly the right numbers. A tolerance loosened after a failure can swallow a real bug. A fixture without dropout can't show what forgetting `eval()` does. That is why the session runs in this order. First fix the tolerance and the test model. Then write parity tests, then tests aimed at named bugs. Then **inject each bug on purpose** and check that its test fails.

The session has two sittings of 2–3 hours each. **Sitting 1** builds the evidence on CPU: the policy and fixture (Part 1), logit parity (Part 2), one test per known bug (Part 3), generator-level tests (Part 4), and the `eval()` test (Part 5). **Sitting 2** proves the evidence is real: break the code deliberately (Part 6), rerun on the trained checkpoint on your benchmark device (Part 7), optionally test multi-token chunks (Part 8), and explain it from memory (Part 9).

**What you leave with:** a `test/test_kv_cache.py` whose eleven required cases (plus the `eval()` test) pass across 3 seeds × 4 prefix lengths, a bug log showing each of three injected bugs caught by a named test, and recorded maximum logit differences for the trained checkpoint on the device and dtype Session 9 will time.

### What you should have working at the end

- `test/test_kv_cache.py` with all eleven required cases, over several seeds and prefix lengths, on a small multi-layer model.
- A bug log recording three deliberately injected bugs (wrong position offset, wrong mask, cache reused across requests), each caught by a named test.
- The key parity checks rerun on the **trained** Session 5 checkpoint, on the final device and dtype, with the maximum discrepancies recorded.

The eleven are Part 2's four parity tests, Part 3's three regression tests, and Part 4's four generator tests (4 + 3 + 4 = 11). Part 5 adds one more, which is expected to fail.

Budget: 4–6 hours across two sittings of 2–3 hours each.

- **Sitting 1 (Predict + Parts 1–5, about 2 h 15 min – 3 h): build the evidence.** The fixture and the full test suite on CPU.
- **Sitting 2 (Parts 6–9, about 2–3 h): prove the evidence is real.** Break-it log, device rerun with the trained checkpoint, explanations.

### Time plan

| Sitting | Part | What | Type | Time |
|---|---|---|---|---|
| 1 | Predict | Write down four predictions | Deep thinking | 10 min |
| 1 | 1 | Fix the tolerance policy and the test model | Deep thinking, coding | 20–30 min |
| 1 | 2 | Four logit-parity tests and `full_logits` | Testing | 35–45 min |
| 1 | 3 | Three regression tests aimed at known bugs | Testing | 30–40 min |
| 1 | 4 | Four generator tests, including near-tie handling | Testing | 30–40 min |
| 1 | 5 | The expected-to-fail `eval()` test | Testing, reading | 10–15 min |
| 2 | 6 | Inject three bugs (plus the optional fourth) and write the bug log | Testing, deep thinking | 60–80 min |
| 2 | 7 | Rerun parity on the trained checkpoint and benchmark device | Testing | 45–60 min |
| 2 | 8 | Optional: multi-token chunks | Testing, deep thinking | 15–20 min |
| 2 | 9 | Explain from memory | Deep thinking | 15–20 min |

Sitting 1 is about 135–180 minutes. Sitting 2 is about 120–160 minutes for the required Parts, or 135–180 minutes with Part 8.

If you run short, cut in this order: Part 8 first, then the optional fourth bug in Part 6. Don't cut the three required bugs in Part 6 or the stepwise parity test in Part 2. The Month 5 overview lists both under "never skip". Part 7 needs Session 5's trained checkpoint. If training hasn't finished, do Parts 6, 8 and 9 now (about 1.5–2 h) and Part 7 as a short separate sitting once the checkpoint exists.

This session separates three questions that are easy to mix up: *is the cache mathematically correct* (this session), *does the model write good text* (Session 5), and *is it faster* (Session 9).

### What carries over and what is new

| From Sessions 6–7 | New in this session |
|---|---|
| Attention-level tests (`test_attention_cache.py`) | Model-level tests across all layers, positions, and the generators |
| A greedy agreement check on 20 tokens | Logit parity at **every** step, with fixed continuations |
| Assumed eval-mode determinism | A test showing why `eval()` is required even inside `inference_mode()` |
| Correct code | Deliberately broken code, to prove the tests can fail |

### Names in your code

The session text uses the generic names from Sessions 6–7. This is what each one is in your Month 5 code. Your tests import the generators from `gpt.generate`, which holds the same code as `scripts/generate_cached.ipynb`.

| Session text | In your code |
|---|---|
| `generate_cached`, `generate_uncached` | `gpt/generate.py`. Both default to `greedy=False`, so pass `greedy=True` wherever a test says "greedy" |
| Shared validation | `validate_prompt_input(model, prompt_ids, max_new_tokens)`: 1-D, nonempty prompt, `N >= 1`, `not model.training`. The capacity check is **not** in it (see Part 4) |
| `cache_length(...)` | `model.cache_length(kv_cache)`, a method on `TransformerDecoder` |
| Mask slice `self.mask[P:S, :S]` | `self.get_buffer("mask")[P:P+T, :P+T]` in `CausalSelfAttention.forward` (`T` is `T_new`, `P + T` is `S`) |
| Position offset | `Embedding.forward(x, start_pos=0)`: `torch.arange(start_pos, start_pos+T, 1, device=x.device)` |
| Layer `i`'s `last_weights` | `model.repeated_attention.attn_blocks[i].masked_attn_block[1].last_weights`, overwritten on every call |
| Trace record | One tuple per call: `(operation, input_shape, start_pos, {layer_id: cache length after the call}, selected_id)` |
| `inference_mode()` in the generators | Your generators use `torch.no_grad()`. Both turn off gradient tracking, and neither changes layer behaviour, so Part 5's argument is the same |
| Train-mode guard | `CausalSelfAttention.forward` asserts `not self.training` whenever it is given a cache (see Part 5) |
| `tests/`, `notes/` | `Month 5/test/` and `Notes/Month5Notes/` |

### Before coding: predict (Sitting 1, 10 min)

**Type:** Deep thinking. You write answers in your notes, with no code.

**Why:** If you write your guesses down first, you can see afterwards what you actually learned. Each question is answered later in the session: question 2 by Part 1's fixed continuations, question 3 by Part 5, and questions 1 and 4 by the bug log in Part 6. Question 4 matters most. If you can't predict which test catches which bug, you don't yet know what each test is for.

In `Notes/Month5Notes/session 8.md`:

1. Why can plausible text hide a broken cache?
2. Why compare logits on the same fixed continuation, rather than comparing two independently generated strings?
3. Why is `torch.inference_mode()` alone not the same as `model.eval()`?
4. Which of your tests would catch a position offset that restarts at 0? Which would catch the naive `mask[:T_new, :S]` slice?

---

## Sitting 1 — Build the evidence on CPU (Parts 1–5, about 2 h 15 min – 3 h including Predict)

### Part 1 — Fix the tolerance policy and the test model before writing any test (20–30 min)

**Type:** Deep thinking, then coding. Decide the tolerance policy, then write the `tiny_model` fixture and parametrization.

**Why:** Every test in this session answers "are these two numbers close enough?" and runs on some model. Both choices have to be made **before** you see a failure. If you pick the tolerance after a test fails, you will pick whatever number makes it pass, and a real bug passes with it. The policy below works because the two kinds of difference are far apart. Rounding differences in float64 sit under `1e-8`. A wrong position or mask moves logits by 0.1–1 or more, at least 7 orders of magnitude more. The fixture is built so that each kind of bug actually changes the numbers. With one layer, cross-layer bugs can't happen. Without dropout, a missing `eval()` changes nothing. With every dimension equal, a transposed axis still has the right shape. Skip this Part and later tests can pass for the wrong reason.

**What to do:**

**Step A — The tolerance policy.** Compare with `torch.testing.assert_close`, never bitwise.

| dtype | `atol` | `rtol` |
|---|---|---|
| float64 | 1e-8 | 1e-6 |
| float32 | 1e-5 | 1e-4 |

If a test fails, investigate before relaxing a tolerance. Small differences are expected, because cached and uncached paths multiply matrices of different shapes and may sum in a different order. Floating-point addition is not associative, so a different order gives slightly different last digits. That is why bitwise equality is the wrong test. The [caching explanation](https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation) from Session 6 describes the same equivalence these tests check: cached decoding must reproduce full-prefix outputs. Tolerance is never a reason to accept a wrong position or mask: those produce errors of order 0.1–1, not 1e-6.

**Step B — The fixture.** In `Month 5/test/test_kv_cache.py`, next to `test_attention_cache.py` and `test_generate.py`:

```python
def tiny_model(seed: int, dtype=torch.float64):
    # GPTConfig(vocab_size=37, block_size=32, n_embd=24, n_head=3, n_layer=3, dropout=0.1)
    # torch.manual_seed(seed); build; .to(dtype); .eval()
```

In your code, `GPTConfig` takes `dtype` directly, so pass `dtype=dtype` to the config instead of calling `.to(dtype)` afterwards. Set `dropout=0.1` explicitly: your config's default is 0.2, and the fixture should not depend on a default that might change.

Each choice exists so that a specific bug changes the numbers:

- **Three layers**, so layer isolation and per-layer offsets are actually exercised. Session 6 tested one attention module, and Session 7 Part 3 checked one prefill and one decode. Bugs between layers (a shared `layer_id`, one layer appending twice) need at least two layers. With three, there are pairs that don't include layer 0.
- **Nonzero dropout** (0.1), so forgetting `eval()` makes a difference. Part 5 depends on this. With `dropout=0`, train mode and eval mode compute the same thing, and no test could tell them apart.
- `vocab_size=37` and `block_size=32` are deliberately different from every other dimension, so a mixed-up axis fails a shape check. If two dimensions were equal, indexing the wrong axis would still give a tensor of the right shape, filled with wrong numbers.
- **float64** by default, so rounding noise is far below the `1e-8` tolerance and any real bug stands out. Part 7 repeats the key checks in the dtype you will actually benchmark with.

**Step C — Parametrize and fix the inputs.** Parametrize over seeds `[0, 1, 2]` and prefix lengths `[1, 2, 7, 16]`, so each parametrized test runs 3 × 4 = 12 times. Several seeds mean a passing test can't depend on one lucky set of weights. Several prefix lengths put the cache boundary in different places: a single token, a short prefix, and one that fills half of `block_size = 32`.

Generate token sequences with a seeded `torch.Generator`, so every test uses **fixed** continuations. With a fixed continuation, one early wrong token selection cannot change all later inputs and hide or invent failures. If each path chose its own next tokens, one early disagreement would give the two paths different inputs from then on. Every later comparison would fail for that reason alone, and you couldn't tell a real bug from that one early disagreement.

### Part 2 — Show cached logits equal full recomputation at every position (35–45 min)

**Type:** Testing. Write four parity tests and the `full_logits` helper.

**Why:** This is the central claim of the whole KV-cache stage: the cached path computes the same logits as recomputing everything. The four tests below (the first four of the eleven) each check a different calling pattern. Each pattern can hide bugs the others miss. The most important blind spot is that **prefill parity alone cannot see an offset bug**. During prefill the cache is empty, so `P = 0`. Then `start_pos = 0` and `mask[P:S, :S]` is the same as `mask[:T_new, :S]`. A correct implementation and both offset bugs give identical numbers there. Only tests that decode after something is already cached can catch them. Session 7 checked one prefill and one decode. Here you check every step, at every prefix length.

**What to do:**

| Test | Procedure | Required evidence |
|---|---|---|
| No-cache preservation | Run `kv_cache=None` forward; rerun your Session 4 shape/loss tests and the Month 4 attention tests | All still pass |
| Prefill parity | `model(ids[:, :P])` vs `model(ids[:, :P], kv_cache={})` | Last-position logits close (all positions, if you return them) |
| Stepwise parity | From an empty cache, feed a fixed sequence one token at a time; at each step compare with the uncached full-prefix logits for that position | Every step close |
| Prefix-plus-suffix parity | Prefill `P` tokens, then feed suffix tokens one at a time | All suffix positions close |

What each test rules out:

- **No-cache preservation.** *Rules out:* the cache edits changing the `kv_cache=None` path that `train.py`, `generate_uncached`, and your Session 5 checkpoint depend on. This path is also the **reference** every other parity test compares against. If it changed, every later test would compare against the wrong numbers.
- **Prefill parity.** *Rules out:* the cached path processing the prompt differently, for example an empty `{}` treated as "caching off" (the `if kv_cache:` bug from Session 6), or a block that doesn't pass the cache on. As explained above, it cannot catch offset bugs, so it can't be your only parity test.
- **Stepwise parity.** *Rules out:* errors that grow with the cache (concatenating on the wrong axis, appending twice) and every offset bug. From the second step on, `P ≥ 1`, so a wrong `start_pos` or mask slice changes the logits.
- **Prefix-plus-suffix parity.** *Rules out:* bugs in the switch from a multi-token prefill to one-token decodes, which is exactly the pattern `generate_cached` uses. Stepwise parity never prefills more than one token. So a prefill that computes its own output correctly but stores the wrong K/V (for example, only the last position) would pass stepwise and fail here. Parametrizing `P` over 1, 2, 7, 16 moves that switch point around.

Write a helper `full_logits(model, ids)` that returns the uncached `[T, V]` logits once. Each cached step then compares against one row, which keeps the test fast. Causal attention makes this correct: row `t` of a single full forward pass depends only on tokens `0..t`, so it equals the output of running the prefix `0..t` alone. It is also cheaper. For 16 steps, a fresh uncached forward per step processes 1 + 2 + … + 16 = 136 positions, while one call processes 16.

### Part 3 — Add one test aimed at each known bug (30–40 min)

**Type:** Testing. Write three regression tests.

**Why:** A failing parity test tells you *that* something is wrong, not *what*. "Stepwise parity failed" could mean positions, the mask, cache growth, or one layer overwriting another. Each test here (tests 5–7 of the eleven) is built around one specific bug from Sessions 6–7, so when it fails, its name tells you where to look. These are also the "expected catchers" in Part 6. There you check that each one really fails when its bug is injected.

**What to do:**

| Test | Procedure | Must fail if... |
|---|---|---|
| Position-offset regression | Prefix length `P ≥ 2`, then one decode step | Positions restart at 0 on each call. Any `P ≥ 1` catches this: at `P = 1` the decoded token gets position 0 instead of 1. The values 2, 7, 16 also check larger offsets |
| Mask regression | After prefilling `P ≥ 2`, a decode step's `last_weights` is positive at all `P + 1` keys, **and** its logits match the full-prefix logits | The slice is `mask[:T_new, :S]` (the new token sees only key 0) |
| Layer isolation | After a prefill, for every pair of layers `i ≠ j`: K tensors differ in value and have different `data_ptr()`s; every layer's length equals `cache_length(...)` | Layers share one tensor, write to the wrong `layer_id`, or have different lengths |

What each test rules out:

- **Position-offset regression.** *Rules out:* `Embedding` ignoring `start_pos`, so every decoded token is embedded as if it were the first token (Session 7 Part 2 Step B). Part 6 injects exactly this.
- **Mask regression.** It checks two separate things. Softmax over finite scores is never exactly 0, so a weight of 0 means that key was masked out. Under the naive slice, the decode row is `1 0 0 …`: the new token sees only key 0 and can't even see itself. The positivity check catches that directly. The logit check adds that the visible keys produced the right output, which positivity alone doesn't prove. *Rules out:* the naive `mask[:T_new, :S]` slice from Session 6 Part 1 step 7. Note that with `T_new = 1` the correct row is all ones, so this test only checks that no key is hidden. The case where a correct row mixes 0s and 1s is the chunk case (Session 6's test 4, and Part 8 here).
- **Layer isolation.** Each of its three checks catches a different bug. *Different values* rules out one layer overwriting another's entry (a wrong `layer_id`). *Different `data_ptr()`s* rules out two dict entries pointing at the same tensor, where writing one changes the other. *Equal lengths* rules out a layer that appended twice or not at all. This is also where you confirm that each layer's own `P` agrees with the decoder's `past_length`, as Session 7 Part 2 Step C promised.

Why test that the K tensors differ *in value*? Different weights per layer guarantee different keys, so equal values reveal that one layer overwrote another's entry.

### Part 4 — Test the generator: request isolation, boundaries, call counts, agreement (30–40 min)

**Type:** Testing. Write four generator tests, including the forward-call hook and the near-tie check.

**Why:** Parts 2–3 call the model directly, with a cache the test creates. `generate_cached` creates its own cache, decides how many calls to make, chooses which token to feed back, and validates the request. That is the function Session 9 times, and its bugs are invisible to model-level tests. A cache that leaks between requests, an extra forward call, or a missing capacity check all leave every model-level parity test passing. These four tests (8–11 of the eleven) cover the generator. Several of them check the contract you wrote down in Session 7 Part 1.

**What to do:**

| Test | Procedure | Required evidence |
|---|---|---|
| Request isolation | Run request A with `generate_cached`, then request B; compare B with B on a freshly constructed model with the same seed | Identical B outputs; also `model.state_dict().keys()` is unchanged, so nothing was stored on the model |
| Boundary handling | `P + N == block_size` succeeds; `P + N == block_size + 1` raises `ValueError` before any forward pass | Count forward calls with a hook: 0 on the overflow request |
| Generator accounting | `N = 1`: exactly 1 forward call (prefill only), final cache length `P`. `N = 5`: 5 calls, final length `P + 4` | Matches the Session 7 Part 1 contract |
| Greedy agreement | Several short prompts; compare `generate_cached` vs `generate_uncached` IDs | Identical IDs, **if** no near-ties (below) |

What each test rules out:

- **Request isolation.** *Rules out:* request A's K/V showing up in request B, through a mutable default `kv_cache={}` or a module-level dict. This is Part 6's third injected bug. The reference is a fresh model that has never seen request A, so any leftover state shows up as a difference. The `state_dict` check rules out a cache registered as a buffer on the model, which would also be saved into checkpoints. A cache kept in a plain Python attribute wouldn't appear in `state_dict`. The comparison of B's outputs is what catches that case.
- **Boundary handling.** *Rules out:* an off-by-one in the capacity check in either direction. The first case shows the rule isn't too strict, and the second shows it isn't too loose. It also rules out a check that runs only after the prefill has already done the work. The hook count of 0 proves the request was rejected before any compute. This is the same rule and test as Session 4's `generate_uncached`, so both generators accept exactly the same requests. (Session 4 notes the rule is conservative by one: the last forward pass sees only `P + N - 1` tokens.)
  **Your code today will fail this test, and that is the test doing its job.** With `P = 4` and `N = 29` (`P + N = 33` on `block_size = 32`): `generate_cached` raises `AssertionError` from its own `assert`, not `ValueError`, though it does make 0 forward calls. `generate_uncached` has no capacity check at all. It crops its input to the last `block_size` tokens and makes 29 forward calls. That is the cropping Session 9's contract rules out ("uncropped"), and the check is not in the shared `validate_prompt_input` that Session 7 Part 4 asked for. Record what you see, then decide whether the code or the test should change.
- **Generator accounting.** *Rules out:* feeding the final token back (`N + 1` calls, cache length `P + N`), feeding the prompt again on every step, and a decode loop with the wrong range. `N = 1` is the edge case where the decode loop must run zero times. With your generator, count calls with a forward hook on the model, and read the final cache length from the last trace record: every value in `trace[-1][3]` must equal `P` for `N = 1` and `P + 4` for `N = 5`. Your notebook's trace already shows this shape: for `P = 2, N = 6` it ends at length 7 in both layers, which is `P + N - 1`.
- **Greedy agreement.** *Rules out:* generator bugs outside the model. This is the **only** test that checks the generator feeds back the right token. For example, if your loop fed back a slot of `new_tokens` not yet filled (still 0 from `torch.zeros`) instead of `new_token`, every model-level parity test would still pass. Request isolation would also pass, because both sides of its comparison use the same buggy generator. And accounting would still count `N` calls.

**Near ties:** if the top-two logit gap at some step is below about `1e-6`, tiny numerical differences may legitimately flip the `argmax`. In the greedy test, compute the gap from the uncached logits. Skip (and log) prompts where any step is a near tie, rather than relaxing the test. If IDs diverge **without** a near tie, it is a bug.

Why skip instead of relaxing? A rule like "allow one mismatched token" would also accept a real bug that changes one token. Skipping only the prompts that contain a genuine near tie keeps the test strict everywhere else. Logging them keeps the skips visible: if most prompts get skipped, the test isn't checking much. The gap is computed from the uncached logits because the uncached path is the reference.

Your notebook compared the generators in **sampling** mode, with the same seeded `torch.Generator` on both sides. That works as a quick check, but it is a different test: it also depends on both generators drawing random numbers in the same order. The near-tie rule only makes sense for `argmax`. So the greedy agreement test passes `greedy=True` explicitly, because both of your generators default to sampling.

### Part 5 — Show why `eval()` matters inside `inference_mode()` (10–15 min)

**Type:** Testing, with a little reading (the PyTorch `inference_mode` docs) for the docstring.

**Why:** Every other test runs in eval mode, so none of them can show what goes wrong without it. This test makes prediction 3 concrete. It is the evidence behind Session 7's choice to have the generators assert `not model.training` instead of switching modes silently. It is also a check on the fixture. The test is expected to fail. If it ever passes, dropout isn't active in your fixture (for example, dropout became 0, or something calls `.eval()` behind your back). Then your suite could no longer detect a missing `eval()` at all. *Rules out:* a fixture that can't tell train mode from eval mode.

**What to do:** Add one test: build the fixture, call `.train()`, wrap in `torch.inference_mode()`, and run stepwise parity. It should **fail**: dropout draws a different mask on every call, so the cached K/V and a recomputation of them do not even match each other. Mark the test as expected to fail (`pytest.raises(AssertionError)` around the comparison) and write its docstring as the answer to prediction 3.

**In your code, the cached path can't run in train mode at all.** `CausalSelfAttention.forward` asserts `not self.training` as soon as it gets a cache. So the first cached call raises `AssertionError` before any comparison happens. If you wrap the whole test in `pytest.raises(AssertionError)`, it passes because of the guard, not because of dropout. That hides exactly what this Part is meant to show. Split it into two checks, both in train mode inside `torch.inference_mode()`:

1. **The guard fires.** A cached call raises, and the message is the one from your guard (`pytest.raises(AssertionError, match="eval mode")`). *Rules out:* someone deleting the guard and letting a train-mode cache through silently.
2. **The reason for the guard.** Two **uncached** forward passes on the same input give different logits: wrap `assert_close` in `pytest.raises(AssertionError)`. On the fixture this difference is large (about 0.67 for seed 0), nowhere near rounding noise. If recomputing the same input doesn't match itself, a cache can't match a recomputation either. *Rules out:* a fixture whose dropout isn't active.

The docstring answers prediction 3:

- `inference_mode()` turns off gradient tracking (no graph, less memory).
- `eval()` changes **layer behavior**: dropout becomes the identity (and BatchNorm would use running statistics).

Neither implies the other ([PyTorch `inference_mode` docs](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)). This is why the generators assert `not model.training` instead of silently switching modes.

Sitting checkpoint: the full suite passes on CPU. Stop here. Sitting 1 ends.

---

## Sitting 2 — Prove the evidence is real (Parts 6–9, about 2–3 h)

### Part 6 — Break the code on purpose and check each test catches its bug (60–80 min)

**Type:** Testing, then deep thinking. Inject each bug and run the suite, then explain each result in the bug log.

**Why:** Every test so far has passed, and a passing test is evidence only if it *can* fail. A test with a mistake in it can pass forever: comparing cached logits with themselves, using the wrong tolerance, or decoding only at `P = 0`. Injecting each known bug and watching its named test fail turns "the tests pass" into "the tests would have caught it". The Month 5 completion gate requires exactly this: "the cache parity suite passes, including detection of the three injected bugs." Inject the bugs **one at a time** so each failure belongs to one bug. With two bugs in at once, you couldn't tell which test caught which.

**What to do:** Introduce each bug **separately**, run the suite, record which tests fail, then restore the correct code:

| Injected bug | How to inject | Expected catcher(s) |
|---|---|---|
| Wrong position offset | `Embedding` ignores `start_pos` (always `arange(0, T)`). In your code: `torch.arange(0, T, 1, device=x.device)` in `Embedding.forward` | Position-offset regression, stepwise, prefix-plus-suffix |
| Wrong mask | `self.mask[:T_new, :S]` instead of `self.mask[P:S, :S]`. In your code: `self.get_buffer("mask")[:T, :P+T]` instead of `[P:P+T, :P+T]` | Mask regression, stepwise, prefix-plus-suffix |
| Cache reused across requests | Give `generate_cached` a parameter `kv_cache={}` used as the cache (a mutable default), or create the dict once at module level. In your code: replace `cache = {}` inside the function | Request isolation |

As you read the results, compare them with your prediction 4:

- **Wrong position offset.** Prefill is unaffected, because `start_pos` was 0 there anyway. Every decode is embedded at the wrong position.
- **Wrong mask.** Every decode after something is cached sees only key 0. Prefix-plus-suffix fails too, because every decode in it has `P ≥ 1`.
- **Cache reused across requests.** Request isolation is the only listed catcher, because it is the only test that runs two requests and compares the second with a clean run. Other generator tests that run in the same process may also fail, because the shared cache keeps growing across calls. Note which ones.

Restore each bug completely before injecting the next one. Otherwise a leftover from the previous bug can show up in the next row of your log.

Optional fourth bug: compute `past_length` **after** layer 0 has run (read `kv_cache[0]` inside the block loop). In your code, `past_length` is used in only one place, `Embedding`'s `start_pos`, and each attention layer reads its own `P` from its own entry. Before injecting, work out where a "read after layer 0" bug could even live in your structure, and which number it would corrupt. Record what fails.

Write `Notes/Month5Notes/session 8 - bug log.md` with one row per bug: *bug, how injected, tests that failed, failure message excerpt, tests that unexpectedly passed*. If a bug is caught by **no** test, write the missing test and record that too.

The "tests that unexpectedly passed" column is the most useful one. Every entry is a test that missed a bug you expected it to catch. Either your understanding of that test was wrong, or the test has a gap. The failure message excerpt shows whether the failure is about values (logits 0.1 or more off) or about shapes. That tells you whether the test failed for the reason you expected.

### Part 7 — Rerun parity on the trained checkpoint and the final device (45–60 min)

**Type:** Testing. Run the checks on the real model and device, and record the numbers.

**Why:** Everything so far ran on a tiny random model, in float64, on CPU, with `block_size = 32`. Session 9 times something else: your trained ~11M model with its 1024-token context, in the dtype and on the device you benchmark with. Float32 keeps about 7 significant digits against float64's 16, and a GPU may use different kernels and a different summation order. So the cached/uncached differences are larger, and the starting tolerance may not hold. This Part measures how large they actually are. Session 9's correctness guard (identical greedy IDs at `N = 50` before any timing) then rests on recorded numbers, not on hope. Session 7 kept every `state_dict` key unchanged, so this checkpoint still loads with `strict=True`. If Session 5's training run hasn't finished yet, do this Part when the checkpoint exists, as the Month 5 overview's overlap note says.

**What to do:** When Session 5's best checkpoint exists:

1. Load it on the device and in the dtype you will benchmark with.
2. Use your Session 5 sample prompt. Run prefill parity, stepwise parity for 64 fixed continuation tokens, and greedy agreement for 200 tokens.
3. Record the maximum absolute and relative logit differences. If the float32-on-GPU differences exceed the starting tolerance, record the values and justify any new tolerance in one sentence. A tolerance change must be explained by numbers, not by "the test failed".

The justification should show the size gap from Part 1: the observed rounding differences are still far below the errors of 0.1 and up that a real position or mask bug produces. If the observed differences come anywhere near that range, it is a bug to investigate, not a tolerance to raise.

Correctness on the tiny random model plus agreement on the trained model is the evidence. Cache correctness does not depend on the model writing good English. The cache is arithmetic, and random weights exercise the same arithmetic as trained ones. The trained model adds the real dtype, device, and sizes.

### Part 8 — Optional: exercise the full offset mask with multi-token chunks (15–20 min)

**Type:** Testing, with some deep thinking about the `[T_new, S]` mask.

**Why:** Generation only ever decodes one token at a time, and with `T_new = 1` the correct mask row is all ones. That is why a mask bug can produce a row that looks almost right. With chunks of 2–4 tokens after a prefill, the mask is a `[T_new, S]` block whose rows mix 0s and 1s, like the `P = 3, T_new = 2` example you derived by hand in Session 6 Part 2. That is the only shape where a slice that is off by some rows changes some values but not others. It is optional because `generate_cached` never feeds chunks. Real engines do feed prompts in chunks (often called chunked prefill), so this is the case you'll meet in them later.

**What to do:** Feeding a suffix in chunks of 2–4 tokens after the prefill exercises the full `[T_new, S]` offset mask. Your Session 6 tests already cover one such case at the attention level. A public chunked-prefill API is **not** required. Understanding the offset mask is.

### Part 9 — Explain from memory (15–20 min)

**Type:** Deep thinking. Explain without notes, and write no code.

**Why:** Passing tests shows the code works. Explaining it from memory shows *you* understand why. Session 9 relies on that understanding when it refuses to time a cache it hasn't proven correct, and Session 11's oral defense asks for these arguments without notes. Use your own bug log as the example. An explanation grounded in a bug you actually saw is much harder to forget than one you memorized.

**What to do:** Answer without notes:

- Why can plausible text hide a broken cache? (Use a bug from your log that changed logits but rarely changed the `argmax`.)
- Why compare the same fixed continuation rather than two independently sampled strings?
- Why is inference mode alone not the same as `model.eval()`?

### Deliverable

- `test/test_kv_cache.py` with all required cases, parametrized.
- `Notes/Month5Notes/session 8 - bug log.md`.
- Trained-checkpoint parity results on the final device, with maximum differences recorded.

### Exit criteria

- [ ] Required tests pass before any performance claim.
- [ ] Bugs in positions, masks, and request isolation are each detected by specific tests.
- [ ] Cache correctness does not depend on the trained model being linguistically good.

### Bridge to Session 9

You now have two generators that provably compute the same thing: one recomputes the whole prefix at every step, the other reads stored K/V. That makes a speed comparison meaningful, because any time difference comes from the work removed, not from computing something different. Session 9 measures that difference without fooling yourself: synchronized timing, fixed boundaries, warm-up, repeats, and raw data saved before any summary.
