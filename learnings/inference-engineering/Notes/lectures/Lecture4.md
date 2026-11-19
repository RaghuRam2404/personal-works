# Lecture 4 — From Healthy Activations to a Trained GPT

Revision notes for Month 4 (Sessions 0–16, plus the optimizer study done during Session 14). Read them top to bottom to rebuild the chain from memory. A network trains well only if its activations and gradients stay in a healthy range. You check that with diagnostics, you can write the gradients by hand, and a fixed hierarchy of context is not enough, so attention replaces it. Attention then grows into a multi-head module, which becomes a decoder-only Transformer trained on TinyShakespeare. Every number is a real output recorded in the scripts, the run logs or the notes.

**How to use these notes:** Parts 1–18 give the ideas, the code and the results in learning order. Part 19 collects the results, Part 20 the mistakes that were hit and fixed, and Part 21 is a self-check that includes the Session 16 oral examination.

| Part | Topic | Source files |
|---|---|---|
| 1 | The first loss and output confidence | [1 initialization.py](../../Month%204/1%20initialization.py) |
| 2 | Tanh saturation and fan-in scaling | [1 initialization.py](../../Month%204/1%20initialization.py) |
| 3 | Zero initialization and symmetry | [1 initialization.py](../../Month%204/1%20initialization.py) |
| 4 | BatchNorm by hand | [2 batchnorm.py](../../Month%204/2%20batchnorm.py), [2 1 batchnorm.py](../../Month%204/2%201%20batchnorm.py) |
| 5 | A deep network as layer classes, and four diagnostic tools | [3 deep nn.py](../../Month%204/3%20deep%20nn.py) |
| 6 | What the diagnostics showed (Parts A–E and the final run) | [3 deep nn runs.md](../../Month%204/3%20deep%20nn%20runs.md), [3 deep nn.py](../../Month%204/3%20deep%20nn.py) |
| 7 | Backprop by hand through cross-entropy, BatchNorm and the embedding | [4 backprop ninja.py](../../Month%204/4%20backprop%20ninja.py) |
| 8 | Training with manual gradients | [4 backprop ninja.py](../../Month%204/4%20backprop%20ninja.py) |
| 9 | The WaveNet-style hierarchy | [5 wavenet.py](../../Month%204/5%20wavenet.py) |
| 10 | The TinyShakespeare pipeline and the bigram baseline | [6 shakespeare.py](../../Month%204/6%20shakespeare.py), [gpt/tokenizer.py](../../Month%204/gpt/tokenizer.py), [gpt/data.py](../../Month%204/gpt/data.py), [gpt/bigram.py](../../Month%204/gpt/bigram.py) |
| 11 | Self-attention on one sentence (Raschka walkthrough) | [7 sr singleheadattention.py](../../Month%204/7%20sr%20singleheadattention.py) |
| 12 | Why scores are divided by `sqrt(D)` | [8 session11.py](../../Month%204/8%20session11.py) |
| 13 | Causal attention with explicit loops | [gpt/attention.py](../../Month%204/gpt/attention.py), [8 session11.py](../../Month%204/8%20session11.py), [8 session11_loopattentiontest.py](../../Month%204/8%20session11_loopattentiontest.py) |
| 14 | Vectorized attention, parity tests and tests with teeth | [gpt/attention.py](../../Month%204/gpt/attention.py), [9 session12_paritytest.py](../../Month%204/9%20session12_paritytest.py), [9 session12.py](../../Month%204/9%20session12.py) |
| 15 | Multi-head attention: loop, tensor axis, module | [gpt/attention.py](../../Month%204/gpt/attention.py), [10 session13.py](../../Month%204/10%20session13.py), [gpt/tests/test_multihead_attention.py](../../Month%204/gpt/tests/test_multihead_attention.py) |
| 16 | The decoder-only Transformer | [10 session14.py](../../Month%204/10%20session14.py) |
| 17 | Training the Transformer: Runs 1–6 | [session14_trainlog.md](../../Month%204/session14_trainlog.md) |
| 18 | Optimizers from SGD to AdamW, the schedule, clipping, and Run 4.2 | [11_session14_optimizer_test.ipynb](../../Month%204/11_session14_optimizer_test.ipynb), [test.ipynb](../../Month%204/test.ipynb), [10 session14.py](../../Month%204/10%20session14.py) |
| 19 | Results (real numbers, from the recorded outputs) | all |
| 20 | Mistakes hit and fixed | all |
| 21 | Self-check, including the Session 16 oral examination | all |

The month has two halves. **Parts 1–9 are about whether a network can learn at all.** Check the first loss, keep every layer's activation and gradient scale steady, and know exactly which gradient each operation sends back. **Parts 10–18 are about what a position is allowed to see.** A bigram sees one character and a fixed tree sees a fixed window. Causal attention lets each position choose, by content, which earlier positions to read. The Transformer stacks that choice with per-position computation and trains every position of a sequence in parallel.

---

## Part 1 — The first loss and output confidence

Sessions 0–2 reuse the Month 3 names MLP unchanged so that any change in behaviour comes from the initialization alone.

| Setting | Value |
|---|---|
| Vocabulary `V` | 27 (`.` plus `a`–`z`) |
| `block_size` | 3 |
| `emb_size` | 10 |
| `n_hidden` | 200 |
| Batch | 32 |
| Steps | 200,000 (lr 0.1, then 0.01 after step 100,000) |
| Split | 80 / 10 / 10 of the windows |
| Seed | 42, used by the generator `g` for `C`, `W1`, `b1`, `W2`, `b2` |

The chain being initialized:

```text
IDs [B,3] → C[IDs] [B,3,10] → view [B,30] → @W1 + b1 [B,200] → tanh → @W2 + b2 [B,27] → cross-entropy
```

### 1.1 What the first loss should be

At step 0 the network knows nothing, so it should give each of the 27 characters the same probability `1/27`. The loss of a uniform guess is

$$L_0 = -\log\frac{1}{V} = \log 27 = 3.2958$$

A first loss far above this means the network is **confidently wrong**. That is a problem with the initialization, not with the optimizer.

### 1.2 Measured

```python
W2 = torch.randn(size=(n_hidden, nchars), generator=g) * 0.01   # small output weights
b2 = torch.randn(size=(nchars,), generator=g) * 0               # no class favoured
```

| Output layer | First mini-batch loss | Train / Dev / Test after training |
|---|---:|---|
| `W2 = randn`, `b2 = randn` | **23.5189** | 1.9043 / 2.3265 / 2.3657 |
| `W2 = randn * 0.01`, `b2 = 0` | **3.3221** | 1.8449 / 2.3123 / 2.3599 |

Why it works: `logits = h1 @ W2 + b2`. With `W2 = randn` the logits have a wide spread. Softmax turns a wide spread into a peaked distribution, and a peaked wrong guess costs a lot. With `W2 * 0.01` and `b2 = 0`, the logits are near 0, the softmax is near uniform, and the loss starts near `log 27`. It is 3.3221 rather than exactly 3.2958 because the logits are small but not exactly zero.

With the unscaled layer, the first stretch of training is spent only on shrinking the logits. Those steps are wasted.

> **Rule to remember:** check the first loss against `log V` before anything else. One forward pass tells you whether the output layer is overconfident.

---

## Part 2 — Tanh saturation and fan-in scaling

### 2.1 Saturation

The derivative of tanh is

$$\frac{d}{dx}\tanh(x) = 1 - \tanh^2(x)$$

When `|tanh(x)|` is close to 1, the derivative is close to 0. A saturated unit passes almost no gradient back to `W1`, `b1` and `C`. A unit that is saturated for every example in the batch is dead: it never learns.

Saturation is measured after the first forward pass as the fraction of `|h1| > 0.97`, and drawn as an image (white = saturated):

```python
values_above_0_97 = (h1.view(-1).abs() > 0.97).float().sum()/len(h1.view(-1).tolist()) * 100
plt.imshow(h1.abs() > 0.97, cmap='gray', interpolation='nearest')   # white = True
```

| First-layer init (output layer small in all three) | Saturated after step 0 | Train / Dev / Test |
|---|---:|---|
| `W1 = randn` | 68.42 % | 1.8449 / 2.3123 / 2.3599 |
| `W1, b1 = randn * 0.01` | 0 % (image fully black) | 1.8866 / 2.2932 / 2.3144 |
| `W1 = randn * (5/3)/√30` | 18.5 % | 1.8089 / 2.2801 / 2.3234 |

Why `W1 = randn` saturates: the pre-activation is a sum over 30 inputs, so its std is about `std(W1) · √30 · std(emb) ≈ 5.5`. Most of those values land where tanh is flat.

- `* 0.01` removes saturation, but it is a magic constant. The pre-activations are then so close to 0 that tanh is almost linear, and the layer barely uses its nonlinearity.
- The `(5/3)/√fan_in` scale leaves about 18 % saturation, which is acceptable: most units sit in the curved part of tanh and still pass gradient.

### 2.2 Why `1/√fan_in`: variances add

A quick test with `x ~ N(0, 1)` of shape `(100, 200)` multiplied by a `(200, 100)` weight matrix:

```python
x = torch.randn(100,200)
w = torch.randn(200,100) / 200**0.5     # sqrt of fan-in
xw = x @ w
```

| Weight scale | mean(xw) | std(xw) |
|---|---:|---:|
| `randn` (std 1, ignores fan-in) | 0.0868 | **14.31** |
| `randn * 0.2` (a guess) | -0.0089 | 2.81 |
| `randn / √200` | -0.0046 | **1.01** |

Each output element is a sum of 200 products. Independent variances add, so

$$\mathrm{std}(xw) \approx \sqrt{\text{fan\_in}}\cdot \mathrm{std}(w)\cdot\mathrm{std}(x) = \sqrt{200} \approx 14.1 \quad\text{for } \mathrm{std}(w)=1$$

The guess `0.2` gives `0.2 × 14.1 = 2.83`, which matches 2.81. It would be wrong for any other fan-in. Only `std(w) = 1/√fan_in` brings the output back to std 1 for every layer size.

### 2.3 The gain

Tanh always squashes: even with input std 1, its output std is smaller. Stacked over layers, the signal keeps shrinking. The fix is a gain:

$$\mathrm{std}(W) = \frac{\text{gain}}{\sqrt{\text{fan\_in}}},\qquad \text{gain}_{\tanh} = \frac{5}{3}$$

which is exactly `W1 * (5/3)/((emb_size * block_size) ** 0.5)` in the code. The same idea gives √2 for ReLU, which zeroes half its inputs.

> **Rule to remember:** the goal is not a constant. The goal is that the signal neither explodes nor shrinks from layer to layer. `gain/√fan_in` is how that is achieved.

### 2.4 What fixed what

| Problem | Fixed by | Fastest detector |
|---|---|---|
| Overconfident logits | scaling the **output** layer (`W2 * 0.01`, `b2 = 0`) | first-batch loss vs `log 27` |
| Saturated hidden units | scaling the **first** layer (`gain/√fan_in`) | `|h1| > 0.97` fraction after one forward pass |

Neither fix solves the other problem. Scaling `W2` acts after the tanh, so it cannot change `h1`. Scaling `W1` changes `h1` but leaves the logits overconfident if `W2` is large. They are two different places in the chain.

The final losses in these tables differ by only 0.03–0.05 across inits, and the ordering is not even consistent between dev and test. One seed cannot rank them. The clear effect of the init in this one-hidden-layer network is at step 0 (23.5 → 3.3, 68 % → 18.5 % saturation). Init matters far more in deep networks, where scale errors compound (Part 6).

---

## Part 3 — Zero initialization and symmetry

The deliberate break: every layer parameter is multiplied by 0, and only the embedding table `C` stays random.

```python
W1 = torch.randn(size=(emb_size * block_size, n_hidden), generator=g) * 0
b1 = torch.randn(size=(n_hidden,), generator=g) * 0
W2 = torch.randn(size=(n_hidden,nchars), generator=g) * 0
b2 = torch.randn(size=(nchars,), generator=g) * 0
```

| Init | Train / Dev / Test |
|---|---|
| All of `W1, b1, W2, b2 = 0` | **2.6580 / 2.8156 / 2.8110** |
| `(5/3)/√fan_in` with a small output layer | 1.8089 / 2.2801 / 2.3234 |

It still trains (below the uniform 3.2958) but ends about 0.85 nats worse. Follow the gradients:

1. **Forward.** `l1 = embed @ 0 + 0 = 0`, so `h1 = tanh(0) = 0` for every unit and example. `logits = 0 @ W2 + b2 = 0`: a uniform start.
2. **Output weights.** `dL/dW2 = h1ᵀ @ dlogits = 0` because `h1 = 0`. `W2` never moves, so `h1` stays 0 forever.
3. **Hidden layer.** `dL/dh1 = dlogits @ W2ᵀ = 0` because `W2 = 0`. Every gradient behind it, `dW1`, `db1` and `dC`, is exactly 0 too.
4. **What trains:** only `b2`, because `dL/db2 = sum(dlogits)` does not depend on `h1`. The model becomes one constant logit vector, which can learn only how often each character appears. Every input gets the same prediction: a context-free unigram model.

**Symmetry.** All hidden units are identical: same incoming weights, same bias, same outgoing weights, same output, same gradient. Nothing distinguishes them, so they can never specialize. Zero is the extreme case, where the gradient is also zero. Any constant init has the symmetry problem: the units would get gradients, but identical ones.

> **Rule to remember:** randomness and scale do different jobs. Randomness breaks the symmetry between units. Scale controls saturation and confidence.

---

## Part 4 — BatchNorm by hand

### 4.1 The idea

Instead of hoping the init gives each hidden unit a unit-Gaussian pre-activation, force it. For a batch `x` of shape `[B, C]`, normalize each feature (column) over the batch:

$$\mu_c=\frac{1}{B}\sum_b x_{b,c},\qquad \sigma_c^2=\frac{1}{B}\sum_b (x_{b,c}-\mu_c)^2,\qquad \hat x_{b,c}=\frac{x_{b,c}-\mu_c}{\sqrt{\sigma_c^2+\epsilon}},\qquad y_{b,c}=\gamma_c\hat x_{b,c}+\beta_c$$

- The statistics are over **axis 0, the batch**. One mean and one variance per feature.
- `gamma` (`bngain`) and `beta` (`bnbias`) are learned, so the network can undo the normalization when that helps. Without them every unit would be pinned to N(0, 1) forever.
- A bias before BatchNorm is redundant: subtracting the batch mean removes it, and `beta` plays its role. This is why the deep network's Linear layers use `bias=False`.

### 4.2 Training vs evaluation

At training time the layer uses the current batch's statistics. So one example's output depends on which other examples share its batch, which adds a little noise (and acts as a mild regularizer). At evaluation time there may be a single example and no batch, so the layer uses **running** estimates collected during training:

```python
with torch.no_grad():
    running_mean = (1-momentum) * running_mean + momentum * batch_mean
    running_std  = (1-momentum) * running_std  + momentum * batch_std
```

They are updated under `torch.no_grad()` because they are bookkeeping, not parameters. No gradient should flow into them, and the optimizer never sees them.

### 4.3 First attempt and the fix

The first version, [2 batchnorm.py](../../Month%204/2%20batchnorm.py), trained with BN between the first Linear and the tanh (batch 8, momentum 0.001). The training mini-batch loss averaged **2.1733**, but full-split evaluation gave **train 3.6285, dev 4.0111, test 4.0076**. The daily log for 20 Oct records that the results were not as expected.

The cause is in the evaluation function. It is a different network from the one that was trained:

```python
# training path:   l1 → BN(batch stats) → tanh → @W2
# evaluation path in the first version:
l1 = embed @ W1 + b1
l1 = l1.tanh()                                                       # tanh first
h1_preact = bngain * (l1 - running_mean)/(running_std+epsilon) + bnbias
logits = h1_preact @ W2 + b2                                         # no tanh before W2
```

The reworked script, [2 1 batchnorm.py](../../Month%204/2%201%20batchnorm.py), evaluates with exactly the training order, swapping only the batch statistics for the running ones:

```python
l1_norm = (l1 - running_mean) / (running_std + epsilon)
h1_preact = bngain * l1_norm + bnbias
h1 = h1_preact.tanh()
logits = h1 @ W2 + b2
```

Its recorded results (batch 32, 200k steps):

| Setup | Train / Dev / Test |
|---|---|
| No BN, only the last layer scaled down | 1.8435 / 2.3146 / 2.3553 |
| No BN, `W1` with `(5/3)/√fan_in` | 1.8121 / 2.2779 / 2.3208 |
| BN, `W1 = randn` (unscaled), no `b1` | 1.9025 / 2.2830 / 2.3118 |
| BN, `W1` with `(5/3)/√fan_in` | 1.8467 / **2.2583** / 2.2942 |

BN with a badly scaled `W1` already reaches the level of the well-initialized network. That is BN's main job: it makes the forward pass insensitive to the weight scale. Part 6 shows what that insensitivity costs.

> **Rule to remember:** the evaluation path must be the same sequence of operations as training. Only the source of the mean and variance changes.

---

## Part 5 — A deep network as layer classes, and four diagnostic tools

### 5.1 The layer API

To build deep stacks, the code moves to small PyTorch-like classes. Each one stores its last output in `self.out` so the tools can inspect it.

```python
class Linear:
    def __init__(self, in_features, out_features, bias=True, generator=None):
        self.fan_in = in_features
        self.w = torch.randn(size=(in_features, out_features), generator=generator)
        self.b = torch.randn(size=(1, out_features), generator=generator) if bias else None
    def __call__(self, x):
        self.out = x @ self.w
        if self.b is not None:
            self.out += self.b
        return self.out

class BatchNorm1D:
    def __call__(self, x):
        if self.training:
            mean = x.mean(dim=0, keepdim=True)
            var = x.var(dim=0, keepdim=True)
            self.running_mean = (1-self.momentum) * self.running_mean + self.momentum * mean
            self.running_var  = (1-self.momentum) * self.running_var  + self.momentum * var
        else:
            mean, var = self.running_mean, self.running_var
        x_norm = (x-mean)/torch.sqrt(var + self.epsilon)
        self.out = self.bngain * x_norm + self.bnbias
        return self.out

class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out
```

The final configuration ("FinalRun"): 6 × [Linear(bias=False) → BatchNorm1D → Tanh], then Linear(100, 27) → BatchNorm1D(27).

```python
with torch.no_grad():
    layers[-1].bngain *= 0.1                    # low-confidence start (BN on the last layer)
    for layer in layers:
        if isinstance(layer, Linear):
            layer.w *= (5/3)/layer.fan_in**0.5  # gain / sqrt(fan_in)
params = [C] + [param for layer in layers for param in layer.parameters()]
```

Parameter count, derived from the layer list:

| Piece | Count |
|---|---:|
| `C` `[27, 10]` | 270 |
| Linear 30→100 (no bias) | 3,000 |
| 5 × Linear 100→100 (no bias) | 50,000 |
| 6 × BatchNorm1D(100), `gamma` + `beta` | 1,200 |
| Linear 100→27 with bias | 2,727 |
| BatchNorm1D(27) | 54 |
| **Total** | **57,251** |

### 5.2 The four tools

Each tool answers one question. Together they let you see a problem before waiting for the final loss.

| Tool | What it plots | Question it answers |
|---|---|---|
| 1 Forward | histogram of each Tanh's `out`, with mean, std and % `|out| > 0.97` | Are activations stable across layers, or shrinking/saturating? |
| 2 Backward | histogram of each Tanh's `out.grad` | Do gradients keep the same scale through the depth, or vanish/explode? |
| 3 Weight gradients | `W.grad` histogram and `std(W.grad) / std(W)` per Linear | Which layer learns relatively faster or slower than the rest? |
| 4 Update ratio over time | `log10(std(lr·grad) / std(param))` at every step | Is each step about 1/1000 of the weight's scale (≈ -3)? |

```python
for layer in layers:
    layer.out.retain_grad()          # Tool 2 needs gradients of non-leaf tensors
loss.backward()
...
ratio = ((lr * param.grad).std() / param.data.std()).log10().item()   # Tool 4, every step
```

`retain_grad()` is needed because `layer.out` is an intermediate tensor. Autograd frees intermediate gradients by default and keeps them only for leaves.

---

## Part 6 — What the diagnostics showed

The experiment plan changes **one knob at a time** for 1000 steps with seed 42: weight scale, BatchNorm on/off, learning rate, BN details, depth. The full logs are in [3 deep nn runs.md](../../Month%204/3%20deep%20nn%20runs.md).

### 6.1 Part A: init without BatchNorm

| Run | Init | Initial loss | Train / dev | Saturation | Tool 2 grad std, max/min |
|---|---|---:|---|---|---|
| A1 | std 1 | 19.26 | 3.98 / 4.57 | 90–93 % | 11×, grows toward the input |
| A2 | ×0.1 | 6.71 | not logged | <1 % | 6×, shrinks toward the input |
| A3 | 1/√fan_in | 3.74 | 2.244 / 2.563 | 1–4 % | 1.19× |
| A4 | ×5/3 | 4.17 | 2.206 / 2.565 | 14–21 % | 1.17× |
| A5 | ×3 | 5.66 | not logged | 51–55 % | 1.57×, grows toward the input |
| A6 | ×5/3, last layer ×0.1 | 3.85 | **2.200 / 2.550** | 13–20 % | 1.17× |

- **A1 is broken.** With fan_in 100 and std-1 weights, each pre-activation has std ≈ 10, so 90 % of every layer sits at ±1. The std of about 0.98 looks "stable", but for tanh 1.0 is the ceiling, so it means saturation. Read the std **together with** the saturation %.
- **A3, A4 and A6 are the good group.** Activation std is flat across layers (0.56 for A3, 0.74–0.76 for A4/A6), and gradient std is flat within 1.2×. Their dev losses differ by 0.015, which is noise.
- **The init scale moves saturation monotonically:** gain 1 → 5/3 → 3 gives 1–4 % → 14–21 % → 51–55 %.

### 6.2 Part B: init with BatchNorm

| Run | Init | Initial loss | Train / dev | Tool 1 std / sat | Step size, log10(lr × ratio) |
|---|---|---:|---|---|---|
| B1 | std 1 | 3.63 | 2.577 / 2.810 | 0.63 / 2.5 % | about -4.0 |
| B2 | ×0.1 | 3.63 | 2.288 / 2.594 | 0.64 / 2–3 % | about -2.2 |
| B3 | 1/√fan_in | 3.63 | 2.287 / 2.598 | 0.64 / 2–3 % | about -2.2 |
| B4 | ×5/3 | 3.63 | 2.293 / 2.630 | 0.64 / 2–3 % | about -2.5 |
| B5 | B3, last `bngain` ×0.1 | 3.29 | 2.311 / 2.634 | 0.64 / 2–3 % | about -2.2 |

- **BN locks the forward pass.** Every run shows std ≈ 0.64 and 2–3 % saturation, even B1 with 10× too big weights. That is BN's fingerprint: tanh of a standard normal has std 0.628 and 3.6 % of it beyond |0.97|.
- **BN locks the initial loss** at 3.6346 for B1–B4, because the last BN normalizes the logits to std 1. The only knob for starting confidence is then the last `bngain` (B5: 3.289).
- **With BN, weight scale becomes a hidden learning rate.** Multiply `W` by `k`: BN cancels it in the forward pass, so `W.grad` shrinks by `k` while `W` grows by `k`, and the relative update falls by `k²`. B1's forward pass looks perfect, but each step changes its weights by about 1/10,000, so it has the worst loss of Part B.
- **The 5/3 gain has nothing left to do under BN.** It exists to undo tanh's squashing, which BN already does. B4 only gets a lower effective lr.

### 6.3 Part C: learning rate (B3 as base)

| Run | lr | Train / dev | Step size |
|---|---:|---|---|
| C1 | 0.001 | 3.234 / 3.321 | about -3.7 |
| C2 | 0.01 | 2.697 / 2.867 | about -2.8 |
| C3 | 0.1 | 2.287 / 2.598 | about -2.2 |
| C4 | 1.0 | 2.374 / 2.771 | about -1.8 |

- Too low (C1): the tools still look like init and the dev loss is barely below a uniform guess.
- Too high (C4): worse and noisier, `bngain`/`bnbias` drift, and saturation in the first tanh layers doubles. It does not diverge because with BN the weights grow under big steps, which shrinks their relative updates again (the `k²` rule).
- The -3 target is for long runs. In 1000 steps, -2.2 (C3) won.
- A Tool 3 ratio means nothing without the lr. C1 has the largest ratio and learns the least.

### 6.4 Part D: BatchNorm details

- **D1, BN in only some layers:** the layers without BN behave like A3 (std shrinks 0.63 → 0.55 → 0.53), the first BN snaps it back to 0.65. Same dev loss as B3 (2.597 vs 2.598). With a good init and 5 layers, BN adds nothing to the loss. It is insurance against a bad init (A1 4.57 vs B1 2.81) and against depth.
- **D2, momentum 0.1 vs 0.001:** Tools 1–3 are identical digit for digit, because training never reads the running stats. All three losses changed (dev 2.598 → 2.539), because `get_loss` evaluates with the running stats. Momentum is purely an evaluation knob.
- **D3, batch size 4 / 32 / 256:** batch 4 shows **0 % saturation**, which is arithmetic, not health: a batch-normalized value among 4 samples can never exceed `(n−1)/√n = 1.5`, and `tanh(1.5) = 0.905 < 0.97`. Tool 2 values scale with 1/batch size (the loss is a mean), so they are only comparable at equal batch size. Batch 256 won (dev 2.402), but it saw 8× more examples in the same 1000 steps.

### 6.5 Part E: depth (BN, 5/3 gain)

| Tanh layers | Params | Train / dev | Tool 2, first ÷ last tanh |
|---:|---:|---|---:|
| 4 | 36,581 | 2.266 / 2.564 | 1.39× |
| 6 | 56,981 | 2.241 / 2.541 | 1.50× |
| 11 | 107,981 | 2.253 / 2.536 | 1.47× |

With BN, depth breaks neither pass: 0.64 std in every layer, and the gradient growth factor does not compound with depth. Three times the parameters barely change the loss: at 1000 steps the model is limited by training time, not by size. B4 (the same setup with 5 tanh layers) got dev 2.630, so the seed alone can move dev loss by up to about 0.09. Every smaller difference above is too small to call.

### 6.6 The decision tree

All of Part 6 condensed into what to check and what to change:

![Deep NN diagnostics decision tree](../Month%204/Inferences%20decision%20tree.png)

Three rules behind it:

1. **Init scale decides saturation**, unless BN is present. Then BN fixes the activations and the init scale only changes the step size.
2. **lr × Tool 3 ratio is the real step size.** Aim near -3 in long runs, a little higher in short ones.
3. **Differences under about 0.09 dev loss are seed noise** in these 1000-step runs.

### 6.7 The final run

With everything above applied (`[C]` included in `params`, `(5/3)/√fan_in`, last `bngain × 0.1`, BN momentum 0.1, 200k steps, lr 0.1 then 0.01):

| Tool | Recorded at the end of training |
|---|---|
| 1 | std 0.725–0.754 in all six tanh layers, saturation 14.19–17.72 % |
| 2 | grad std 0.00333–0.00375, flat across layers |
| 3 | grad/param ratio 0.0182–0.0232, flat across layers |
| Loss | **train 1.7748, dev 2.2350, test 2.2708** |

Samples: `ayusufa, tia, aarian, hanvitha, illa, yna, otman, amonn, easachana, immer`.

![Update ratio over the final run](../Month%204/Part%20FinalRun%20Tool%204.png)

How to read Tool 4: every weight matrix sits between about -2.2 and -3.0 for the first 100k steps, and the lr drop from 0.1 to 0.01 shows as a clean downward step of exactly 1 at step 100,000. The last layer (`[100, 27]`, grey) updates fastest relative to its size, and the embedding table (`[27, 10]`, blue) slowest.

> **Rule to remember:** one scalar loss cannot tell you which layer is sick. Activation std plus saturation, gradient std per layer, and the update ratio over time can.

---
## Part 7 — Backprop by hand through cross-entropy, BatchNorm and the embedding

Sessions 5–7 remove `loss.backward()` from the picture: every gradient of the BatchNorm MLP is written by hand and compared with autograd, one node at a time.

### 7.1 Expand the forward pass into elementary operations

The model is the Part 4 MLP (`n_hidden = 64`, batch 32, `emb_size = 10`). Each line is one operation whose local derivative is easy:

```python
embed = C[xdata]                                          # [32, 3, 10]
embedcat = embed.view(-1, block_size*emb_size)            # [32, 30]
l1 = embedcat @ W1 + b1                                   # [32, 64]
batch_mean = l1.mean(dim=0, keepdim=True)                 # [1, 64]
batch_diff = l1 - batch_mean                              # [32, 64]
batch_diff_sq = batch_diff ** 2                           # [32, 64]
batch_var = 1/(n-1) * batch_diff_sq.sum(dim=0, keepdim=True)   # [1, 64]
batch_std_inv = (batch_var + epsilon) ** -0.5             # [1, 64]
centered_l1 = l1 - batch_mean                             # [32, 64]
l1_norm = centered_l1 * batch_std_inv                     # [32, 64]
h1_preact = bngain * l1_norm + bnbias                     # [32, 64]
h1 = h1_preact.tanh()                                     # [32, 64]
logits = h1 @ W2 + b2                                     # [32, 27]
logits_max = logits.max(dim=1, keepdim=True).values       # [32, 1]
logits_reduced = logits - logits_max                      # [32, 27]
logits_exp = logits_reduced.exp()                         # [32, 27]
logits_exp_sum = logits_exp.sum(dim=1, keepdim=True)      # [32, 1]
logits_exp_sum_inv = logits_exp_sum**-1                   # [32, 1]
probs = logits_exp * logits_exp_sum_inv                   # [32, 27]
onehot_probs = probs[torch.arange(0, probs.shape[0]), ydata]   # [32]
log_probs = onehot_probs.log()                            # [32]
loss = -log_probs.mean()                                  # scalar
```

The cross-entropy was first broken into these steps on random logits (`[100, 20]`) and checked to equal `nn.CrossEntropyLoss` before it was used in the model. The max subtraction is for numerical stability: `exp` of a large logit overflows, and subtracting the row max leaves the softmax unchanged.

### 7.2 The three rules that do all the work

Every backward line below is one of these patterns:

| Forward pattern | Backward rule | Why |
|---|---|---|
| A broadcast (`[1, 64]` used against `[32, 64]`, or `[32, 1]` against `[32, 27]`) | **Sum** the gradient over the broadcast axis, with `keepdim=True` | The one value was used 32 (or 27) times. Each use contributes, and the contributions add. |
| A reduction (`sum` or `mean` over an axis) | **Broadcast** the gradient back over that axis (times `1/B` for a mean) | Each input contributed equally to the reduced value. |
| A matmul `Y = X @ W` | `dX = dY @ Wᵀ`, `dW = Xᵀ @ dY` | The only arrangement whose shapes match. Shape is half the derivation. |

Broadcast and reduction are each other's backward. That is the whole reason `keepdim=True` appears so often: it keeps the shapes aligned for both directions.

### 7.3 The backward pass, as written

```python
d_log_probs = -torch.ones_like(log_probs)/len(log_probs)        # d(-mean)/dx = -1/B
d_onehot_probs = onehot_probs ** -1 * d_log_probs                # d log(x) = 1/x
d_probs = torch.zeros_like(probs)
d_probs[torch.arange(0, probs.shape[0]), ydata] = d_onehot_probs # only the picked entries
d_logits_exp_sum_inv = (logits_exp * d_probs).sum(dim=1, keepdim=True)   # broadcast → sum
d_logits_exp = d_probs * logits_exp_sum_inv                              # first path
d_logits_exp_sum = -1*logits_exp_sum**-2 * d_logits_exp_sum_inv          # d(1/x) = -1/x²
d_logits_exp += torch.ones_like(logits_exp_sum) * d_logits_exp_sum       # second path (sum → broadcast)
d_logits_reduced = logits_exp * d_logits_exp                             # d exp(x) = exp(x)
d_logits = d_logits_reduced.clone()          # don't just assign it, CLONE IT
d_logits_max = -d_logits_reduced.sum(dim=1, keepdim=True)
d_logits += (logits == logits_max).float() * d_logits_max                # max routes to the argmax
d_b2 = d_logits.sum(dim=0, keepdim=True)
d_W2 = h1.T @ d_logits
d_h1 = d_logits @ W2.T
d_h1_preact = (1-h1**2) * d_h1                                           # tanh' from the OUTPUT
d_bnbias = d_h1_preact.sum(dim=0, keepdim=True)
d_bngain = (l1_norm * d_h1_preact).sum(dim=0, keepdim=True)
d_l1_norm = d_h1_preact * bngain
d_batch_std_inv = (centered_l1 * d_l1_norm).sum(dim=0, keepdim=True)
d_centered_l1 = d_l1_norm * batch_std_inv
d_batch_mean = -1 * d_centered_l1.sum(dim=0, keepdim=True)
d_l1 = d_centered_l1.clone()
d_batch_var = -0.5 * (batch_var + epsilon) ** -1.5 * d_batch_std_inv
d_batch_diff_sq = (1/(n-1)) * torch.ones_like(batch_diff_sq) * d_batch_var
d_batch_diff = 2 * batch_diff * d_batch_diff_sq
d_batch_mean += -1 * d_batch_diff.sum(dim=0, keepdim=True)
d_l1 += d_batch_diff.clone()
d_l1 += torch.ones_like(l1)/l1.shape[0] * d_batch_mean                    # mean → broadcast × 1/B
d_b1 = d_l1.sum(dim=0, keepdim=True)
d_W1 = embedcat.T @ d_l1
d_embedcat = d_l1 @ W1.T
d_embed = d_embedcat.view(-1, block_size, emb_size)                       # undo the view
d_C = torch.zeros_like(C)
for i in range(xdata.shape[0]):
    for j in range(xdata.shape[1]):
        d_C[xdata[i,j]] += d_embed[i,j]                                   # scatter-ADD
```

Points worth saying out loud:

- **Nodes with two consumers get two contributions.** `logits_exp` feeds both `probs` and `logits_exp_sum`, so `d_logits_exp` is assigned once and then `+=` the second path. `l1` feeds `batch_mean`, `batch_diff` and `centered_l1` (three paths). `batch_mean` feeds `batch_diff` and `centered_l1` (two paths).
- **Why `clone()`.** `d_logits = d_logits_reduced` would make both names point to the same tensor, and the following `d_logits += ...` would silently change `d_logits_reduced` too. The comment in the file records this.
- **The max path.** `logits_max` is subtracted from every entry of its row, so its gradient is minus the row sum, routed back only to the position that was the max. In exact arithmetic this gradient is 0, because shifting a row by a constant does not change the softmax. Writing it out anyway keeps the expanded graph exact.
- **Tanh from its output.** `1 - h1**2` reuses the forward result, so no second `tanh` is needed.
- **Embedding gradients accumulate.** The same character ID appears many times in a batch (and several times in one context, e.g. `...`). Each occurrence used the same row of `C`, so each occurrence's gradient is **added** into that row. Assignment (`=`) would keep only the last occurrence.

### 7.4 Every intermediate matches autograd

`retain_grad()` is called on every intermediate, `loss.backward()` runs once, and a `compare` helper prints exact equality, `allclose` and the max difference for each node. The recorded run (loss 3.3032627):

| Node group | Exact | `allclose` | Max diff |
|---|---|---|---|
| `log_probs` … `logits` (cross-entropy, 9 nodes) | True | True | 0.0000000 |
| `b2`, `W2`, `h1`, `h1_preact` | True | True | 0.0000000 |
| `bnbias`, `bngain`, `l1_norm`, `batch_std_inv`, `centered_l1`, `batch_diff_sq`, `batch_diff`, `batch_mean`, `l1` | True | True | 0.0000000 |
| `b1`, `W1`, `embedcat`, `embed`, `C` | True | True | 0.0000000 |

Comparing **every** intermediate, not only the parameter gradients, is what makes a bug locatable: the first node that disagrees is where the mistake is.

> **Rule to remember:** a backward pass is (incoming gradient) × (local derivative), then shape restoration: sum what was broadcast, broadcast what was summed, and add the gradients of every consumer of a node.

---

## Part 8 — Training with manual gradients

The same forward and the same backward lines run inside `with torch.no_grad():` for 200,000 steps. No autograd graph is built at all. The update uses the hand-made gradients directly:

```python
grads = [d_C, d_W1, d_b1, d_W2, d_b2, d_bngain, d_bnbias]
for param, grad in zip(params, grads):
    param += -lr * grad
```

The running statistic in this script tracks the **inverse** std (`batch_std_inv`), so the evaluation path multiplies by it instead of dividing:

```python
running_mean = (1-momentum) * running_mean + momentum * batch_mean
running_std  = (1-momentum) * running_std  + momentum * batch_std_inv
...
l1_norm = (l1 - running_mean) * running_std        # in get_loss and in sampling
```

Result: **train 2.0497, dev 2.3733, test 2.3974**, and the samples

```text
el, anickiniah, huzuenid, rlisswreliana, mythaellen, lim, nikaleigh, lman, polani, lhia
```

The model learned name-like text with no `loss.backward()` anywhere in the training loop. Each step costs one forward and one hand-written backward, the same two passes autograd would run.

---

## Part 9 — The WaveNet-style hierarchy

### 9.1 Why a hierarchy

A flat MLP with context 8 concatenates all 8 embeddings and mixes them in **one** linear layer. Everything is squashed together in a single step. The hierarchy instead combines neighbours in pairs, then pairs of pairs, and so on, so the context is fused gradually:

```text
level 1:  (0,1) (2,3) (4,5) (6,7)      receptive field 2
level 2:  (01,23)     (45,67)          receptive field 4
level 3:  (0123,4567)                  receptive field 8 = block_size
```

`log₂ 8 = 3` levels. Position 0 can influence the final representation only through this fixed tree.

### 9.2 The dataset fix for context 8

With `block_size = 8`, the old way of building windows (one leading `.`) produces no window at all for a name shorter than 8 characters: `".emma."` has length 6, so `range(len(word) - block_size)` is empty. The daily log records the symptom: training loss raced toward 0 while dev and test stayed bad. The fix pads every name with `block_size` dots:

```python
word = ([eow]*block_size) + list(word) + [eow]
for i in range(len(word)-block_size):
    tx = word[i:i+block_size]
    ty = word[i+block_size]
```

Now every name gives `len(name) + 1` windows, starting from the all-`.` context, the same context the generator starts from.

### 9.3 The new layers

```python
class Embedding:
    def __call__(self, x):
        self.out = self.C[x]                     # [B, T] → [B, T, C]
        return self.out

class FlattenConsecutive:
    def __call__(self, x):
        if self.n != None:
            B, T, C = x.shape
            self.out = x.view(B, T//self.n, C * self.n)   # merge n neighbours into channels
            if self.out.shape[1] == 1:
                self.out = torch.squeeze(self.out, dim=1)  # time axis gone at the last level
        else:
            self.out = x.view(x.shape[0], -1)             # flat MLP: everything at once
        return self.out
```

`BatchNorm1D` learns to handle rank-3 input:

```python
if x.dim() == 2:   dim = 0
elif x.dim() == 3: dim = (0,1)        # batch AND time share one set of stats per channel
```

`Linear` is just `x @ w`, which acts on the last axis only. So one `[2C, n_hidden]` weight is applied to **every** pair at a level. The positions share weights, like a convolution with kernel 2 and stride 2. That works because every pair has the same layout (left, right) and the rule for combining two neighbours should not depend on where in the name they are.

The hierarchical model:

```python
model = Sequential([
    Embedding(nchars, emb_size),
    FlattenConsecutive(2), Linear(2*emb_size, n_hidden, bias=False), BatchNorm1D(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(2*n_hidden, n_hidden, bias=False), BatchNorm1D(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(2*n_hidden, n_hidden, bias=False), BatchNorm1D(n_hidden), Tanh(),
    Linear(n_hidden, nchars)
])
```

### 9.4 Shape ledger (`emb_size = 10`, `n_hidden = 100`)

| Step | Shape |
|---|---|
| Input IDs | `[B, 8]` |
| Embedding | `[B, 8, 10]` |
| FlattenConsecutive(2) → Linear → BN → Tanh | `[B, 4, 20]` → `[B, 4, 100]` |
| FlattenConsecutive(2) → Linear → BN → Tanh | `[B, 2, 200]` → `[B, 2, 100]` |
| FlattenConsecutive(2) (squeezes T=1) → Linear → BN → Tanh | `[B, 200]` → `[B, 100]` |
| Final Linear | `[B, 27]` |

Axis 1 is time at every level. It shrinks 8 → 4 → 2 → 1 as it is folded into the channel axis.

Parameter count: `C` 270, Linear 20×100 = 2,000, two Linear 200×100 = 40,000, three BN × 200 = 600, final 100×27 + 27 = 2,727, total **45,597**. The flat model: 270 + 80×100 + 200 + 2,727 = **11,197**.

### 9.5 Results

| Model | Params | Train / Dev / Test | Samples |
|---|---:|---|---|
| Flat, context 8 | 11,197 | 1.9706 / 2.2834 / 2.3076 | anueda, viva, marian, danis, naysia, alesa, joshlen, lenna, calone, jamil |
| Hierarchical, emb 10, hidden 100 | 45,597 | 1.8152 / **2.2424** / 2.2839 | anugel, vive, marian, danissa, mika, alessa, mahleigh, sepiah, aden, dazi |
| Hierarchical, emb 27, hidden 200 | 178,156 | 1.6860 / 2.2603 / 2.3077 | anuger, viva, marian, daniella, silayah, aremah, lanae, epica, nasiyah, makynzi |

The hierarchy beat the flat model at context 8 (dev 2.2424 vs 2.2834). The bigger hierarchy fit the training set far better (1.686) but did not improve dev: it started to overfit.

### 9.6 What the hierarchy still cannot do

- **The grouping is fixed.** Only `(0,1)`, `(2,3)`, … are combined. Position 0 can reach position 5 only at the last level, through the tree.
- **The weights are content-independent.** The same `w` mixes the pair whatever the characters are.
- **There is no selective routing.** The model cannot decide that, for this character, the one three steps back matters most.

That limitation is what attention removes (Part 11 onward): it computes the mixing weights from the content of the tokens themselves.

---

## Part 10 — The TinyShakespeare pipeline and the bigram baseline

Session 10 builds the data → loss → train → evaluate → generate loop on a new dataset with the simplest possible model. Later, when attention is added, any new bug can only be in the attention code.

```text
text → CharTokenizer.encode → 1-D long tensor → contiguous 90/10 split
     → get_batch → x [B,T], y [B,T]
     → model → logits [B,T,V]
     → reshape to [B*T,V] and [B*T] → cross_entropy → backward → Adam step
```

### 10.1 Tokenizer

```python
self.chars = sorted(chars)                       # deterministic IDs for the same text
for idx, c in enumerate(self.chars):
    self.itos[idx] = c
    self.stoi[c] = idx
```

- One token is one character, including capitals, spaces and newlines. The file is one continuous stream, with no end-of-name token.
- `sorted` matters: a Python `set` has no stable order, so unsorted IDs could differ between runs and break saved models.
- An unknown character raises `ValueError`, or maps to `<UNK>` with `handle_unknown=True`.
- TinyShakespeare gives `V = 65`, so a uniform guess costs `ln 65 ≈ 4.17`.

### 10.2 Split and batches

```python
idx = int(len(encoded_data) * train_fraction)          # 0.9
train, test = encoded_data[:idx], encoded_data[idx:]

idxes = torch.randint(low=0, high=len(data)-block_size, size=(batch_size,))
tx = data[idx: idx+block_size]
ty = data[idx+1: idx+block_size+1]                     # y is x shifted by one
```

- The split is **contiguous**: the first 90 % trains, the last 10 % validates. Random windows inside each region are fine. Assigning overlapping windows to train or validation at random would leak almost-identical text into validation.
- `randint` excludes `high`, so the largest start is `len - T - 1`, and `y`'s slice ends exactly at the end of the data.
- One row of `T` positions is **`T` prediction tasks**: `x[t] → y[t]` for every `t`.

### 10.3 Model and loss

```python
class BigramLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)   # row c = next-char logits for c
    def forward(self, idx):
        return self.embedding(idx)                              # [B,T] → [B,T,V]

loss = loss_fn(logits.view(-1, logits.shape[-1]), iy.view(-1))  # [B*T, V] vs [B*T]
```

`CrossEntropyLoss` wants the class axis last in a 2-D input, so `B` and `T` are merged and `V` stays separate. With `B = 32`, `T = 8` that is 256 independent predictions per step. Even with `T = 8`, each prediction sees **one** character: the positions are computed in parallel but never look at each other.

### 10.4 Training and evaluation

Settings: seed 1337, batch 32, `T = 8`, Adam lr 1e-2, 2000 steps, evaluation every 200 steps with `estimate_loss` averaging 20 fresh batches under `no_grad` (a single batch is too noisy).

```python
@torch.no_grad()
def estimate_loss(model, data, batch_size, block_size, eval_batches, loss_fn):
    model.eval()
    losses = torch.zeros(eval_batches)
    for k in range(eval_batches):
        ix, iy = get_batch(data, batch_size, block_size)
        losses[k] = loss_fn(model(ix).view(-1, V), iy.view(-1))
    model.train()
    return losses.mean().item()
```

The whole-stream check at the end runs the model over every token: `loss_fn(model(train[:-1]), train[1:])`. Result: **train 2.4637, test 2.4916**, down from about 4.17. Train and validation are close because a `V × V` table is too small to overfit.

### 10.5 Generation

```python
for _ in range(max_new_tokens):
    last_row_logits = self(idx_input[:,-1])                 # bigram: only the last token matters
    probs = nn.Softmax(dim=1)(last_row_logits)
    nidx = torch.multinomial(probs, num_samples=1, replacement=True)
    idx_input = torch.cat((idx_input, nidx), dim=1)
```

| | 300-character sample from ID 0 |
|---|---|
| Before training | `\nSKIcLT;AcELMoTbvZv C?nq-QE33:CJqkOKH-q;:la!oiywkHj...` |
| After training | `Thand, sowht ClanBy-r har / KINRD 'swind / We, Palion, s w pro y ben dis ounerrofrssple tim; ...` |

After training you see speaker-label-like capitals, line breaks, common pairs (`th`, `ou`, `er`) and word-sized chunks, but no real words, because each character depends only on the one before it.

Generation is sequential even though training is parallel: the next input does not exist until the current one has been sampled.

> **Rule to remember:** check each piece alone before combining: tokenizer round-trip, the one-step shift, shapes, first loss ≈ `ln V`, then training.

---
## Part 11 — Self-attention on one sentence (Raschka walkthrough)

### 11.1 The three roles

The same embedding is projected three ways:

| Role | Computed as | What it is for |
|---|---|---|
| Query `q` | `x @ Wq` | what this position is looking for |
| Key `k` | `x @ Wk` | what this position advertises, so it can be found |
| Value `v` | `x @ Wv` | the payload this position hands over when it is selected |

Example: in "The trophy didn't fit in the suitcase because **it** was too big", the query of "it" can learn to match keys of singular, non-human nouns that appeared earlier. If it matches "trophy", what flows into "it" is "trophy"'s **value**. The key decides *whether* a position is picked. The value decides *what* is carried over. That is the intuition. A random-weight head does not do it, and training is what makes it happen.

The pipeline is always **score → normalize → mix**:

1. A query-key dot product is one scalar per pair: relevance with no content. It is unbounded and can be negative, so it cannot be a mixing weight directly.
2. Softmax over the key axis turns each row into non-negative weights that sum to 1.
3. Those weights average the value vectors. The output lives in value space.

### 11.2 Why not use `x` for all three

If `q = k = v = x`:

- The score matrix is symmetric (`x_i · x_j = x_j · x_i`), so "i attends to j" always equals "j attends to i". Directional relations (a verb looking for its subject) cannot be expressed.
- The self-score `|x_i|²` tends to dominate each row, so every token mostly attends to itself.

With projections, `q_i · k_j = x_i Wq Wkᵀ x_jᵀ`, and `Wq Wkᵀ` is generally not symmetric.

### 11.3 The walkthrough

Sentence: "Life is short, eat dessert first". Sorted vocabulary `Life=0, dessert=1, eat=2, first=3, is=4, short=5`, so the encoded sentence is `[0, 4, 5, 2, 1, 3]`.

```python
torch.manual_seed(123)
embed_layer = nn.Embedding(len(encoded), 16)
embed = embed_layer(encoded).detach()                 # [6, 16]

torch.manual_seed(123)
d, dk, dq, dv = 16, 24, 24, 28
W_query = torch.rand((dq, d)); W_key = torch.rand((dk, d)); W_value = torch.rand((dv, d))

query = embed @ W_query.T                             # [6, 24]
key   = embed @ W_key.T                               # [6, 24]
value = embed @ W_value.T                             # [6, 28]
omega = query @ key.T                                 # [6, 6]  scores
attention_weights = torch.softmax(omega / dk**0.5, dim=1)
context_vector = attention_weights @ value            # [6, 28]
```

| Tensor | Shape | Meaning |
|---|---|---|
| `embed` | `[6, 16]` | one vector per token, no information about other tokens yet |
| `query`, `key` | `[6, 24]` | the two matching roles. `dq == dk` is required for the dot product. |
| `value` | `[6, 28]` | the payload. `dv` can differ because values never enter a dot product. |
| `omega` | `[6, 6]` | `omega[i, j] = query[i] · key[j]`. It is `[T, T]` (6 tokens), not `[d, d]`. |
| weights | `[6, 6]` | each row sums to 1 over the key axis |
| context | `[6, 28]` | `context[i] = Σ_j w[i,j] · value[j]` |

Reproduced numbers: `omega[1] = [8.5808, -7.6597, 3.2558, 1.0395, 11.1466, -0.4800]`, `omega_24 = query[1] · key[4] = 11.1466`, and the weights of row 1 ("is") are `[0.2912, 0.0106, 0.0982, 0.0625, 0.4917, 0.0458]`. The self-weight of "is" is only 0.0106, which shows the projections already break the self-match even with random weights.

**Convention rewrite.** The article writes column vectors, `q = W_q @ x` with `W_q: [d_q, d]`, which is `embed @ W_query.T` in code. The row convention is `q = x @ Wq` with `Wq: [C, D]`, so `Wq = W_query.T`. The rest of the month keeps the article's `[out, in]` storage, which is also `nn.Linear.weight`'s layout, and projects with `x @ W.T`.

This walkthrough has no causal mask: the `[6, 6]` matrix is full, so token 1 also attends to tokens 2–5. That is encoder-style attention. Causal attention masks `j > i` before the softmax (Part 13).

---

## Part 12 — Why scores are divided by `sqrt(D)`

### 12.1 The derivation

If `q_x` and `k_x` are independent, with mean 0 and variance 1:

$$\mathrm{Var}(q_x k_x) = E[q_x^2]\,E[k_x^2] - (E[q_x]E[k_x])^2 = 1$$

$$\mathrm{Var}(q\cdot k) = \sum_{x=1}^{D}\mathrm{Var}(q_x k_x) = D \quad\Rightarrow\quad \mathrm{std}(q\cdot k) = \sqrt D$$

Each product has variance 1, but the dot product sums `D` of them. Dividing by `√D` brings the variance back to 1. It is the same "variances add" argument as fan-in scaling in Part 2.

### 12.2 Measured

```python
torch.manual_seed(10)
Q = torch.randn(10000,20); K = torch.randn(10000,20)
QK = Q * K
QK.var()                       # per-element product
QK.sum(dim=1).var()            # dot product
(QK/20**0.5).sum(dim=1).var()  # scaled dot product
```

| Quantity | Expected | Measured |
|---|---:|---:|
| `Q.var()`, `K.var()` | 1 | 1.0008, 1.0030 |
| `(Q*K).var()` | 1 | 1.0027 |
| `(Q*K).sum(-1).var()` | `D = 20` | **20.07** |
| `((Q*K)/√20).sum(-1).var()` | 1 | **1.0035** |

### 12.3 Why the variance matters: softmax saturation

One row of 10 scores, `a = torch.randn(1, 10)` with seed 10:

| Scores | Max probability | Other entries |
|---|---:|---|
| `a` | 0.5175 | spread from 0.02 to 0.19 |
| `a * 10` | **0.99995** | about 1e-10 to 1e-13 |
| `a * 10 / (a*10).std()` | 0.509 | back to nearly the original |

Large scores make softmax nearly one-hot. Its Jacobian is `∂p_i/∂s_j = p_i(δ_ij − p_j)`, and every entry is near 0 when `p` is one-hot, so almost no gradient reaches `Wq` and `Wk`. That is the Part 2 saturation story again, now in a softmax.

The divisor must match the true std of the scores. `/√D` is exact only when `q` and `k` start with unit-variance, independent components. That is an initialization job: weight std about `1/√C`. The Raschka run with `torch.rand` weights shows what happens otherwise: `query.var()` is 3.4, `key.var()` 3.7, and the scaled scores still have variance 137. With `torch.randn` weights the raw scores were about ±100 and one softmax row came out as `[0.074, 0.924, 3.6e-18, 1.4e-3, 6.3e-18, 2.2e-8]`.

> **Rule to remember:** divide by `√(dimension the dot product sums over)`. Per head, that is `D = C // H`, not `C`.

---

## Part 13 — Causal attention with explicit loops

### 13.1 A three-token example by hand

`B = 1`, `T = 3`, `D = 2`, `Wq = Wk = Wv = I`, so `q = k = v = x`:

```text
x0 = [1, 0]    x1 = [0, 1]    x2 = [1, 1]
```

The causal rule: position `i` may only look at keys `j ≤ i`. In loop form that is `range(i + 1)`, so the future is never scored at all.

```python
for i in range(T):
    scores = [q[i]*k[j] for j in range(i+1)]                 # products, before the sum
    stacked_scores_sum = torch.stack(scores, dim=0).sum(dim=-1)
    scaled_scores = stacked_scores_sum / (D ** 0.5)
    weights = torch.softmax(scaled_scores, dim=0)            # dim 0 = the allowed keys
    out = torch.stack([weights[j] * v[j] for j in range(i+1)], dim=0).sum(dim=0)
```

| `i` | Allowed keys | Dot products | Scaled | Weights | Output |
|---:|---|---|---|---|---|
| 0 | 0 | `[1]` | `[0.7071]` | `[1]` | `[1, 0]` |
| 1 | 0, 1 | `[0, 1]` | `[0, 0.7071]` | `[0.3302, 0.6698]` | `[0.3302, 0.6698]` |
| 2 | 0, 1, 2 | `[1, 1, 2]` | `[0.7071, 0.7071, 1.4142]` | `[0.2483, 0.2483, 0.5035]` | `[0.7517, 0.7517]` |

Row 2 by hand: `exp([0.7071, 0.7071, 1.4142]) = [2.028, 2.028, 4.113]`, sum 8.169, weights `[0.2483, 0.2483, 0.5035]`, output `0.2483·[1,0] + 0.2483·[0,1] + 0.5035·[1,1] = [0.7517, 0.7517]`.

- Token 0 has nothing earlier to look at, so it copies its own value.
- Token 2 matches itself best (score 2 against 1 and 1), so it gets the largest weight.
- Each output is a mix of earlier values only. That is what causal attention guarantees.

### 13.2 `loop_attention`

Shapes: `x [B, T, D]`, `Wq/Wk [dq, D]`, `Wv [dv, D]`. It returns `(out [B, T, dv], weights [B, T, T])`.

| Stage | Loops | What happens |
|---|---|---|
| Project | `b, i, j, k` | `Q[b,i,j] += x[b,i,k] * Wq.T[k,j]`, likewise `K`, `V`, each asserted against `x @ W.T` |
| Score | `b, i, j in range(i+1)` | `scores[b,i,j] = (Q[b,i] * K[b,j]).sum() / dk ** 0.5`; everything above the diagonal stays `nan` |
| Softmax | `b, i` | `row = scores[b,i,:i+1]`, `exp(row - row.max())`, divided by its sum, written into `weights[b,i,:i+1]` |
| Aggregate | `b, i, j in range(i+1)` | `acc = acc + weights[b,i,j] * V[b,j]`, then `out[b,i] = acc` |

```python
weights = torch.zeros_like(scores)
for b in range(B):
    for i in range(T):
        row = scores[b, i, :i+1]               # permitted scores only
        e = torch.exp(row - row.max())         # stable softmax
        e = e/e.sum()
        for j in range(e.shape[0]):
            weights[b,i,j] = e[j]              # above the diagonal stays exactly 0
```

The three loops have meanings worth remembering:

| Loop | Axis | One iteration means |
|---|---|---|
| `i` | query rows, rows of `weights` and `out` | which position is asking |
| `j` | key rows, columns of the scores, rows of `V` | which position is being looked at |
| `x` (inside the dot product) | the `dk` axis | one feature of the `q · k` sum |

### 13.3 Tests of the invariants

[8 session11_loopattentiontest.py](../../Month%204/8%20session11_loopattentiontest.py), float64, five seeds, with all sizes different (`B, T, D, dq, dv = 2, 5, 6, 4, 3`) so an axis mix-up raises instead of passing silently:

| Test | Invariant |
|---|---|
| `test_diff_shapes` | `out [B, T, dv]`, `weights [B, T, T]` for four shape sets |
| `test_attention_row_sum_is_1` | every weights row sums to 1 |
| `test_weights_is_lower_triangular` | `triu(weights, 1)` is exactly 0 |
| `test_future_token_wont_affect_past_tokens` | replacing every position `≥ i` leaves `out[:, :i]` and `weights[:, :i]` unchanged, and the later ones do change |
| `test_wq0_same_prob` | `Wq = 0` makes every score 0, so row `i` is uniform `1/(i+1)` |
| `test_single_token_same_as_v` | with `T = 1`, `out = x @ Wv.T` |
| `test_non_blowup_for_higher_wq` | `Wq × 1e4` stays finite (the max-subtraction works) |
| `test_grad` | `out.sum().backward()` gives finite, non-zero grads for `Wq`, `Wk`, `Wv` |
| `test_float64_preserved_and_precise` | float64 in, float64 out; the float32 run differs by between 1e-12 and 1e-4 |
| `test_part5_hand_example` | the hand table above, from values computed by hand rather than by the code |

### 13.4 Cost in sequence length

| Part | Cost |
|---|---|
| Scores | `B · T(T+1)/2` dot products of length `D`: `O(B·T²·D)` |
| Aggregation | `O(B·T²·dv)` |
| Projections | `O(B·T·C·D)`, linear in `T` |
| Stored weights | `B·T·T` numbers: `O(B·T²)` |

Doubling `T` quadruples both the score work and the weight memory.

---

## Part 14 — Vectorized attention, parity tests and tests with teeth

### 14.1 The same math as matmuls

```python
Q = x @ Wq.T                                         # [B, T, dq]
K = x @ Wk.T                                         # [B, T, dk]
V = x @ Wv.T                                         # [B, T, dv]
scores = Q @ K.transpose(1,2) / dk ** 0.5            # [B, T, T]
causal_mask = torch.tril(torch.ones(T, T)) == 1.0    # [T, T], True = allowed, broadcasts over B
masked_scores = scores.masked_fill(~ causal_mask, float("-inf"))
weights = torch.softmax(masked_scores, dim=2)        # over the key axis
out = weights @ V                                    # [B, T, dv]
```

- `[B, T, D] @ [B, D, T]` is a batched matmul. For each `b` it contracts `D` and leaves `[T, T]`. Row `i` is the asking position and column `j` is the candidate.
- `exp(-inf) = 0`, so a masked entry adds exactly 0 to the numerator and the denominator, not "a small amount".
- A causal row can never be fully masked, because the diagonal is always allowed. A fully `-inf` row would give `0/0 = nan`.

### 14.2 Forward parity

[9 session12_paritytest.py](../../Month%204/9%20session12_paritytest.py): float64, `atol = 1e-10`, seeds 0–19, five cases `(B, T, C, D, Dv)`:

| Case | Shape | Why it is there |
|---|---|---|
| minimal | `(1, 1, 4, 4, 4)` | a single token |
| batched | `(3, 8, 8, 8, 8)` | ordinary batch |
| `D_ne_Dv` | `(2, 7, 6, 4, 5)` | all sizes distinct, so a swapped axis cannot hide |
| longer_odd | `(2, 13, 8, 4, 4)` | odd, longer sequence |
| repeated_token | `(2, 6, 8, 4, 4)` | every row of `x` identical, so all scores in a row are equal and only the mask shapes the weights: they must be `1/(i+1)` |

Compared: `Q`, `K`, `V`, the lower-triangle scores, the weights and the outputs of `loop_attention` against `vector_attention`. The loop version's scores above the diagonal must be `nan`.

### 14.3 The behavioural leakage test

For a random cut `i`, overwrite every position after `i` with unrelated values (`randn * 3 + 5`), rerun, and assert that `out[:, :i+1]` is unchanged **and** that later outputs did change. The second assert shows the test can see a difference at all. This checks causality by behaviour, not by reading the mask.

### 14.4 Proving the tests have teeth

A `buggy_attention(..., bug=...)` helper must first equal `vector_attention` with `bug=None`, so any later failure comes only from the injected bug.

| Injected bug | Caught by | Why |
|---|---|---|
| `masked_fill(causal_mask, -inf)` (polarity reversed) | leakage test | allowed entries are masked and the future is kept |
| `softmax(dim=-2)` | row-sum test | it normalizes columns instead of rows |
| `k.reshape(B, D, T)` instead of `k.transpose(-2, -1)`, with `T == D` | parity and leakage, **not** row-sum | the reshape is a no-op, so it computes `q @ k`. Still masked, still normalized, still wrong. |
| the same reshape with `T ≠ D` | parity and leakage | the memory is re-chopped instead of the axes being swapped |

`reshape` never raises here because `[B, T, D]` and `[B, D, T]` have the same number of elements. This is the most important lesson of Session 12: **shape-valid bugs pass invariant tests**. Distinct axis sizes and a parity test against an independent implementation are what catch them.

### 14.5 Benchmark (`vector_attention`, CPU, `B = 4`, `C = 32`, `D = Dv = 16`)

| T | Time (ms) | `weights [B,T,T]` |
|---:|---:|---:|
| 8 | 0.133 | 1.00 KB |
| 16 | 0.123 | 4.00 KB |
| 32 | 0.115 | 16.00 KB |
| 64 | 0.146 | 64.00 KB |
| 128 | 0.389 | 256.00 KB |
| 256 | 0.645 | 1024.00 KB |

- Memory is exactly `B·T²·4` bytes and grows 4× per doubling of `T` (`4 · 256² · 4 = 1 MiB`).
- Time is flat up to `T = 64`: that is fixed per-call overhead (Python dispatch, kernel launch), not arithmetic. From 128 to 256 it grew 1.66×, so the quadratic regime had not started yet at these sizes.

Vectorization does not change the `O(B·T²·D)` work. The loop version even does about half the score arithmetic (only `j ≤ i`). It is far faster anyway because each loop step is a Python iteration that launches a tiny tensor operation, while one `@` runs an optimized kernel over every dot product at once. The `[B, T, T]` tensor is what grows quadratically in memory.

### 14.6 All attention tests today

Running the three test files together: **830 passed, 80 skipped**. The skips are the repeated-token check, which only applies to the `repeated_token` case.

---

## Part 15 — Multi-head attention: loop, tensor axis, module

### 15.1 Loop over heads

Each head gets its own slice of the weight rows and runs the Session 12 function unchanged:

```python
for h in range(n_head):
    Wqh = Wq[h*DQ : DQ*(h+1), :]      # [DQ, C]
    Wkh = Wk[h*DK : DK*(h+1), :]
    Wvh = Wv[h*DV : DV*(h+1), :]
    out_h, weights_h = vector_attention(x, Wqh, Wkh, Wvh)   # [B,T,DV], [B,T,T]
    weights_h.unsqueeze_(dim=1)                             # [B,1,T,T]
    tweights.append(weights_h); tout.append(out_h)
weights = torch.cat(tweights, dim=1)    # [B, H, T, T]
out     = torch.cat(tout, dim=2)        # [B, T, H*DV]
```

Each head is an independent attention pattern over its own `D`-dimensional subspace. One head can track one kind of relation while another tracks something else.

### 15.2 Heads on a tensor axis

```python
Q  = x @ Wq.T                                  # [B, T, dq]
Qh = Q.view(B, T, H, Dq).transpose(1,2)        # [B, H, T, Dq]   (same for K, V)
scores = Qh @ Kh.transpose(2,3)                # [B, H, T, T]
scaled_scores = scores / Dk ** 0.5             # per-head dimension
masked_scores = torch.masked_fill(scaled_scores, ~tl, value=float("-inf"))  # [T,T] broadcasts over B, H
weights = torch.softmax(masked_scores, dim=3)
pre_out = weights @ Vh                         # [B, H, T, Dv]
out = pre_out.transpose(1,2).contiguous().view(B, T, dv)   # merge heads
```

- `view(B, T, H, D)` splits channel `c` into `(c // D, c % D)`, so `[:, :, h, :]` is exactly the block of rows the loop gave to head `h`. No data moves.
- `transpose(1, 2)` puts `H` beside `B`, so `@` treats both as batch axes and multiplies `[T, D] @ [D, T]` per head. Without it, the matmul would run over `(H, D)` and mix heads at one position instead of positions within a head.

**What each axis of `[B, H, T, T]` means:** `B` is the independent sequence, `H` the head, the first `T` the query (asking) position `i`, the last `T` the key (candidate) position `j`. Softmax runs over the last axis.

### 15.3 Stride and contiguity

Recorded with `B = 2`, `T = 3`, `H = 2`, `Dv = 4`:

| Step | Shape | Stride | Contiguous |
|---|---|---|---|
| `weights @ Vh` | `[2, 2, 3, 4]` | `(24, 12, 4, 1)` | True |
| after `transpose_(1, 2)` | `[2, 3, 2, 4]` | `(24, 4, 12, 1)` | False |
| after `.contiguous()` | `[2, 3, 2, 4]` | `(24, 8, 4, 1)` | True |

`transpose` only swaps two stride entries (`12 ↔ 4`): same storage, new metadata. `.view(B, T, dv)` needs the merged `(H, Dv)` axes to be laid out uniformly in memory, which they are not after the transpose, so `.view` fails there. `.contiguous()` copies the data into row-major order first.

### 15.4 Ingredients of a real module

- **`nn.Linear` layout.** `nn.Linear(5, 10).weight.shape` is `[10, 5]` (`[out, in]`), and `linear(a)` is `a @ weight.T`. This repo stored weights as `[out, in]` from the start, so a module's `Wq.weight` can be passed straight to the function versions.
- **Dropout.** In train mode some entries become 0 and survivors are scaled by `1/(1−p) = 2`. In eval mode it is the identity. Averaging `drop(a).sum()` over 10, 100, 1000, 10000 runs approaches `a.sum()`: the expected value is unchanged. After dropout the weights rows stop summing to 1, so the module keeps the **pre-dropout** weights for tests.
- **The mask as a buffer.** `register_buffer("mask", tril(...), persistent=persist)` puts it in `named_buffers()`, never in `named_parameters()`, so the optimizer never sees it. With `persistent=False` it is also left out of `state_dict()`: it is a fixed function of `block_size` and can be rebuilt.

### 15.5 `CausalSelfAttention`

```python
# condensed from gpt/attention.py (dtype arguments and debug lines removed)
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout, persist=False):
        ...
        self.register_buffer("mask",
            torch.tril(torch.ones((block_size, block_size), dtype=torch.bool)), persistent=persist)
        self.Wq = nn.Linear(n_embd, n_embd, bias=False)
        self.Wk = nn.Linear(n_embd, n_embd, bias=False)
        self.Wv = nn.Linear(n_embd, n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.D = n_embd // n_head
        self.attn_dropout = nn.Dropout(p = dropout)
        self.residual_dropout = nn.Dropout(p = dropout)

    def forward(self, x):
        B, T, C = x.shape
        assert T <= self.block_size
        H, D = self.n_head, self.D
        Qh = self.Wq(x).view(B, T, H, D).transpose(1,2)      # same for Kh, Vh
        scaled_scores = Qh @ Kh.transpose(2,3) / D ** 0.5
        mask = ~self.get_buffer("mask")[:T, :T]               # slice for shorter inputs
        weights = torch.softmax(torch.masked_fill(scaled_scores, mask, float("-inf")), dim=3)
        self.last_weights = weights                           # pre-dropout, for tests
        pre_out = self.attn_dropout(weights) @ Vh
        concat = pre_out.transpose(1,2).contiguous().view(B, T, C)
        self.last_y = concat                                  # pre-projection, for tests
        return self.residual_dropout(self.c_proj(concat))
```

`c_proj` mixes the concatenated heads back into one `C`-dimensional vector per position, so information found by different heads can be combined.

### 15.6 Module tests

[gpt/tests/test_multihead_attention.py](../../Month%204/gpt/tests/test_multihead_attention.py):

| Test | Checks |
|---|---|
| `test_one_head_equivalence` | `n_head = 1`, identity `c_proj`: output, weights and the gradients of `x`, `Wq`, `Wk`, `Wv` match `vector_attention`, using a random upstream gradient rather than all ones |
| `test_module_matches_multihead_loop` | for `H ∈ {2, 3}`, `last_weights` and `last_y` match `multihead_loop`, and the heads really differ from each other |
| `test_prefix_unchanged_by_future_eval` | perturbing positions `≥ 3` leaves the prefix unchanged, and the future outputs change |
| `test_zero_above_diagonal_every_head` | `last_weights` exactly 0 above the diagonal for all heads |
| `test_rows_sum_to_one_before_dropout` | even in train mode with `p = 0.5` |
| `test_eval_is_deterministic` | `p = 0.5` in `eval()`: two calls identical with `atol = 0` |
| `test_train_varies_but_stays_causal` | train-mode calls differ; with the same `manual_seed` before each, the prefix is unchanged |
| `test_T_greater_than_block_size_raises` | `T = block_size + 1` raises |
| `test_shorter_than_block_size_works` | `T < block_size` works through the `[:T, :T]` slice |
| `test_mask_is_buffer_not_parameter` | buffer, not parameter; out of `state_dict()` by default, in it with `persist=True` |

The seed before each train-mode run matters: both runs must draw the same dropout masks, or a prefix difference could come from dropout rather than from leakage.

> **Rule to remember:** split heads with `view → transpose(1, 2)`, merge with `transpose(1, 2) → contiguous → view`, scale by the per-head `√D`, and mask before the softmax.

---
## Part 16 — The decoder-only Transformer

Session 14 assembles everything into a GPT-style model in [10 session14.py](../../Month%204/10%20session14.py), after a first watch of the GPT lecture and a reading of the architecture section of "Attention Is All You Need". Only the decoder half of that paper is built: masked self-attention, no cross-attention to an encoder.

### 16.1 The path of one batch

```text
idx [B, T]
 → token embedding [B, T, C]  +  position embedding [T, C] (broadcast)   = residual stream [B, T, C]
 → N × Block:
       x = x + Attention(LayerNorm(x))        tokens communicate
       x = x + FeedForward(LayerNorm(x))      each position computes alone
 → LayerNorm → Linear(C, V) = logits [B, T, V]
 → loss on logits.view(B*T, V) against targets.view(B*T)
```

### 16.2 The pieces

```python
class Embedding(nn.Module):
    def forward(self, x):
        B, T = x.shape
        out = self.emb_table(x) + self.position_emb_table(torch.arange(0, T, 1, device=self.config.device))
        return out

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.Sequential(nn.Linear(config.n_embd, config.n_embd*4), nn.GELU())
        self.ln2 = nn.Sequential(nn.Linear(config.n_embd*4, config.n_embd), nn.Dropout(p=config.dropout))
    def forward(self, x):
        return self.ln2(self.ln1(x))

class AttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.masked_attn_block  = nn.Sequential(nn.LayerNorm(config.n_embd), CausalSelfAttention(config))
        self.feed_forward_block = nn.Sequential(nn.LayerNorm(config.n_embd), FeedForward(config))
    def forward(self, x):
        out = x + self.masked_attn_block(x)            # pre-LN residual
        ffn = out + self.feed_forward_block(out)
        return ffn

class RepeatedAttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_blocks = nn.ModuleList([AttentionBlock(config) for i in range(config.n_times)])

class LastLinear(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.last_linear = nn.Sequential(nn.LayerNorm(config.n_embd), nn.Linear(config.n_embd, config.vocab_size))
```

What each component is for:

| Component | Unique job |
|---|---|
| Token embedding | turns an ID into a learned `C`-vector: *what* the token is |
| Position embedding | a learned vector per position: *where* it is. Attention scores depend only on content, so without it the model could not tell "ab" from "ba" in the same window. |
| Query / key / value projections | what to look for, what to advertise, what to hand over (Part 11) |
| Causal mask | lets each position see only itself and the past, so every position is a valid next-token task |
| Multiple heads | several independent attention patterns over separate subspaces |
| Output projection `c_proj` | mixes the concatenated heads back into the residual stream |
| LayerNorm | normalizes each position's `C` features to mean 0, std 1 (then learned scale and shift) |
| Residual connection | adds each sub-layer's output to its input, so the block only learns a correction |
| Feed-forward network | per-position computation on what attention gathered: `C → 4C → C` |
| Dropout | random zeroing in training, as a regularizer; identity in eval |
| Vocabulary projection | maps the final `C`-vector at each position to `V` logits |

Three design points:

- **Attention communicates, the FFN computes.** Attention is the only place where positions exchange information. The FFN is a Linear on the last axis, so it treats each of the `B·T` positions independently, even though they sit in the same tensor.
- **Why LayerNorm and not BatchNorm.** LayerNorm's statistics are over the `C` features of one position, so they need no batch, no running statistics, and behave the same in training and evaluation. BatchNorm would mix statistics across sequences and positions and would need running stats at generation time, when there is one sequence growing by one token at a time.
- **Why residuals.** Each sub-layer keeps `[B, T, C]`, so its output can be added to its input. The addition passes the gradient straight through (`∂(x + f(x))/∂x = 1 + ∂f/∂x`), so even deep stacks get a clean gradient path to the embeddings. This is the same goal as Part 6, reached by architecture instead of by init.

### 16.3 Shape ledger

| Tensor | Shape |
|---|---|
| input IDs, targets | `[B, T]` |
| token embeddings | `[B, T, C]` |
| position embeddings | `[T, C]` broadcast to `[B, T, C]` |
| residual stream | `[B, T, C]` throughout |
| per-head q / k / v | `[B, H, T, D]`, `D = C/H` |
| attention scores, weights | `[B, H, T, T]` |
| attention output after merge and `c_proj` | `[B, T, C]` |
| feed-forward hidden | `[B, T, 4C]` |
| feed-forward output | `[B, T, C]` |
| logits | `[B, T, V]` |
| loss inputs | `[B·T, V]` and `[B·T]` |

### 16.4 Parameter count

Per block, with `C = n_embd`:

| Piece | Count |
|---|---|
| `Wq`, `Wk`, `Wv`, `c_proj` (no bias) | `4C²` |
| FFN: `C·4C + 4C` and `4C·C + C` | `8C² + 5C` |
| Two LayerNorms | `4C` |
| **Block** | **`12C² + 9C`** |

The FFN is `8C²` of the `12C²`: two thirds of every block. Whole model:

$$N = \underbrace{VC}_{\text{tokens}} + \underbrace{TC}_{\text{positions}} + L(12C^2+9C) + \underbrace{2C}_{\text{final LN}} + \underbrace{CV + V}_{\text{head}}$$

For `C = 128`: one block is `12·16384 + 9·128 = 197,760`. Every count logged in Part 17 matches this formula. Runs 2–6 were logged before the final LayerNorm was part of `LastLinear`, so their counts have no `2C` term. Run 4.2 includes it:

| Run | V, T, C, L | Count | Check |
|---|---|---:|---|
| 2 | 65, 8, 128, 1 | 215,489 | 8,320 + 1,024 + 197,760 + 8,385 |
| 3 | 65, 8, 128, 6 | 1,204,289 | 8,320 + 1,024 + 1,186,560 + 8,385 |
| 4 | 65, 16, 128, 6 | 1,205,313 | position table grows to 2,048 |
| 4.2 | 65, 256, 128, 6 | 1,236,289 | 8,320 + 32,768 + 1,186,560 + **256** + 8,385 |
| 5 | 65, 64, 256, 8 | 6,359,617 | 16,640 + 16,384 + 8 × 788,736 + 16,705 |
| 6 | 65, 256, 256, 12 | 9,563,713 | 16,640 + 65,536 + 12 × 788,736 + 16,705 |

### 16.5 Generation

```python
def generateTokens(model, config, idx, max_tokens):
    for i in range(max_tokens):
        out = model(idx[:, -config.block_size:])          # crop: positions only go up to block_size
        probs = torch.softmax(out[:,-1], dim=-1)          # last position's distribution over V
        idx_next = torch.multinomial(probs, 1, True)
        idx = torch.cat([idx, idx_next], dim=1)
    return idx
```

Two facts to hold together:

- **Training is parallel.** The causal mask makes row `i` depend only on positions `≤ i`. So one forward pass computes all `T` next-token predictions of a window at once, each a valid task, and one backward trains on all of them.
- **Generation is sequential.** Token `t+1` does not exist until token `t` has been sampled. Each step here re-runs the whole cropped window and keeps only the last position's logits. Every key and value of the earlier positions is recomputed at every step, even though only the newest position's row is new.

### 16.6 Running on the GPU

The daily log for 13–15 Nov records the GPU runs as the main practical lesson: every tensor the model touches must be on the same device. The code reflects that: `device=config.device` on the embedding tables, `torch.arange(..., device=...)` for the positions, `train.to(device)`, `ix.to(device)`, and `model.to(device)` after loading a checkpoint. The time cost of the 6M- and 9M-parameter models was the other lesson.

---

## Part 17 — Training the Transformer: Runs 1–6

All runs: seed 1337, batch 64, Adam lr 1e-3, 20,000 steps, evaluation every 2,000 steps over 200 batches, dropout 0.2, float32. Full logs and samples: [session14_trainlog.md](../../Month%204/session14_trainlog.md).

### 17.1 Two different loss numbers

Each run reports two kinds of loss. Do not mix them up:

| Number | How it is computed | What it measures |
|---|---|---|
| "Epoch … train_loss / test_loss" | `estimate_loss`: 200 random batches of `[64, T]`, averaged over **every** position | the average next-character loss, including early positions with almost no context |
| Final `train_loss: … test_loss: …` | every window `data[i : i+T]` of the split, scoring only the **last** position (`model(ttx)[:, -1, :]`) | the loss when the model has a full `T` characters of context |

```python
x = torch.stack([data[i : i + block_size] for i in range(len(data) - block_size)], dim=0)
y = data[block_size:]
pred = model(ttx)[:,-1,:]          # last position only
```

That is why the final number is always lower than the periodic one for the same model.

### 17.2 The runs

| Run | Model | Device | T | C | H | Blocks | Params | Final periodic train / val | Full-context train / test |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | token + position embeddings only | CPU | 8 | — | — | 0 | 4,745 | 2.45847 / 2.48612 | 2.4532 / 2.4846 |
| 2 | Transformer, 1 block | CPU | 8 | 128 | 16 | 1 | 215,489 | 1.80321 / 1.93847 | 1.6244 / 1.8023 |
| 3 | Transformer | CPU | 8 | 128 | 16 | 6 | 1,204,289 | 1.70208 / 1.87444 | 1.4748 / 1.6831 |
| 4 | Transformer | CPU | 16 | 128 | 16 | 6 | 1,205,313 | 1.45500 / 1.68014 | 1.2941 / 1.5559 |
| 5 | Transformer | GPU | 64 | 256 | 16 | 8 | 6,359,617 | 0.79953 / 1.76639 | 0.6445 / 1.7738 |
| 6 | Transformer | GPU | 256 | 256 | 16 | 12 | 9,563,713 | 0.10237 / 3.03456 | 0.0132 / 3.2092 |

The `Config(...)` line printed in the log is the shared config. Run 1's model uses only `vocab_size` and `block_size` from it, and Run 2's class sets `n_times = 1` itself.

How to read the sequence:

- **Run 1** is a bigram with a per-position bias: `logits = tok[x] + pos[t]`, both `V`-wide. It lands where the Session 10 bigram did (2.4846 against 2.4916), so the pipeline is unchanged and a position bias alone adds almost nothing.
- **Run 2: one block of attention** drops validation from 2.486 to 1.938. This is the biggest single gain of the month: positions can now read each other.
- **Run 3: six blocks** improve it again (1.874), and the samples become locally fluent.
- **Run 4: doubling the context to 16** helps more than adding blocks did (1.680). The full-context test loss is 1.5559.
- **Runs 5 and 6 overfit.** The training set is 1,003,854 characters. Run 5's validation is best at step 4,000 (1.53502) and then rises every evaluation to 1.76639 while train falls to 0.80. Run 6 has 9.56M parameters, nearly ten per training character. Its validation is best at step 2,000 (1.51546) and climbs to 3.03456 while train reaches 0.102: it is memorizing the training text. Both runs save the checkpoint of the final step.

Run 6 validation over time:

| Step | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k | 18k | 20k |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 1.188 | 0.861 | 0.532 | 0.313 | 0.204 | 0.157 | 0.137 | 0.118 | 0.110 | 0.102 |
| val | **1.515** | 1.604 | 1.893 | 2.176 | 2.429 | 2.574 | 2.746 | 2.851 | 2.937 | 3.035 |

A Run 4 sample after training (estimate val 1.680):

```text
WARWICK:
I may, come, let me trumpet live in anshing senate; another,
As stay 'pain to larmoursius,
That heaven for to pass that
Accused you death,
```

> **Rule to remember:** judge a run by its validation curve, not its last training loss. A validation minimum early in training followed by a steady rise is overfitting.

---

## Part 18 — Optimizers from SGD to AdamW, the schedule, clipping, and Run 4.2

The switch to AdamW was suggested at the end of the Session 14 runs. Before using it, the optimizers were rebuilt from SGD upward in [11_session14_optimizer_test.ipynb](../../Month%204/11_session14_optimizer_test.ipynb), each one motivated by what the previous one gets wrong.

### 18.1 SGD by hand equals `torch.optim.SGD`

Linear regression with `w_true = [3, -2, 0.5, 0, 1]`, 256 points, lr 0.1, 50 steps:

```python
for _ in range(steps):
    loss = loss_fn(X @ w_manual, y)
    loss.backward()
    with torch.no_grad():
        w_manual -= lr * w_manual.grad
    w_manual.grad.zero_()
```

Both give `[3.0079, -2.0007, 0.4933, 0.0023, 0.9973]`, and `torch.allclose` is `True`. Without zeroing, a second `backward()` doubles the gradient (`[-6.2094, …] → [-12.4187, …]`): `.grad` accumulates. The optimizer holds a reference to the same tensor (`param_groups[0]['params'][0] is w` is `True`), and plain SGD keeps no state (`sgd.state` is empty).

### 18.2 The ravine: one learning rate for every direction

The test loss is `0.5·(1·w₀² + 100·w₁²)`, starting from `(1, 1)`. One direction is 100 times steeper than the other.

| Optimizer | Result after 100 steps |
|---|---|
| SGD lr 0.01 | loss 6.8e-2, `w₀ = 0.366` still far from 0 |
| SGD lr 0.03 | explodes (loss 2.0e+61) |
| Momentum 0.9, lr 0.01 | loss 1.8e-3 |
| Nesterov, lr 0.01 | loss reaches 0.000 by step 60 |

The steep direction explodes once `lr > 2/100`, and at a safe lr the shallow direction crawls. **The steepest direction limits the speed of every other direction.**

### 18.3 Momentum, dampening, Nesterov, weight decay

```text
g = g + wd·p                                   # weight_decay (coupled: added to the gradient)
buf = g (step 0)  or  μ·buf + (1−d)·g          # momentum / dampening
g = g + μ·buf  (nesterov)  or  buf
p = p − lr·g
```

| Knob | Recorded behaviour |
|---|---|
| Momentum μ = 0.9 | constant gradient 1: `buf` = 1, 1.9, 2.71, …, 10.0 at step 99. Consistent directions speed up toward `1/(1−μ) = 10×`, and sign flips are damped (`buf` 1.439 then 0.2951 after two `-1` gradients). |
| Dampening d | steady-state `buf` is 10 / 5 / 1 for d = 0 / 0.5 / 0.9. It acts like a lower lr: d = 0.9 at lr 0.01 ends close to d = 0 at lr 0.001 (0.056 against 0.071 at step 99). |
| Nesterov | step sizes `[-1.9, -2.71, -3.439, -0.295, 0.734]` vs classic `[-1.0, -1.9, -2.71, -1.439, -0.295]`: it reacts earlier. Its stable lr is smaller: lr 0.013 converges (4.40e-06) but 0.014 explodes, while classic momentum survives 0.019. It requires momentum > 0 and dampening = 0 (PyTorch raises otherwise). |
| Weight decay | with a zero gradient, `p` shrinks geometrically: 10 → 9.5 → 9.025 → 8.5737 (`× (1 − lr·wd)`). In SGD it is identical to an L2 term in the loss (`allclose` True, with and without momentum). |

Coupled decay passes through the momentum buffer. With momentum 0.9 and zero gradient, coupled decay overshoots past zero (`9.5, 8.575, 7.314, …, -0.675, -2.009`), while decay applied directly to the weight shrinks smoothly (`9.5, 9.025, 8.574, …`).

### 18.4 RMSprop, Adam and the weight-decay problem

| Optimizer | Idea | What the run showed |
|---|---|---|
| RMSprop | per-weight scale: `v = 0.99·v + 0.01·g²`, step `lr·g/√v` | on a 1-vs-10,000 ravine both weights reach about 0 (loss 1.2e-06), where momentum needed lr 3e-4 and still had `w₀ = 0.555`. Step sizes are identical for `|g| = 0.001` and `|g| = 1000`. But with `v` starting at 0 the first step is 10× too big: `[1.0, 0.71, 0.32, 0.13]` for lr 0.1. |
| Adam | momentum + RMSprop + bias correction `m̂ = m/(1−0.9ᵗ)`, `v̂ = v/(1−0.999ᵗ)` | steps are `[0.1, 0.1, 0.1, 0.1]` from the first step on, for both gradient sizes. State per parameter: `step`, `exp_avg`, `exp_avg_sq`, two extra copies of the model. |
| Adam + `weight_decay` | decay is added to `g`, then divided by `√v` like the rest | two weights at 1.0 with pure-noise gradients of size 100 and 0.01, 3000 steps: `[0.917, 0.0004]`. The noisy weight barely decays, the quiet one is crushed. A fair decay would give 0.223 to both. |
| AdamW | decay applied to the weight directly, `p = p·(1 − lr·wd)`, then a normal Adam step | `[0.1725, 0.2320]`: both shrink about equally, close to 0.223 |

> **Rule to remember:** SGD → momentum (smooth, one lr) → RMSprop (per-weight lr, cold start, no smoothing) → Adam (both fixed, decay broken) → AdamW (decay decoupled).

### 18.5 Warm-up, cosine decay and gradient clipping

```python
warmup = 200
min_lr_ratio = 0.1
def lr_lambda(step):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
```

The multiplier rises linearly to 1 during warm-up, then follows half a cosine down to 0.1. The curve plotted in [test.ipynb](../../Month%204/test.ipynb) for 100 steps (warm-up 20) climbs for 20 steps to its peak and ends at one tenth of it. Warm-up keeps the first Adam steps small while `v` is still a poor estimate. The cosine tail takes smaller steps as training settles.

Gradient clipping, checked on a toy tensor whose gradient is `[0, 10, 20, 30, 40]`:

```python
torch.nn.utils.clip_grad_norm_(data, 1.0)   # returns the total norm before clipping: 54.7723
# data.grad → [0.0000, 0.1826, 0.3651, 0.5477, 0.7303]   (norm 1, same direction)
```

It rescales the whole gradient vector when its norm exceeds the limit. The direction is kept and the data is untouched.

### 18.6 Run 4.2: AdamW, schedule, clipping, pre-LN with a final LayerNorm, on the GPU

```python
decay    = [p for p in model.parameters() if p.dim() >= 2]   # weight matrices, embedding tables
no_decay = [p for p in model.parameters() if p.dim() < 2]    # biases, LayerNorm scale/shift
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=learning_rate, betas=(0.9, 0.95),
)
...
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
sched.step()
```

Config: `block_size = 256`, `n_embd = 128`, `n_head = 4` (head dim 32), 6 blocks, dropout 0.2, 1,236,289 parameters, batch 64, peak lr 1e-3, 20,000 steps. Several things changed together relative to Run 4: the optimizer, the schedule, clipping, the final LayerNorm, the context (16 → 256) and the head count (16 → 4).

| Step | 0 | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k | 18k | 20k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 4.30750 | 1.43261 | 1.28178 | 1.21078 | 1.17202 | 1.13813 | 1.11192 | 1.08970 | 1.07232 | 1.05723 | 1.04970 |
| val | 4.30961 | 1.62710 | 1.51013 | 1.47510 | 1.45672 | 1.45398 | **1.44099** | 1.44574 | 1.44173 | 1.44534 | 1.44442 |

- The starting loss (4.31) is close to `ln 65 = 4.174`: a near-uniform start.
- An average training step took 0.09 s on the GPU (first 20 steps). The starting evaluation of 2 × 200 batches took 11.42 s.
- Validation plateaus from about step 8,000 at 1.44–1.46 and does not rise, unlike Runs 5 and 6. Train keeps falling (1.17 → 1.05), so the gap widens slowly.
- **Full-context loss: train 1.0257, test 1.4233.** It is the best validation result of the month, from a model of 1.24M parameters, against Run 5's best of 1.535 with 6.36M.
- Naive generation of 10,000 tokens ran at **147.14 tokens/s**, with every step re-running the full 256-token window.

A sample from the saved checkpoint:

```text
MERCUTIO:

HERMIONE:
What you have half in beck whom well?

AUFIDIUS:
Well, what say you speak? what's you have?

POLIXEN:
O wretch:
O, you old boy, I will devish you of you.
```

The checkpoint `TransformerDecoder_run4_modified_checkpoint.pt` stores the model, the optimizer and the scheduler state. The script reloads all three with `weights_only=True` before computing the full-context loss and generating.

---
## Part 19 — Results (real numbers, from the recorded outputs)

### 19.1 Names MLP (Sessions 0–9)

| Script / run | Train | Dev | Test |
|---|---:|---:|---:|
| Init: all `randn` (first loss 23.5189) | 1.9043 | 2.3265 | 2.3657 |
| Init: small output layer (first loss 3.3221) | 1.8449 | 2.3123 | 2.3599 |
| Init: `W1, b1 × 0.01` (0 % saturated) | 1.8866 | 2.2932 | 2.3144 |
| Init: `W1 × (5/3)/√30` (18.5 % saturated) | 1.8089 | 2.2801 | 2.3234 |
| Init: all layer weights zero | 2.6580 | 2.8156 | 2.8110 |
| BN + `(5/3)/√fan_in` ([2 1 batchnorm.py](../../Month%204/2%201%20batchnorm.py)) | 1.8467 | 2.2583 | 2.2942 |
| Deep net, 6 × [Linear → BN → Tanh], final run | 1.7748 | 2.2350 | 2.2708 |
| Manual backprop MLP, no `loss.backward()` | 2.0497 | 2.3733 | 2.3974 |
| Flat MLP, context 8 (11,197 params) | 1.9706 | 2.2834 | 2.3076 |
| WaveNet hierarchy, context 8 (45,597 params) | 1.8152 | **2.2424** | 2.2839 |
| WaveNet hierarchy, emb 27, hidden 200 (178,156 params) | 1.6860 | 2.2603 | 2.3077 |

These rows use different scripts, step counts and architectures, so compare within a part rather than across this whole table.

### 19.2 Attention correctness

| Check | Result |
|---|---|
| Manual backprop, every intermediate vs autograd | exact match on all 28 comparisons, max diff 0.0000000 |
| Hand three-token example | weights `[1]`, `[0.3302, 0.6698]`, `[0.2483, 0.2483, 0.5035]`; outputs `[1,0]`, `[0.3302, 0.6698]`, `[0.7517, 0.7517]` |
| Loop, parity and multi-head test files together | 830 passed, 80 skipped |
| `Var(q·k)` for `D = 20`, before / after `/√D` | 20.07 / 1.0035 |

### 19.3 TinyShakespeare (V = 65, uniform loss 4.174)

| Model | Params | Best periodic val | Full-context test |
|---|---:|---:|---:|
| Bigram, Session 10 | 4,225 | — | 2.4916 (whole stream) |
| Run 1: embeddings only | 4,745 | 2.48414 | 2.4846 |
| Run 2: 1 block | 215,489 | 1.93847 | 1.8023 |
| Run 3: 6 blocks, T 8 | 1,204,289 | 1.87391 | 1.6831 |
| Run 4: 6 blocks, T 16 | 1,205,313 | 1.67535 | 1.5559 |
| Run 5: 8 blocks, C 256, T 64 | 6,359,617 | 1.53502 (step 4k) | 1.7738 (final step) |
| Run 6: 12 blocks, C 256, T 256 | 9,563,713 | 1.51546 (step 2k) | 3.2092 (final step) |
| **Run 4.2: AdamW + schedule + clip, T 256, H 4** | 1,236,289 | **1.44099** (step 12k) | **1.4233** |

The bigram has `65 × 65 = 4,225` parameters. Run 4.2 generated at 147.14 tokens/s with naive full-window recomputation.

---

## Part 20 — Mistakes hit and fixed

Each one is phrased as something to recognize next time.

| What it looked like | Why it happened | Fix |
|---|---|---|
| BatchNorm network: mini-batch loss 2.17, but full-split losses 3.63 / 4.01 | the evaluation function ran tanh first, then normalized, then skipped the tanh before `W2`. A different network from the trained one. | evaluate in exactly the training order, with running stats in place of batch stats ([2 1 batchnorm.py](../../Month%204/2%201%20batchnorm.py)) |
| Deep-net runs: "Total Params" without the 270 of `C` | `params` was built from `layers` only, so the embedding table stayed at its random init | `params = [C] + [p for layer in layers for p in layer.parameters()]` |
| Batch-32 run in D3 matched D2 digit for digit | the momentum 0.001 from D2 was still set | change one knob per run, and reset the others |
| "Std ≈ 0.98, so the activations are stable" (A1) | for tanh, std near 1 is the ceiling, and it means saturation | read std together with saturation % |
| "W.grad shrinks with depth, so gradients vanish" (B1) | the ratio fell toward the **output**, and its overall level was the real problem (≈ 1e-4 per step) | multiply Tool 3 by lr, and check Tool 2 for the direction |
| Manual backprop: a gradient changed after a later line ran | `d_logits = d_logits_reduced` makes both names one tensor, and `+=` then edits both | `d_logits = d_logits_reduced.clone()` |
| WaveNet with context 8: training loss raced toward 0, dev/test bad | with one leading `.`, every name shorter than 8 produced no window | pad each name with `block_size` dots |
| Shakespeare bigram ran at the wrong lr | `learning_rate` was defined but not passed to Adam, which then used its default 1e-3 | pass `lr=learning_rate` |
| `generate` worked only by accident | it called the global `model` instead of `self` | call `self(...)` |
| Raschka numbers did not reproduce with identical embeddings | `torch.randn` (normal) was used where the article uses `torch.rand` (uniform). Same seed, different sampler. | use `torch.rand` to reproduce; remember that the sampler is part of the seed |
| Score matrix written as `[d, d]` | confused the embedding size with the token count | it is `[T, T]`: one entry per (query, key) pair |
| Loop attention gave weight to future positions | `scores` started as zeros, and `softmax` of 0 is `exp(0) = 1`, not 0 | softmax over the slice `:i+1` only; in the vectorized version fill with `-inf` |
| `acc += ...` in the aggregation loop | in-place updates can break autograd | `acc = acc + ...` |
| Loop attention scaled by the input size `D` | the divisor must be the dimension the dot product sums over | `/ dk ** 0.5` in [gpt/attention.py](../../Month%204/gpt/attention.py) |
| `.transpose(1, 2).view(B, T, C)` failed | after `transpose` the merged axes are not uniformly strided | `.transpose(1, 2).contiguous().view(B, T, C)` |
| GPU training needed care with devices (daily log, 13–15 Nov) | the embedding tables, `arange` positions, batches and the reloaded model must all be on one device | `device=` at creation, `.to(device)` for data and the loaded model |
| Runs 5 and 6: validation rose for most of the run | 6.4M and 9.6M parameters on 1.0M training characters | a smaller model with AdamW, decay, schedule and clipping (Run 4.2) |

---

## Part 21 — Self-check (answer aloud, then compare)

### 21.1 The Session 16 oral examination

**1. Why should initial logits be low-confidence?**
Before training, no character should be favoured, so the best guess is uniform with loss `log V` (3.2958 for 27, 4.174 for 65). Large random logits make softmax peaked and confidently wrong (first loss 23.52). The early steps are then spent shrinking logits instead of learning (Part 1).

**2. Why can tanh saturation suppress gradients?**
`d tanh/dx = 1 − tanh²(x)`, which is near 0 when `|tanh| ≈ 1`. The upstream gradient is multiplied by that factor, so saturated units pass almost nothing back to their weights and inputs. A unit saturated for every example never learns (Part 2, A1: 90 % saturated).

**3. What does fan-in scaling try to preserve?**
The scale of the signal from layer to layer. A pre-activation sums `fan_in` products, so its variance grows with `fan_in`. `std(W) = gain/√fan_in` keeps the output variance about equal to the input variance, so activations neither explode nor shrink with depth (Part 2.2).

**4. Which axes does BatchNorm normalize in the MLP?**
Axis 0, the batch: one mean and one variance per feature over the `B` examples. For rank-3 activations in the WaveNet it uses `(0, 1)`, batch and time together, still one statistic per channel (Parts 4, 9).

**5. Why does BatchNorm need running statistics?**
In training it normalizes with the current batch's statistics. At evaluation there may be one example and no batch, and the output should not depend on what else is evaluated. Running averages collected during training stand in for the batch statistics (Part 4.2, D2).

**6. Why does LayerNorm not need running batch statistics?**
It normalizes over the features of a single position, so every statistic it needs is in that one vector. No other example is involved, and training and evaluation compute the same thing (Part 16.2).

**7. Why must broadcast gradients be reduced over expanded axes?**
A broadcast uses one value many times. Each use contributes a gradient, and the contributions add, so the gradient is summed over the broadcast axis back to the original shape (`keepdim=True`). Examples: `d_b1`, `d_bngain`, `d_batch_mean` (Part 7.2).

**8. Why do repeated embedding IDs require gradient accumulation?**
Every occurrence of an ID reads the same row of `C`. Each occurrence's gradient must be added into that row (`d_C[ix] += d_embed[i, j]`). Assignment would keep only the last one (Part 7.3).

**9. Derive the cross-entropy gradient with respect to logits conceptually.**
For one example, `L = −log p_y` with `p = softmax(z)`. Through the softmax normalization, raising any logit `z_j` raises the denominator, which costs `p_j`. Raising the correct logit also raises the numerator, which gains 1. So `∂L/∂z_j = p_j − 1[j = y]`, and averaging over the batch divides by `B`: `dlogits = (probs − onehot)/B`. Every logit is pushed down by its probability and the correct one is pulled up by 1. The expanded chain in Part 7 (log, select, reciprocal, sum, exp, max shift) composes to exactly this.

**10. How does a hierarchical model grow its receptive field?**
By merging neighbours in pairs at each level with shared weights: 2 → 4 → 8 characters over `log₂ 8 = 3` levels. Each level halves the time axis and doubles what each position has seen (Part 9).

**11. What makes attention content-dependent?**
The mixing weights are computed from the tokens themselves: `softmax(q_i · k_j / √D)`, where `q` and `k` are projections of the current inputs. Different content gives different weights. In the WaveNet, by contrast, the mixing weights are fixed parameters (Parts 9.6, 11).

**12. Distinguish queries, keys, and values.**
Query: what a position is looking for. Key: what a position advertises, used only for matching. Value: the content it hands over, used only in the weighted sum. Keys decide how much a position is attended to, values decide what flows. So `dk` must equal `dq`, but `dv` can differ (Part 11).

**13. Why scale query-key scores?**
For unit-variance components, `Var(q·k) = D`. Large scores saturate the softmax into one-hot rows whose Jacobian is near zero, which starves `Wq` and `Wk`. Dividing by `√D` restores unit variance (measured 20.07 → 1.0035) (Part 12).

**14. Why mask before softmax?**
Softmax normalizes over the whole row. If future scores were included and zeroed afterwards, they would still have taken a share of the denominator: the past weights would not sum to 1, and future tokens would influence past outputs through it. A `-inf` before the softmax contributes exactly `exp(−∞) = 0` to both the max and the sum (Parts 13–14).

**15. What does each axis in `[B, H, T, T]` mean?**
`B`: the independent sequence. `H`: the head. Third axis: the query (asking) position `i`. Fourth axis: the key (candidate) position `j`. Softmax runs over the last axis, and the causal mask zeroes `j > i` (Part 15.2).

**16. Why can Transformer training process every position in parallel despite causality?**
Causality is enforced by which score entries are kept, not by the order of computation. Each row `i` depends only on positions `≤ i`, so all `T` rows are valid next-token tasks with known targets. One forward computes all of them and one backward trains on all of them (Part 16.5).

**17. Why is autoregressive generation sequential?**
The input at step `t+1` is the token sampled at step `t`. It does not exist until that sample is drawn. No mask can remove a dependency on a value that has not been produced yet (Parts 10.5, 16.5).

**18. Why are residual connections useful for deep optimization?**
`x + f(x)` has derivative `1 + f'(x)`, so the gradient always has an identity path back to earlier layers, however deep the stack. Each block only has to learn a correction to the stream (Part 16.2).

**19. What separate roles do attention and the feed-forward network play?**
Attention is communication: each position gathers information from earlier positions, chosen by content. The FFN is computation: a per-position MLP (`C → 4C → C`) that transforms what was gathered, with no exchange between positions (Part 16.2).

**20. Why are raw nats/token not comparable across different tokenizers?**
The loss is per token, and a token means different amounts of text under different tokenizers. A character model predicts one character per token. A subword token covers several characters, so its per-token loss is higher even for a better model. Compare per character (or per byte) instead. Every loss in this lecture, such as Run 4.2's 1.4233, is already nats per character.

**21. What computation will KV caching avoid next month?**
Generation here re-runs the whole cropped window at every step (147.14 tokens/s). Only the newest position's row is new, but the keys and values of all earlier positions are recomputed in every layer. A KV cache stores each layer's `K` and `V` for past positions and computes `q, k, v` only for the new token. The step stays sequential. The cache removes only the recomputation.

### 21.2 More questions on this month's runs

**22. Why did zero init still train to 2.66?**
Only `b2` receives a gradient: `h1 = 0` kills `dW2`, and `W2 = 0` kills everything before it. A trained output bias is a unigram model, which beats uniform but ignores the input (Part 3).

**23. With BatchNorm, why does multiplying the weights by `k` act like dividing the lr by `k²`?**
BN cancels `k` in the forward pass, so `dW` shrinks by `k` while `W` grows by `k`. The relative update `lr · std(dW)/std(W)` falls by `k²`. B1's 10× weights gave steps of about 1e-4 (Part 6.2).

**24. Why did batch size 4 show 0 % saturation?**
With 4 samples a normalized value cannot exceed `(n−1)/√n = 1.5`, and `tanh(1.5) = 0.905 < 0.97`. It is a property of tiny batches, not of a healthy network (Part 6.4).

**25. Why did BN momentum change all three losses but none of the tools?**
Training never reads the running statistics, so the weights are identical. `get_loss` evaluates in eval mode with the running statistics, so all three evaluated losses move (Part 6.4).

**26. Why does `test_repeated_token_uniform_over_prefix` matter?**
With identical rows of `x` every score in a row is equal, so only the mask decides the weights, which must be `1/(i+1)`. It tests mask plus softmax with no learned structure to hide behind (Part 14.2).

**27. Why did the row-sum test miss the `reshape` bug when `T == D`?**
The reshape was a no-op, so it computed `q @ k`. That result is still masked and softmaxed, so each row still sums to 1. Only parity and the leakage test exposed it, which is why tests use distinct axis sizes (Part 14.4).

**28. Why is `transpose(1, 2)` needed before the head matmul?**
`@` multiplies the last two axes. In `[B, T, H, D]` those are `(H, D)`, which mixes heads at one position. After the transpose, `[B, H, T, D]` multiplies `(T, D)` per head (Part 15.2).

**29. Why are the final full-context losses lower than the periodic ones for the same run?**
The final evaluation scores only the last position of each window, which sees `T` characters of context. The periodic estimate averages every position, including the early ones with little context (Part 17.1).

**30. What does Run 6's curve tell you, and what changed in Run 4.2?**
Validation is best at step 2,000 (1.515) and rises to 3.035 while train falls to 0.10. The 9.6M-parameter model memorizes 1.0M characters. Run 4.2 used a 1.24M model with AdamW decay, warm-up plus cosine, and clipping, and its validation flattened at about 1.44 without rising (Parts 17–18).

**31. Why does Adam's `weight_decay` regularize unfairly, and how does AdamW fix it?**
The decay term is added to the gradient and then divided by `√v`, so weights with large gradients barely decay and weights with tiny gradients are crushed (`[0.917, 0.0004]`). AdamW shrinks the weight directly by `(1 − lr·wd)` outside the adaptive step (`[0.17, 0.23]`, fair value 0.223) (Part 18.4).

### 21.3 What you should be able to do

| Skill | Part |
|---|---|
| Predict the first loss and fix an overconfident output layer | 1 |
| Choose `gain/√fan_in` and explain it from "variances add" | 2 |
| Explain why zero or constant init fails | 3 |
| Write BatchNorm with correct train and eval paths | 4 |
| Read the four diagnostic tools and the decision tree | 5–6 |
| Write the backward pass of a BN MLP by hand, node by node | 7–8 |
| Derive the WaveNet shapes and receptive fields | 9 |
| Build the char pipeline: tokenizer, split, shifted batches, loss reshape | 10 |
| Compute single-head attention by hand and explain q, k, v | 11, 13 |
| Derive and measure the `√D` scaling | 12 |
| Write loop and vectorized causal attention and test them for parity, leakage and teeth | 13–14 |
| Split and merge heads, and explain strides and `contiguous()` | 15 |
| Assemble a pre-LN decoder and count its parameters by formula | 16 |
| Tell overfitting from progress in a training log | 17 |
| Explain SGD → momentum → RMSprop → Adam → AdamW, and configure AdamW, warm-up, cosine and clipping | 18 |
