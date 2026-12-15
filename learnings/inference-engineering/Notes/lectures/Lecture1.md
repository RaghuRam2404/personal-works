# Lecture 1 — PyTorch From the Ground Up: Tensors, Autograd, the Training Loop, and Gradients by Hand

Revision notes for Month 1 (24 Aug – 18 Sep 2026; every notebook in `Month 1/`). These notes rebuild the PyTorch foundations from first principles, in the order they were learned: a tiny autograd engine, tensors, data loading, `nn.Module`, PyTorch's own autograd, the training loop, saving and loading weights, a CNN, data parallelism, `einops`, and finally a softmax + cross-entropy backward pass written by hand and checked against autograd. Every number is a real recorded output.

**How to use these notes:** Parts 1–12 give the ideas, the code and the outputs. Part 13 collects the results, Part 14 the mistakes worth recognising on sight, Part 15 the gaps still open, and Part 16 is a self-check. If an answer in Part 16 is shaky, go back to the Part it came from.

| Part | Topic | Source |
|---|---|---|
| 1 | Autograd from scratch: the `Value` class | [0 autograd.ipynb](../../Month%201/0%20autograd.ipynb) |
| 2 | Tensors: creation, dtype, device and memory | [1-pytorch-tensors.ipynb](../../Month%201/1-pytorch-tensors.ipynb) |
| 3 | Indexing, joining, matmul and reductions | [1-pytorch-tensors.ipynb](../../Month%201/1-pytorch-tensors.ipynb) |
| 4 | Datasets, transforms and the DataLoader | [2-pytorch-datasets.ipynb](../../Month%201/2-pytorch-datasets.ipynb) |
| 5 | Building a model with `nn.Module` | [3-pytorch-model.ipynb](../../Month%201/3-pytorch-model.ipynb) |
| 6 | PyTorch autograd: `requires_grad`, `.grad`, `no_grad`, `detach` | [4-pytorch-autograd.ipynb](../../Month%201/4-pytorch-autograd.ipynb) |
| 7 | The training loop: an MLP on FashionMNIST | [5-pytorch-optimize-model.ipynb](../../Month%201/5-pytorch-optimize-model.ipynb) |
| 8 | Saving and loading weights: `state_dict` with VGG16 | [6-pytorch-load-store-model.ipynb](../../Month%201/6-pytorch-load-store-model.ipynb) |
| 9 | A CNN on CIFAR-10 | [7-pytorch-cifar-classifier.ipynb](../../Month%201/7-pytorch-cifar-classifier.ipynb) |
| 10 | Data parallelism | [8-pytorch-parallelism.ipynb](../../Month%201/8-pytorch-parallelism.ipynb) |
| 11 | `einops`: rearrange, reduce, repeat | [9-einops.ipynb](../../Month%201/9-einops.ipynb) |
| 12 | Softmax + cross-entropy backward by hand | [10-grad.ipynb](../../Month%201/10-grad.ipynb) (Part 12.4: re-run over 20 seeds while writing these notes) |
| 13 | Results at a glance | all notebooks |
| 14 | Mistakes and pitfalls | all notebooks |
| 15 | Gaps and next experiments | [Month1.md](../../Curriculum/Monthly%20Curriculum/Month1.md), Weeks 1–4 |
| 16 | Self-check | — |

The thread through all of it: **a neural network is a function built from tensor operations, and training is one loop (forward, loss, backward, update).** Autograd is not magic. It is a recorded graph plus one local derivative per operation, applied in reverse. Part 1 builds that idea in plain Python, Parts 2–11 learn the PyTorch tools that do the same thing at scale, and Part 12 closes the loop by computing PyTorch's gradients by hand and checking that they match.

---

## Part 1 — Autograd from scratch: the `Value` class

### 1.1 What a gradient answers

A gradient answers one question: *if this input moves a little, how much does the final output move?* For a chain of operations, the chain rule says you can get that answer one step at a time:

$$\frac{\partial e}{\partial a} = \frac{\partial e}{\partial c}\cdot\frac{\partial c}{\partial a}$$

So every operation only needs to know its **local** derivative. The global derivative is the product of local derivatives along the path, summed over all paths.

### 1.2 A scalar that remembers where it came from

```python
class Value:
    def __init__(self, value, label="", children=()):
        self.value = value
        self.label = label
        self.children = children      # the Values this one was computed from
        self.grad = 0                 # d(final output) / d(this value)
        self._backward = lambda: None # how to push grad to the children

    def __add__(self, other):
        out = Value(self.value + other.value, children=(self, other))
        def _backward():
            self.grad  += out.grad    # d(a+b)/da = 1
            other.grad += out.grad    # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.value * other.value, children=(self, other))
        def _backward():
            self.grad  += other.value * out.grad   # d(a*b)/da = b
            other.grad += self.value  * out.grad   # d(a*b)/db = a
        out._backward = _backward
        return out
```

Three ideas carry over directly to PyTorch:

- **The forward pass records the graph.** Each result keeps references to its inputs (`children`). PyTorch does the same through `grad_fn`.
- **Each operation stores its own local rule** as a closure. Addition passes the gradient through unchanged. Multiplication scales it by the *other* input.
- **Gradients accumulate with `+=`.** If a value feeds two operations, both paths contribute. That is also why PyTorch's `.grad` accumulates and must be cleared between steps (Part 7).

### 1.3 `backward()`: topological order, then reverse

```python
def backward(self):
    self.grad = 1          # d(output)/d(output) = 1
    topo, visited = [], set()
    def build_topo(node):
        if node not in visited:
            visited.add(node)
            for child in node.children:
                build_topo(child)
            topo.append(node)   # a node is added only after all its inputs
    build_topo(self)
    for node in reversed(topo):
        node._backward()
```

A node's `_backward` may only run once its own `.grad` is complete, meaning every consumer of the node has already pushed into it. A topological sort puts every node after its inputs. Walking it **in reverse** guarantees that every consumer runs before its producer.

### 1.4 The worked example

```python
a = Value(10, "a"); b = Value(20, "b")
c = a + b              # 30
d = Value(30, "d")
e = c * d              # 900
e.backward()
```

```text
topo: [a (10), b (20), c (30), d (30), e (900)]
e.grad = 1
d.grad = 30    # = c.value
c.grad = 30    # = d.value
b.grad = 30    # = c.grad * 1
a.grad = 30    # = c.grad * 1
```

Check by hand: $e = (a+b)\,d$, so $\partial e/\partial d = a+b = 30$ and $\partial e/\partial a = d = 30$. The engine agrees.

> **Rule to remember:** autograd = a graph recorded during the forward pass + one local derivative per node + a reverse topological walk that multiplies and accumulates.

---

## Part 2 — Tensors: creation, dtype, device and memory

A tensor is an n-dimensional array with three properties that matter all the time: **shape**, **dtype** and **device**.

### 2.1 From NumPy, with shared memory

```python
d = np.array([1, 2, 3])
t = torch.from_numpy(d)
assert t.data_ptr() == d.__array_interface__["data"][0]   # passes
```

`torch.from_numpy` does **not** copy. The tensor and the array point at the same bytes, so changing one changes the other. `torch.tensor(d)` would copy.

### 2.2 Default dtypes

```text
torch.tensor([1,2,3])                       -> torch.int64,  shape [3], cpu
torch.tensor([1,2,3], dtype=torch.float64)  -> torch.float64
torch.rand / ones / zeros (size=(1,3))      -> torch.float32
torch.randint(0, 10, size=(1,3))            -> integers, e.g. [[5, 3, 4]]
```

A Python list of ints becomes `int64`, and the random and constant factories default to `float32`. The `*_like` versions (`rand_like`, `ones_like`) copy shape, dtype and device from an existing tensor.

> **Gotcha:** `t.type` without parentheses prints `<function Tensor.type>`, the method itself. `t.dtype` is the attribute you usually want.

### 2.3 Moving to a device copies

```python
acc = torch.accelerator.current_accelerator()   # mps:0 on this machine
t2 = t1.to(acc)
t1.data_ptr(), t2.data_ptr()                   # 37678662016, 37599744832
```

`.to(device)` makes a **new** tensor in the device's memory, so the addresses differ. The original stays on the CPU. A model and its inputs must be on the same device before they can meet in an operation (Parts 5 and 10).

---

## Part 3 — Indexing, joining, matmul and reductions

### 3.1 Indexing a 3-D tensor

For `t1` of shape `[2, 3, 4]`:

| Expression | Picks | Result shape |
|---|---|---|
| `t1[0]` | the first block | `[3, 4]` |
| `t1[:, 1]` | row 1 of every block | `[2, 4]` |
| `t1[..., -1]` | the last column everywhere (same as `t1[:, :, -1]`) | `[2, 3]` |

An integer index **removes** that axis. A slice `:` keeps it, and `...` means "all the leading axes".

### 3.2 Joining and matrix multiply

```python
t = torch.randint(0, 4, size=(2, 3))
torch.cat([t, t, t], dim=1).shape     # torch.Size([2, 9])
```

`cat` glues along an **existing** axis. Every other axis must match.

```python
t1 = torch.randint(0, 10, size=(3, 4))
t1 @ t1.T          # same as t1.matmul(t1.T), shape [3, 3]
```

```text
tensor([[258, 143, 192],
        [143, 118,  88],
        [192,  88, 192]])
```

`[3,4] @ [4,3] -> [3,3]`. The inner sizes must match and they disappear. The result is symmetric because entry `(i, j)` is the dot product of rows `i` and `j`, which is the same as `(j, i)`.

### 3.3 Reductions and `keepdim`

```text
t1 = [[5,1,5,1],[8,5,2,9],[4,9,3,3]]      t1.sum() = 55
t1.sum(dim=0)               -> [17, 15, 10, 13]        shape [4]
t1.sum(dim=0, keepdim=True) -> [[17, 15, 10, 13]]      shape [1, 4]
t1.sum(dim=1)               -> [12, 24, 19]            shape [3]
t1.sum(dim=1, keepdim=True) -> [[12],[24],[19]]        shape [3, 1]
```

**The `dim` you name is the axis that disappears.** `keepdim=True` leaves it in place with size 1. For a `[3, 4, 2]` tensor:

```text
sum(dim=0, keepdim=True) -> [1, 4, 2]    .squeeze() -> [4, 2]
sum(dim=1, keepdim=True) -> [3, 1, 2]    .squeeze() -> [3, 2]
sum(dim=2, keepdim=True) -> [3, 4, 1]    .squeeze() -> [3, 4]
```

`keepdim` matters whenever the result is combined with the original again. A `[3, 1]` row sum broadcasts cleanly against `[3, 4]`. A `[3]` one does not line up the way you mean. This is exactly what the manual softmax in Part 12 relies on.

---

## Part 4 — Datasets, transforms and the DataLoader

### 4.1 What the raw data looks like

```text
FashionMNIST train image: torch.Tensor, dtype uint8, shape [28, 28], min 0, max 255
```

Raw pixels are 8-bit integers. A network wants floats in a small range, so a **transform** converts each sample when it is read:

```python
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
```

`ToImage` adds the channel axis (`[1, 28, 28]`), and `ToDtype(..., scale=True)` converts to `float32` and divides by 255, giving `[0, 1]`. A batch of 4 came back as `float32`, with max `1.0`, min `0.0`, and each image `[1, 28, 28]`.

### 4.2 A Dataset is just two methods

```python
class CustomDataSet(Dataset):
    def __init__(self, data, target):
        self.data, self.target = data, target
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        print(f"Getting the item at idx: {idx}")
        return self.data[idx], self.target[idx]

xs = torch.randint(0, 100, size=(10, 4, 5))
ys = torch.randint(0, 2, size=(10, 1))
dl = DataLoader(CustomDataSet(xs, ys), batch_size=8, shuffle=False)
```

```text
Getting the item at idx: 0 ... 7
--- Batch 0 ---  features [8, 4, 5]   labels [8, 1]   one feature [4, 5]
Getting the item at idx: 8, 9
--- Batch 1 ---  features [2, 4, 5]   labels [2, 1]
```

What the prints show:

- A **Dataset** answers two questions: how many samples there are, and what sample `i` is. It knows nothing about batches.
- The **DataLoader** decides *which* indices go together, calls `__getitem__` once per index, and **stacks** the results along a new leading batch axis.
- Items are fetched **lazily**, batch by batch, not all up front.
- The last batch is short (10 = 8 + 2) unless `drop_last=True`.

### 4.3 A DataLoader is just an iterator

```python
data_iterator = iter(dl)
while True:
    batch = next(data_iterator, None)
    if batch is None:
        break
    batch_x, batch_y = batch
```

This prints the same two batches. A `for` loop over a DataLoader is exactly this `iter` / `next` pattern.

---

## Part 5 — Building a model with `nn.Module`

```python
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_stack = nn.Sequential(
            nn.Linear(28*28, 512), nn.ReLU(),
            nn.Linear(512, 128),   nn.ReLU(),
            nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.linear_stack(self.flatten(x))
```

- Layers assigned as attributes in `__init__` are **registered** automatically, so their parameters show up in `model.parameters()` and the model's `state_dict()`.
- `forward` defines the computation. Call `model(x)`, not `model.forward(x)`: `__call__` also runs hooks.
- `nn.Flatten()` keeps the batch axis (`start_dim=1`): `[N, 28, 28] -> [N, 784]`.

### 5.1 Parameter shapes are `[out, in]`

```text
linear_stack.0.weight [512, 784]   linear_stack.0.bias [512]
linear_stack.2.weight [128, 512]   linear_stack.2.bias [128]
linear_stack.4.weight [10, 128]    linear_stack.4.bias [10]
```

`nn.Linear` stores its weight as `[out_features, in_features]` and computes `x @ W.T + b`. The names come from the attribute name plus the index inside `Sequential`. The `ReLU`s at indices 1 and 3 have no parameters, so those indices never appear.

### 5.2 Logits, probabilities, prediction

```python
logits = model(torch.rand(2, 28, 28))     # [2, 10]
probs  = nn.Softmax(dim=1)(logits)        # each row sums to 1
y_pred = probs.argmax(dim=1)              # tensor([4, 4])
```

The model outputs **logits**, which are unnormalised scores. Softmax over `dim=1` (the class axis) turns each row into probabilities. `argmax` of the probabilities equals `argmax` of the logits, because softmax keeps the order. An untrained model's prediction is meaningless.

> **Gotcha:** the device line was written as
> `if not torch.accelerator.is_available(): device = current_accelerator() else: device = "cpu"`.
> The `not` is inverted. With an accelerator present this picks the **CPU**, and without one, `current_accelerator()` returns `None`. The correct form is `device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"`, which is the form used in Part 10.

---

## Part 6 — PyTorch autograd: `requires_grad`, `.grad`, `no_grad`, `detach`

### 6.1 One linear layer, one loss

```python
x = torch.ones(1, 5);  y = torch.zeros(1, 3)
w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(1, 3, requires_grad=True)
z = x @ w + b                                            # [1, 3]
loss = F.binary_cross_entropy_with_logits(z, y)          # 2.1355
```

Before `backward()`, `w.grad` and `b.grad` are both `None`. Nothing has been computed yet. After `loss.backward()`:

```text
w.grad = [[0.0157, 0.3316, 0.2218],   (the same row, 5 times)
          ...                       ]
b.grad =  [[0.0157, 0.3316, 0.2218]]
```

**Why every row of `w.grad` is the same, and equal to `b.grad`:** for `z = x @ w + b`, the chain rule gives

$$\frac{\partial L}{\partial w} = x^\top \frac{\partial L}{\partial z}, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}$$

Here `x` is all ones, so `x.T @ dz` copies `dz` into every row. For BCE-with-logits averaged over 3 outputs, $\partial L/\partial z = (\sigma(z) - y)/3$, and since $y = 0$ this is just $\sigma(z)/3$.

- `w` and `b` are **leaf** tensors: you created them and set `requires_grad=True`. Only leaves get `.grad` filled by default.
- `z` and `loss` are **non-leaf** tensors with a `grad_fn` (`BinaryCrossEntropyWithLogitsBackward0`), which is PyTorch's version of `_backward` from Part 1.

### 6.2 `torch.no_grad()`

```text
outside:            b.requires_grad=True, w.requires_grad=True, z.requires_grad=True
inside no_grad():   b.requires_grad=True, w.requires_grad=True, z.requires_grad=False
```

`no_grad` does not change the leaves. It stops **recording**: anything computed inside has no graph. Use it for evaluation and for manual weight updates, so you save memory and don't build a graph you will never backpropagate.

### 6.3 A four-layer chain: what the gradient matrix reveals

A 4-layer `784 → 512 → 256 → 128 → 10` network was built from raw tensors with `torch.randn` weights and a ReLU after each layer. After `backward()`, `w2.grad` (shape `[512, 256]`) looked like this:

```text
[[   0.0000,    0.0000, ...,    0.0000,    0.0000,  0.0000],
 [   0.0000,  -11.1565, ...,  -18.0604, -101.2931,  0.0000],
 [   0.0000,  -12.7299, ...,  -20.6074, -115.5780,  0.0000],
 ...
 [   0.0000,    0.0000, ...,    0.0000,    0.0000,  0.0000]]
```

Two things to read off it:

- **Whole zero rows and columns are dead ReLUs.** `w2.grad = h1.T @ dl2`. Row `i` is zero when hidden unit `h1[i]` was 0 (its ReLU was off). Column `j` is zero when unit `j` of layer 2 passed no gradient back (its ReLU was off).
- **The magnitudes (around 100) come from unscaled `randn` weights.** With 784 inputs, each pre-activation is a sum of hundreds of unit-variance terms, so activations and gradients blow up. Proper initialisation scales weights by fan-in to prevent this.

> **Gotcha:** the loss in this chain was written `F.binary_cross_entropy_with_logits(y, h4)`. The signature is `(input, target)`, so this passes the label as the prediction and the network output as the target. It still produces gradients, which is why the mistake is silent. Also, `h4 = ReLU(l4)` puts a ReLU on the output logits, so negative logits are clipped to 0. Logits should leave the last layer raw.

### 6.4 `detach()` cuts the graph

```python
w2.grad = None                     # clear, as before
h2_new = h2.detach()               # same values, no history
l3 = h2_new @ w3 + b3; ...         # rebuild layers 3 and 4 on top
loss.backward()
w2.grad                            # None
```

`detach()` returns a tensor that shares the same data but has **no `grad_fn`**, so to autograd it is a new leaf with no inputs. The backward pass stops there, and layers 1 and 2 receive nothing. Legitimate uses: freezing part of a network, using a model's output as a fixed target, or logging values without keeping the graph alive.

### 6.5 Clearing gradients

Before backward, every `.grad` was set to `None`. Because gradients **accumulate** (Part 1.2), a second `backward()` without clearing would add the new gradient to the old one. `optimizer.zero_grad()` does this clearing for you in a training loop.

---

## Part 7 — The training loop: an MLP on FashionMNIST

### 7.1 The setup

| Setting | Value |
|---|---|---|
| Data | FashionMNIST: 60,000 train, 10,000 test, 10 classes, `[1, 28, 28]` in `[0, 1]` |
| Model | `784 → 512 → ReLU → 512 → ReLU → 10`, **669,706** parameters |
| Loss | `nn.CrossEntropyLoss()` (takes raw logits and integer labels) |
| Optimiser | `torch.optim.SGD`, `lr = 1e-3`, no momentum |
| Batch / epochs | 64 / 5 |

Labels in a batch are class indices, e.g. `tensor([9, 0, 0, 3, 0, 2, ...])`, not one-hot vectors. `CrossEntropyLoss` applies log-softmax and NLL internally, so the model must output **logits**, not probabilities.

### 7.2 The loop

```python
def train_loop(model, optimizer, train_loader, loss_fn):
    model.train()
    for batch, (x, y) in enumerate(train_loader):
        y_pred = model(x)                 # 1. forward
        loss = loss_fn(y_pred, y)         # 2. loss
        loss.backward()                   # 3. backward: fills p.grad
        optimizer.step()                  # 4. update: p -= lr * p.grad
        optimizer.zero_grad()             # 5. clear for the next batch

def test_loop(test_loader, model):
    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for x, y in test_loader:
            y_pred = model(x)
            loss += loss_fn(y_pred, y) * x.shape[0]
            correct += (y_pred.argmax(dim=1) == y).type(torch.float).sum().item()
    print(f"Accuracy: {100*correct/n:.3f}%, Loss: {loss/n:.3f}")
```

Why each piece is there:

- **`zero_grad` after `step` (or before `backward`)**: either order works, as long as gradients are cleared before the next `backward()`. Otherwise they accumulate across batches.
- **`model.train()` / `model.eval()`** switch layers such as Dropout and BatchNorm between their training and inference behaviour. This MLP has neither, but the habit matters.
- **`torch.no_grad()` around the whole test loop** means no graph is recorded during evaluation.
- **`loss * x.shape[0]`, then divide by `n`**: `CrossEntropyLoss` returns the *mean* over the batch. The test set has 157 batches (156 of 64 and one of 16). Averaging the 157 batch means would over-weight the last small batch. Weighting each mean by its batch size and dividing by 10,000 gives the true per-sample mean.

### 7.3 The results

Before any training: **11.86%** accuracy, loss **2.303**.

That loss is a check, not a coincidence. A model that knows nothing should give each of the 10 classes probability 1/10, and $-\ln(1/10) = \ln 10 = 2.3026$. Accuracy near 10% is chance.

| Epoch | Train loss at batch 900 | Test accuracy | Test loss |
|---|---|---|---|
| 1 | 2.1582 | 44.20% | 2.149 |
| 2 | 1.8911 | 57.27% | 1.885 |
| 3 | 1.5018 | 58.69% | 1.516 |
| 4 | 1.2267 | 62.14% | 1.251 |
| 5 | 1.0720 | **64.11%** | **1.091** |

The loss is still falling steeply at epoch 5, so the model is far from converged. Plain SGD at `lr = 1e-3` with no momentum takes small steps. The model is not too small; the optimiser simply has not gone far enough.

---

## Part 8 — Saving and loading weights: `state_dict` with VGG16

### 8.1 What a `state_dict` is

```python
vgg_model = models.vgg16(weights=VGG16_Weights.DEFAULT)   # downloads vgg16-397923af.pth
for k, v in vgg_model.state_dict().items(): print(k, v.shape)
```

```text
features.0.weight   [64, 3, 3, 3]      features.0.bias  [64]
features.2.weight   [64, 64, 3, 3]     ...
features.28.weight  [512, 512, 3, 3]
classifier.0.weight [4096, 25088]
classifier.3.weight [4096, 4096]
classifier.6.weight [1000, 4096]       classifier.6.bias [1000]
```

A `state_dict` is an **ordered dictionary from parameter name to tensor**. It holds no code and no architecture, only numbers with names. Some things to read off it:

- Conv weights are `[out_channels, in_channels, kH, kW]`.
- Indices 1, 3, 4 and so on are missing, because ReLU and MaxPool layers have no parameters.
- `25088 = 512 × 7 × 7`: the conv stack ends with 512 channels, and `AdaptiveAvgPool2d((7, 7))` fixes the spatial size, so the first classifier layer always sees 25,088 numbers whatever the input size.
- `classifier.6.bias` has 1000 entries, one per ImageNet class. VGG16 has 138,357,544 parameters in total.

### 8.2 Save and load

```python
torch.save(vgg_model.state_dict(), "ownvgg.pth")
own_vgg = torch.load("ownvgg.pth", weights_only=True)   # an OrderedDict, not a model
```

Loading gives back the dictionary. To use it you need an object with the same architecture, then you **copy the numbers in**:

```python
model = models.vgg16()              # architecture, random weights
model.load_state_dict(own_vgg)      # names and shapes must match exactly
model.eval()
```

`weights_only=True` restricts unpickling to tensors and plain containers, so a `.pth` file cannot run arbitrary code when you load it.

### 8.3 Running one image

```python
pre_transform = VGG16_Weights.IMAGENET1K_FEATURES.transforms()
img = Image.open("testvgg.png").convert("RGB")    # size (1982, 984)
x = pre_transform(img)                            # [3, 224, 224]
x = x.unsqueeze(dim=0)                            # [1, 3, 224, 224]
own_vgg_model.eval()
own_vgg_model(x).argmax(dim=1)                    # tensor([549])
```

Index 549 is "envelope" in the ImageNet class list. The model expects a batch, so a single image needs `unsqueeze(0)`. The transform resizes to 256, centre-crops 224, scales to `[0, 1]` and normalises.

> **Gotcha 1 — the loaded weights were never used.** The model was built as `models.vgg16(weights=own_vgg)`. torchvision warned: *"Arguments other than a weight enum or `None` for 'weights' are deprecated… equivalent to passing `weights=VGG16_Weights.IMAGENET1K_V1`."* So the saved dictionary was ignored and the stock weights were loaded instead. The result only matched because the saved weights *were* the stock weights. The right path is `vgg16()` followed by `load_state_dict(own_vgg)`.

> **Gotcha 2 — the preprocessing belongs to different weights.** The transform came from `IMAGENET1K_FEATURES` (mean `[0.482, 0.459, 0.408]`, std `0.0039 = 1/255`). The model's weights are `IMAGENET1K_V1`, which expect mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`. Dividing by `0.0039` instead of about `0.23` makes the inputs roughly 58 times larger than the network was trained on. Always take the transform from the **same** weights enum as the model, here `VGG16_Weights.IMAGENET1K_V1.transforms()`. Until then, the prediction 549 cannot be trusted.

---

## Part 9 — A CNN on CIFAR-10

### 9.1 Data and normalisation

```python
transforms = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),               # [0, 1]
    v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),  # [-1, 1]
])
```

CIFAR-10: 50,000 train and 10,000 test images, each `[3, 32, 32]`, in 10 classes (`plane, car, bird, cat, deer, dog, frog, horse, ship, truck`). `(x - 0.5) / 0.5` maps `[0, 1]` to `[-1, 1]`, centring the inputs around zero.

To display an image, undo both steps: `img / 2 + 0.5` returns it to `[0, 1]`, and `permute(1, 2, 0)` turns `[C, H, W]` into the `[H, W, C]` that `matplotlib` expects.

### 9.2 The network and its shape path

```python
self.conv_block1 = nn.Sequential(nn.Conv2d(3, 6, 5),  nn.ReLU(), nn.MaxPool2d(2))
self.conv_block2 = nn.Sequential(nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2))
self.flatten1    = nn.Flatten(start_dim=1)
self.linear_block = nn.Sequential(
    nn.Linear(16*5*5, 120), nn.ReLU(),
    nn.Linear(120, 84),     nn.ReLU(),
    nn.Linear(84, 10))
```

| Stage | Shape | Why |
|---|---|---|
| input | `[N, 3, 32, 32]` | |
| `Conv2d(3, 6, 5)` | `[N, 6, 28, 28]` | no padding: `32 - 5 + 1 = 28` |
| `MaxPool2d(2)` | `[N, 6, 14, 14]` | halves height and width |
| `Conv2d(6, 16, 5)` | `[N, 16, 10, 10]` | `14 - 5 + 1 = 10` |
| `MaxPool2d(2)` | `[N, 16, 5, 5]` | |
| `Flatten` | `[N, 400]` | `16 × 5 × 5` |
| Linear stack | `[N, 10]` | logits |

The model has **62,006** parameters, against 669,706 for the FashionMNIST MLP, because a conv kernel is shared across every position of the image. A single image needs `unsqueeze(0)` to become a batch of one. The untrained net predicted class 5 for the first training image, which is meaningless before training.

### 9.3 Training for two epochs

`SGD(lr=0.01)`, no momentum, batch 64, the same five-step loop as Part 7, printing a running average every 100 batches:

```text
Epoch 0, 100 --> 2.3261    Epoch 1, 100 --> 2.2252
Epoch 0, 200 --> 2.3011    Epoch 1, 200 --> 2.1850
Epoch 0, 300 --> 2.2995    Epoch 1, 300 --> 2.1753
Epoch 0, 400 --> 2.2965    Epoch 1, 400 --> 2.1277
Epoch 0, 500 --> 2.2916    Epoch 1, 500 --> 2.1233
Epoch 0, 600 --> 2.2812    Epoch 1, 600 --> 2.0997
Epoch 0, 700 --> 2.2599    Epoch 1, 700 --> 2.0785
```

For most of the first epoch the loss sits at about 2.30, which is $\ln 10$ again: the network is still guessing. It starts to learn late in epoch 0 and falls steadily through epoch 1. No test accuracy was measured, so these are training numbers only.

Small details in the logging:

- The first window of each epoch averages batches 0–100, which is 101 batches divided by 100.
- The train loader was built without `shuffle=True`, so every epoch sees the batches in the same order. Training should shuffle.

---

## Part 10 — Data parallelism

### 10.1 The idea

**Data parallelism** keeps a full copy of the model on each GPU and splits the **batch**. Each copy computes the gradient on its slice, the gradients are combined, and every copy applies the same update. The model is not split; the data is.

`nn.DataParallel` does this inside one process. On every forward pass it:

1. **scatters** the input batch along dim 0 to the listed GPUs,
2. **replicates** the module onto each GPU,
3. runs the replicas in parallel,
4. **gathers** the outputs back onto the first GPU, where the loss is computed.

In backward, each replica's gradients are summed back into the original parameters on the first GPU.

It is the simple version. One process drives every GPU, so Python's GIL and the copy-everything-every-step design make it slow. `DistributedDataParallel` (one process per GPU, gradients averaged with all-reduce) is the recommended tool for real multi-GPU training.

### 10.2 The run

```python
device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
model = Net()
if torch.accelerator.is_available():
    model = nn.DataParallel(model)
model.to(device)
...
x = x.to(device); y = y.to(device)     # inputs must live where the model lives
```

```text
(device(type='mps'), 1)
Epoch 0, 100 --> 2.3277   ...   Epoch 0, 700 --> 2.3006
```

What actually happened on this machine:

- There is **one** device, and it is Apple's `mps`, not CUDA. `DataParallel` only splits across CUDA devices. On MPS it sets `device_ids = []`, and `forward` simply calls the wrapped model. The wrapper ran, but nothing was split.
- After one epoch the loss is still about 2.30, the "know nothing" value. This is a fresh random initialisation with the same slow SGD settings as Part 9, which also sat near 2.30 for most of its first epoch.
- **Why `x` and `y` must move:** an operation cannot mix tensors on two devices. The model's weights went to `mps` with `model.to(device)`, so each batch, and the labels that meet the logits in the loss, must go there too.
- A wrapped model's `state_dict` keys gain a `module.` prefix (`module.conv_block1.0.weight`). Save `model.module.state_dict()` if the weights will be loaded into an unwrapped model.

---

## Part 11 — `einops`: rearrange, reduce, repeat

`einops` replaces positional reshaping (`view`, `permute`, `squeeze`, `mean(dim=…)`) with a pattern that **names every axis**. Three functions cover almost everything:

- **`rearrange`** keeps the number of elements the same. It covers transpose, reshape, squeeze/unsqueeze, stack and concatenate.
- **`reduce`** is the same pattern syntax plus a reduction (`mean`, `min`, `max`, `sum`, `prod`).
- **`repeat`** increases the number of elements by repeating and tiling.

Composition `(h w)` and decomposition `(h1 h2)` of axes are what make them powerful. The examples use a `[1, 2, 3, 4]` tensor whose last-axis values are `0, 1, 2, 3`.

### 11.1 `rearrange`

| Pattern | Equivalent | Result shape |
|---|---|---|
| `"a b c d -> a c d b"` | `data.permute(0, 2, 3, 1)` (identical output) | `[1, 3, 4, 2]` |
| `"b h w c -> (b h) w c"` | merge two axes (reshape) | `[2, 3, 4]` |
| `"m n o p -> m (n o) p"` | merge the middle axes | `[1, 6, 4]` |
| `"a b c (d e) -> a b c d e", e=2` | split the last axis 4 into 2 × 2 | `[1, 2, 3, 2, 2]` |
| `"a b c d -> 1 a b c d 1"` | add size-1 axes | `[1, 1, 2, 3, 4, 1]` |

The axis names are free labels. Only their positions and the arrow matter.

### 11.2 Views, copies and contiguity

```text
data.is_contiguous()                                    True
rearrange(data, "a b c d -> a b d c").is_contiguous()   False
rearrange(data, "a b c d -> a b (c d)").is_contiguous() True
data.data_ptr() == rearrange(data, "a b c d -> a b d c").data_ptr()   True
```

A transpose does **not** move any data. It returns a **view** that shares the same memory (same `data_ptr`) with different **strides**, so its elements are no longer laid out in row-major order. That is what "not contiguous" means. Merging `c` and `d`, which are already adjacent in memory, keeps the layout row-major. A `.view()` that the strides cannot express (for example, flattening a transposed tensor) raises an error, while `.reshape()` silently copies. `rearrange` takes care of this for you.

### 11.3 `reduce`

```text
data.mean(dim=1).shape                                 [1, 3, 4]
reduce(data, "a b c d -> a c d", "mean").shape         [1, 3, 4]   (equal: True)
```

**The axis left out of the output is the one reduced.** It is the same rule as `dim=` in Part 3.3, but you can see it in the pattern.

A check that `min` really reduces per element: on a `[2, 6, 6, 3]` tensor, one position was set to `[11, 11, 11]` in the first sample and `[-10, 6, 6]` in the second. Both `data.min(dim=0).values[0][0]` and `reduce(data, "a b c d -> b c d", "min")[0][0]` give `[-10., 6., 6.]`. The minimum is taken element by element across the reduced axis.

**Pooling is a reduce with decomposition:**

```python
x = torch.randn(2, 3, 6, 6)
r = reduce(x, "n c (h1 h2) (w1 w2) -> n c h1 w1", "mean", h2=2, w2=2)
torch.allclose(nn.AvgPool2d(kernel_size=2)(x), r)    # True, shape [2, 3, 3, 3]
```

Split each 6 into `3 × 2`, then average away the 2s. That is exactly 2×2 average pooling. `reduce(x, "w h -> () w h", "min")` gives `[1, 4, 4]`: `()` adds an axis of size 1, like `unsqueeze(0)`.

### 11.4 `repeat`, the opposite of reduce

```python
data = torch.randn(2, 3)
rep = repeat(data, "a b -> a c b", c=2)               # [2, 2, 3]: each row copied twice
torch.all(data == reduce(rep, "a c b -> a b", "min"))  # True
```

`repeat` adds the `c` axis, and reducing it away again recovers the original.

`einops.layers.torch` also provides `Rearrange` and `Reduce` as `nn.Module` layers. They can sit inside an `nn.Sequential` (e.g. `Rearrange("b c h w -> b (c h w)")` in place of `Flatten`), and gradients flow through them like any other layer.

---

## Part 12 — Softmax + cross-entropy backward by hand

This Part closes the loop opened in Part 1: write the backward pass of a real loss by hand, one node at a time, and assert after each step that it equals what PyTorch computed.

### 12.1 The forward pass, split into nodes

```python
n = 10
x = torch.randint(1, 10, size=(n, 3), dtype=torch.float32)   # 10 samples, 3 features
y = torch.randint(0, 2, size=(n, 1), dtype=torch.int)        # class 0 or 1
w = torch.randn(3, 2, requires_grad=True)
b = torch.randn(1, 2, requires_grad=True)

a              = x @ w                                   # [10, 2]
logits         = a + b                                   # [10, 2]
logits_exp     = logits.exp()
logits_exp_sum = logits_exp.sum(dim=1, keepdim=True)     # [10, 1]
log_sum_exp    = torch.log(logits_exp_sum)               # [10, 1]
log_probs      = logits - log_sum_exp                    # log-softmax, [10, 2]
nll            = -log_probs[torch.arange(n), y.squeeze()]   # [10]
loss           = nll.mean()
```

Each intermediate calls `.retain_grad()`. Without it, PyTorch frees the `.grad` of non-leaf tensors and leaves it as `None`, and there would be nothing to compare against. A helper checks each step:

```python
def check_grads(g1, g2):
    assert g1.shape == g2.shape, "shape mismatch"
    assert torch.allclose(g1, g2), "grads not close"
```

Checking the shape first matters. A gradient with the wrong shape can still *broadcast* inside `allclose` and pass.

### 12.2 The backward pass, node by node

Work from the loss back to the weights. Each line is "upstream gradient × local derivative".

| Node | Hand formula | Why |
|---|---|---|
| `loss = nll.mean()` | `d_nll = 1/n` everywhere | the mean spreads its gradient equally |
| `nll = -log_probs[i, y_i]` | `d_log_probs` = `-d_nll` at `(i, y_i)`, `0` elsewhere | indexing routes the gradient only to the picked entries |
| `log_probs = logits - lse` (`logits` path) | `d_logits = d_log_probs` | subtraction passes the gradient through |
| `log_probs = logits - lse` (`lse` path) | `d_lse = -d_log_probs.sum(dim=1, keepdim=True)` | `lse` was broadcast across 2 columns, so its gradient is summed back |
| `lse = log(s)` | `d_s = d_lse / s` | $d\log s/ds = 1/s$ |
| `s = exp.sum(dim=1)` | `d_exp = d_s.expand_as(exp)` | a sum copies its gradient to every term |
| `exp = logits.exp()` | `d_logits += exp * d_exp` | $d e^z/dz = e^z$; second path into `logits`, so **add** |
| `logits = a + b` | `d_a = d_logits`, `d_b = d_logits.sum(dim=0, keepdim=True)` | `b` was broadcast over 10 rows, so sum over the batch |
| `a = x @ w` | `d_w = x.T @ d_a` | the matmul rule from Part 6.1 |

In the recorded run, every `check_grads` passed, from `nll` down to `w`.

### 12.3 What it all collapses to

Put the two contributions to `d_logits` together. The first is $-\frac{1}{n}$ at the true class. The second is $\frac{e^{z_j}}{\sum_k e^{z_k}}\cdot\frac{1}{n} = \frac{\text{softmax}_j}{n}$. So:

$$\frac{\partial L}{\partial \text{logits}} = \frac{\text{softmax}(\text{logits}) - \text{onehot}(y)}{n}$$

This is the most important gradient in deep learning. It is checked directly: `logits.grad` equals `(softmax − onehot) / n` to `allclose`, and each row sums to about 0 (`7e-9`). It says: push the true class's logit up by how far its probability is below 1, and push every other logit down by its probability. This is why `nn.CrossEntropyLoss` fuses softmax and NLL: the combined gradient is simple and numerically safe, while the separate pieces (`exp`, then `log`) are not.

### 12.4 One seed is not enough

Running the same cell again under 20 different seeds (`torch.manual_seed(0..19)`) gives a surprise: **7 of the 20 seeds fail** at `d_logits`, and therefore at `d_a`. The largest difference is only `1.49e-8`, on gradients whose largest entry is `0.1`.

The formula is right. The **tolerance** is wrong. `torch.allclose(a, b)` passes when `|a − b| ≤ atol + rtol·|b|`, with defaults `atol = 1e-8` and `rtol = 1e-5`. The failing entries are those whose true gradient is almost zero: a sample the model already gets confidently right, so $p_{y} pprox 1$ and $(p_y - 1)/n pprox 0$. The hand path computes it as $-	frac{1}{n} + 	frac{p_y}{n}$, two nearly equal float32 numbers that cancel, leaving a rounding error of about one float32 step at `0.1` (`7.5e-9`), sometimes two. The relative term `rtol·|b|` is nearly zero there, so only `atol = 1e-8` is left, and `1.49e-8` exceeds it. Seeds with larger logits produce more confident samples, so they fail more often.

Both fixes make all 20 seeds pass:

```python
torch.allclose(g1, g2, atol=1e-6)     # float32, with a tolerance that fits float32
# or run the whole check in float64, where the rounding error is ~1e-17
```

Two lessons. A gradient check needs a tolerance chosen for the dtype, not the default. And a check that passes on one seed proves little: these failures only showed up across many seeds. That is the reason for the 20-seed harness in Part 15.

> **Gotcha:** the hand-built `exp → sum → log` overflows once a logit exceeds about 88 in float32 (`exp(89)` is `inf`). It works here because the logits are small. `torch.logsumexp` subtracts the row maximum first, which is why it was the intended replacement (its line is left commented out).

---

## Part 13 — Results at a glance

| Experiment | Setting | Result |
|---|---|---|
| `Value` engine | `e = (a + b) * d` with `a=10, b=20, d=30` | `e = 900`; grads `d = c = b = a = 30` |
| BCE on one linear layer | `x` = ones, `y` = zeros | loss **2.1355**; every row of `w.grad` = `b.grad` = `[0.0157, 0.3316, 0.2218]` |
| `detach()` | cut at `h2` | `w2.grad` = `None` |
| FashionMNIST MLP, untrained | | 11.86%, loss 2.303 (≈ ln 10) |
| FashionMNIST MLP, 5 epochs | SGD `lr=1e-3`, batch 64 | **64.11%**, test loss **1.091**, still falling |
| VGG16 | 138,357,544 params | predicted index 549 ("envelope"), with mismatched preprocessing |
| CIFAR-10 CNN, 2 epochs | SGD `lr=0.01`, 62,006 params | running loss 2.3261 → **2.0785** (train only) |
| CIFAR-10 CNN + `DataParallel` on MPS, 1 epoch | one device, wrapper is a pass-through | 2.3277 → 2.3006 |
| `reduce` as average pooling | `[2, 3, 6, 6]`, 2×2 | equals `AvgPool2d(2)`: True |
| Manual softmax + CE backward | 10 samples, 2 classes | every node matches autograd; `d_logits = (softmax − onehot)/n` |
| Same check over 20 seeds | default `allclose` (`atol=1e-8`) | **7 / 20 fail** (max diff `1.49e-8`); 0 / 20 with `atol=1e-6` or float64 |

---

## Part 14 — Mistakes and pitfalls

| Mistake | What it does | Fix |
|---|---|---|
| Inverted device check (`if not is_available(): use accelerator`) | runs on CPU when a GPU exists, and crashes when none does | `current_accelerator() if is_available() else "cpu"` |
| `F.binary_cross_entropy_with_logits(y, h4)` | label used as prediction; a silent wrong loss | the order is `(input, target)` |
| ReLU after the last layer | logits clipped at 0 | leave the output layer raw |
| Unscaled `torch.randn` weights | activations and gradients around 100 | scale by fan-in (proper init) |
| `vgg16(weights=state_dict)` | dict ignored, stock weights loaded | `vgg16()` then `load_state_dict(sd)` |
| Transform from `IMAGENET1K_FEATURES`, weights `IMAGENET1K_V1` | inputs about 58× too large | use the transform of the same weights enum |
| Averaging per-batch mean losses | over-weights the short last batch | multiply by batch size, divide by `n` |
| Forgetting `zero_grad` | gradients accumulate across steps | clear once per step |
| No `retain_grad()` on intermediates | their `.grad` stays `None` | call it on every node you want to inspect |
| Comparing gradients with `allclose` only | a broadcastable wrong shape can pass | assert shapes first |
| Default `allclose` tolerance in float32 | near-zero entries fail on rounding (7 of 20 seeds) | `atol=1e-6`, or check in float64 |
| Testing a gradient on one seed | hides failures that depend on the data | run many seeds |
| Expecting `DataParallel` to split on MPS | it is a pass-through there | it is CUDA only; prefer DDP for real multi-GPU |
| Train loader without `shuffle=True` | the same batch order every epoch | shuffle the training set |
| `t.type` without parentheses | prints the method, not the type | use `t.dtype` |
| `Value.__add__` assert used an undefined name `value` | a plain number raises `NameError`, not a clean assertion | wrap numbers: `other = other if isinstance(other, Value) else Value(other)` |
| Thinking `rearrange` to `a b d c` "moves data" | it is a view with new strides; `data_ptr` is unchanged | check `is_contiguous()` before `.view()` |

---

## Part 15 — Gaps and next experiments

What the Month 1 plan asked for that is not done yet: item 1 is Week 1, item 3 is the Week 2 break-it drill, item 4 is Week 3, and item 2 is Project A1 (Week 4). In priority order:

1. **A two-layer MLP derived fully by hand in NumPy** (`4 → 8 → ReLU → 1`, MSE loss): forward, backward, then the same network in PyTorch, with `torch.allclose(atol=1e-6)` on every parameter's gradient. Part 12 did this for one linear layer with softmax + CE. A hidden layer adds the ReLU gradient and a transpose through `W2`.
2. **A parity harness across seeds.** Turn `check_grads` into `pytest` tests with `@pytest.mark.parametrize("seed", range(20))`, over five cases: linear + MSE, MLP + MSE, MLP + softmax + CE, MLP + L2 penalty, and a 3–5 step tanh RNN cell. One seed can hide a formula that is only right for, say, positive inputs, and Part 12.4 showed that it also hides a tolerance that is too tight for float32.
3. **Break each concept on purpose and read the error.** Feed `[64, 28, 28]` into `Linear(784, 512)` without flattening; call `backward()` twice without `retain_graph=True`; expect a gradient from a tensor with `requires_grad=False`. Learning to tell a shape error from a graph error from a device error by its stack trace saves hours later.
4. **Rewrite three forward passes with `einops`** (a linear layer, the MLP and a batched attention-style product), each checked against the `view` / `permute` version with `allclose`.
5. **Fix and rerun.** Correct the VGG preprocessing and loading, then rerun the image. Add `shuffle=True` and a test-accuracy pass to the CIFAR model, and train it long enough to beat chance clearly.

---

## Part 16 — Self-check (answer aloud, then compare)

**1. In the `Value` engine, why must `backward()` visit nodes in reverse topological order?**
A node's `_backward` pushes its `.grad` to its inputs, so its `.grad` must already be complete. That means every node that consumed it has already run. Reverse topological order guarantees that.

**2. Why does `_backward` use `+=` instead of `=`?**
A value used by more than one operation receives gradient from each path. The chain rule sums over paths, so the contributions must accumulate. `=` would keep only the last one.

**3. For `e = (a + b) * d` with `a=10, b=20, d=30`, what are the gradients, and why?**
`de/dd = a + b = 30`, `de/dc = d = 30`, and addition passes that through, so `de/da = de/db = 30`.

**4. `torch.from_numpy(arr)` versus `torch.tensor(arr)`: what is the difference?**
`from_numpy` shares the array's memory (same `data_ptr`), so a change to one shows in the other. `torch.tensor` copies.

**5. After `t.sum(dim=1)` on a `[3, 4]` tensor, what is the shape, and why use `keepdim=True`?**
`[3]`; the named dim disappears. With `keepdim=True` it is `[3, 1]`, which broadcasts correctly against the original `[3, 4]`, as the softmax denominator needs.

**6. What does a `Dataset` do, and what does a `DataLoader` add?**
A Dataset gives the length and sample `i`. The DataLoader chooses indices (order, shuffling), calls `__getitem__` per index, stacks samples into a batch and iterates lazily. With 10 samples and `batch_size=8` you get batches of 8 and 2.

**7. Why is an `nn.Linear(784, 512)` weight shaped `[512, 784]`?**
PyTorch stores `[out_features, in_features]` and computes `x @ W.T + b`.

**8. In the one-layer BCE example, why is every row of `w.grad` equal to `b.grad`?**
`dL/dw = x.T @ dL/dz` and `dL/db = dL/dz`. `x` was all ones, so each row of `x.T @ dz` is just `dz`.

**9. What does `torch.no_grad()` change, and what does it not change?**
It stops recording a graph, so results get `requires_grad=False`. It does not change the leaves' `requires_grad` flag.

**10. After `h2.detach()`, why is `w2.grad` `None`?**
The detached tensor has no `grad_fn`, so the backward pass stops there and never reaches layers 1 and 2.

**11. What do whole zero rows and columns in `w2.grad` tell you?**
Dead ReLU units. Row `i` is zero when hidden input `h1[i]` was 0. Column `j` is zero when unit `j` passed no gradient back.

**12. An untrained 10-class classifier shows loss 2.303. Is that a bug?**
No, it is the expected starting point. A uniform guess gives `-ln(1/10) = ln 10 = 2.3026`. A starting loss far from that suggests bad initialisation or a wrong loss.

**13. Why multiply each test batch's loss by `x.shape[0]` before dividing by `n`?**
`CrossEntropyLoss` returns a batch mean. The last batch is smaller (16 of 10,000), so averaging the batch means would over-weight it. Weighting by batch size gives the true per-sample mean.

**14. What is a `state_dict`, and how do you load one correctly?**
An ordered map from parameter name to tensor, with no code. Build the same architecture, call `model.load_state_dict(sd)`, then `model.eval()`. Passing it as `weights=` to `vgg16` is ignored.

**15. Why is VGG16's first classifier layer `25088` inputs wide?**
The last conv block has 512 channels, and `AdaptiveAvgPool2d((7, 7))` fixes the spatial size: `512 × 7 × 7 = 25088`.

**16. Trace a CIFAR image through the CNN.**
`[3,32,32]` → conv 5 → `[6,28,28]` → pool → `[6,14,14]` → conv 5 → `[16,10,10]` → pool → `[16,5,5]` → flatten `400` → 120 → 84 → 10.

**17. What does `nn.DataParallel` do on CUDA, and why did it do nothing here?**
It scatters the batch across GPUs, replicates the model, runs the replicas in parallel and gathers outputs on GPU 0. On MPS it sets `device_ids = []` and calls the model directly, so there was nothing to split.

**18. Why must inputs and labels be moved to the model's device?**
An operation cannot mix tensors on two devices. The weights are on `mps`, so the batch and the labels that meet the logits in the loss must be too.

**19. `rearrange(x, "a b c d -> a b d c")`: is data moved?**
No. It returns a view with the same `data_ptr` and different strides, so it is non-contiguous. A later `.view()` would fail, and `.reshape()` would copy.

**20. Write 2×2 average pooling with `einops`.**
`reduce(x, "n c (h1 h2) (w1 w2) -> n c h1 w1", "mean", h2=2, w2=2)`. It matches `AvgPool2d(2)` exactly.

**21. What is `d loss / d logits` for softmax + cross-entropy averaged over `n` samples?**
`(softmax(logits) − onehot(y)) / n`. Each row sums to zero: the true class is pushed up by `1 − p`, and every other class down by its `p`.

**22. Why call `retain_grad()` on intermediates, and why check shapes before `allclose`?**
Non-leaf tensors drop their `.grad` unless you ask to keep it. `allclose` broadcasts, so a wrongly shaped gradient can pass the value test.

**23. The manual softmax check passed in the recorded run but failed on 7 of 20 seeds. Is the formula wrong?**
No. The failures are float32 rounding of about `1.5e-8` on entries whose true gradient is near zero, where `allclose`'s default `atol = 1e-8` is too strict. `atol=1e-6` or float64 makes all 20 seeds pass.

**24. Why does `nn.CrossEntropyLoss` fuse log-softmax and NLL?**
The combined gradient is the simple `softmax − onehot`, and computing `log(sum(exp))` with the max subtracted (logsumexp) avoids overflow when logits are large.
