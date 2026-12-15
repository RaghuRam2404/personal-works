# Session 6 — Why a KV cache (and not a QKV cache)

Working from my handwritten derivation: one attention head, 3 tokens, `d = n_embd`.
This supports **Part 2, Step D** (why queries aren't cached) and sets up **Part 4** (the offset mask).

---

## 1. Setup

Input: 3 tokens, each a row vector of size `d`.

$$
X = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}_{3 \times d}
\qquad
W_q,\; W_k,\; W_v \in \mathbb{R}^{d \times d}
$$

## 2. Projections are row by row

Each row of Q, K, V uses **only that token's own** `x`:

$$
Q = \begin{bmatrix} x_1 W_q \\ x_2 W_q \\ x_3 W_q \end{bmatrix} = \begin{bmatrix} q_1 \\ q_2 \\ q_3 \end{bmatrix}
\qquad
K = \begin{bmatrix} x_1 W_k \\ x_2 W_k \\ x_3 W_k \end{bmatrix} = \begin{bmatrix} k_1 \\ k_2 \\ k_3 \end{bmatrix}
\qquad
V = \begin{bmatrix} x_1 W_v \\ x_2 W_v \\ x_3 W_v \end{bmatrix} = \begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix}
$$

All three are `3 × d`.

> **Key point:** $k_j$ and $v_j$ depend only on $x_j$. Adding $x_4$ cannot change $k_1, k_2, k_3$ or $v_1, v_2, v_3$.
> (Part 2, step 1 of the argument.)

## 3. Attention formula

$$
\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d}}\right) V
$$

(Precise version: the mask is applied to the scaled scores, `softmax(QKᵀ/√d + M)`. Because M holds only 0 or −∞, dividing it by √d changes nothing, so both forms give the same result.
With multiple heads, scale by `√head_dim`, not `√n_embd`.)

## 4. Scores: $QK^\top$

$$
QK^\top = \begin{bmatrix} q_1 \\ q_2 \\ q_3 \end{bmatrix} \begin{bmatrix} k_1^\top & k_2^\top & k_3^\top \end{bmatrix}
= \begin{bmatrix}
q_1 k_1 & q_1 k_2 & q_1 k_3 \\
q_2 k_1 & q_2 k_2 & q_2 k_3 \\
q_3 k_1 & q_3 k_2 & q_3 k_3
\end{bmatrix}
$$

Row `i` = query `i` compared with every key.

## 5. Causal mask

$$
M = \begin{bmatrix}
0 & -\infty & -\infty \\
0 & 0 & -\infty \\
0 & 0 & 0
\end{bmatrix}
\qquad
QK^\top + M = \begin{bmatrix}
q_1 k_1 & -\infty & -\infty \\
q_2 k_1 & q_2 k_2 & -\infty \\
q_3 k_1 & q_3 k_2 & q_3 k_3
\end{bmatrix}
$$

## 6. Softmax gives the attention matrix

$-\infty$ becomes 0 after softmax, so the attention matrix is lower-triangular and each row sums to 1:

$$
A = \text{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d}}\right) = \begin{bmatrix}
p_{11} & 0 & 0 \\
p_{21} & p_{22} & 0 \\
p_{31} & p_{32} & p_{33}
\end{bmatrix}_{3 \times 3}
$$

## 7. Output: $A V$

$$
A V = \begin{bmatrix}
p_{11} & 0 & 0 \\
p_{21} & p_{22} & 0 \\
p_{31} & p_{32} & p_{33}
\end{bmatrix}
\begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix}
= \begin{bmatrix}
p_{11} v_1 \\
p_{21} v_1 + p_{22} v_2 \\
p_{31} v_1 + p_{32} v_2 + p_{33} v_3
\end{bmatrix}_{3 \times d}
$$

Read row by row:

| Output row | Needs query | Needs keys | Needs values |
|---|---|---|---|
| $o_1$ | $q_1$ | $k_1$ | $v_1$ |
| $o_2$ | $q_2$ | $k_1, k_2$ | $v_1, v_2$ |
| $o_3$ | $q_3$ | $k_1, k_2, k_3$ | $v_1, v_2, v_3$ |

Each output row uses **one query** (its own) but **all keys and values up to that position**.

---

## 8. What happens when token 4 arrives (the decode step)

Rows 1–3 were already computed and returned. Because of the mask, they never look at position 4, so they don't change. The only new work is **row 4**:

$$
o_4 = \text{softmax}\!\left(\frac{q_4 \begin{bmatrix} k_1^\top & k_2^\top & k_3^\top & k_4^\top \end{bmatrix}}{\sqrt{d}}\right)
\begin{bmatrix} v_1 \\ v_2 \\ v_3 \\ v_4 \end{bmatrix}
= p_{41} v_1 + p_{42} v_2 + p_{43} v_3 + p_{44} v_4
$$

What row 4 needs:

- $q_4$: **new**, computed from $x_4$
- $k_4, v_4$: **new**, computed from $x_4$
- $k_1, k_2, k_3$ and $v_1, v_2, v_3$: **old and unchanged**, so read them from the cache instead of recomputing them
- $q_1, q_2, q_3$: **not used at all**

The score matrix for this step is `1 × 4` (`T_new = 1`, `S = P + T_new = 3 + 1`), not `4 × 4`. That matches the Part 6 shape ledger: `scores [B, H, T_new, S]`.

## 9. Conclusion

> **Cache K and V for old tokens, not Q.** At inference, each new token needs its *own* query against *every* past key and value.
> An old query $q_j$ was used only to compute $o_j$, which is already final. Storing it saves nothing.
> That's why it's called a **KV cache**, not a QKV cache.

Cost per new token: one new row of Q, K, V (`T_new = 1`) plus one dot product per cached key. Without the cache, you would recompute all `S` rows of Q, K, V and the full `S × S` score matrix.

---

## 10. Link to Part 4 — the mask for the new row

For `P = 3` cached tokens and `T_new = 1`, the new query sits at absolute position 3 (0-indexed), so it may see keys `j ≤ 3`, which is all 4 keys:

```text
query at absolute position 3:  1 1 1 1
```

That is row 3 of `tril(ones)` restricted to columns `0..3`, i.e. `self.mask[P : P+T_new, : P+T_new]` = `self.mask[3:4, :4]`.

The naive slice `self.mask[:1, :4]` = `1 0 0 0` would let $q_4$ see only $k_1$. The shape is still `1 × 4`, so nothing crashes; the values are simply wrong.

## 11. What this page does *not* prove yet (still to do in Part 2)

- **Multiple layers:** in layer 2, $k^2_j$ comes from $h^1_j$, not $x_j$. I still need the induction step (Part 2, step 3) to show $h^1_j$ also depends only on tokens `0..j`. That is why **every layer** needs its own cache.
- **Determinism:** this derivation assumes the same input gives the same $k_j, v_j$ every time. Dropout in train mode breaks that, so caching requires `eval()` (Part 2, step 4).
- **LayerNorm vs BatchNorm:** LN is per-token, so step 2 above still holds. BatchNorm in train mode mixes positions (Part 2, Step C).
