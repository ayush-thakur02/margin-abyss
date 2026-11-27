# margin-abyss design notes

## 1. Dual problem

For samples `(x_i, y_i)` with `y_i in {-1, +1}`, the soft-margin SVM solves

```text
maximize   sum_i alpha_i - 0.5 * sum_i sum_j alpha_i alpha_j y_i y_j K(x_i, x_j)
subject to 0 <= alpha_i <= C
           sum_i alpha_i y_i = 0
```

The decision function is

```text
f(x) = sum_i alpha_i y_i K(x_i, x) + b
```

and the predicted label is `sign(f(x))`.

## 2. KKT conditions

At an optimum, for every sample:

```text
alpha_i = 0      => y_i f(x_i) >= 1
0 < alpha_i < C  => y_i f(x_i) = 1
alpha_i = C      => y_i f(x_i) <= 1
```

The solver measures the maximum violation of these conditions. Training selects the
sample with the largest violation as the first working-set element and the eligible sample
with the largest error difference as the second.

## 3. Pair update

For a chosen pair `(i, j)`:

```text
eta = 2 K_ij - K_ii - K_jj
```

If `eta >= 0`, the objective is not strictly concave along this direction, so the pair is
skipped.

Feasible bounds:

```text
if y_i != y_j:
    L = max(0, alpha_j - alpha_i)
    H = min(C, C + alpha_j - alpha_i)
else:
    L = max(0, alpha_i + alpha_j - C)
    H = min(C, alpha_i + alpha_j)
```

Update:

```text
alpha_j_new = clip(alpha_j + y_j (E_i - E_j) / eta, L, H)
alpha_i_new = alpha_i + y_i y_j (alpha_j - alpha_j_new)
```

where `E_k = f(x_k) - y_k`.

Bias candidates:

```text
b1 = b - E_i - y_i (alpha_i_new - alpha_i) K_ii - y_j (alpha_j_new - alpha_j) K_ij
b2 = b - E_j - y_i (alpha_i_new - alpha_i) K_ij - y_j (alpha_j_new - alpha_j) K_jj
```

Use `b1` when `0 < alpha_i_new < C`, otherwise `b2` when `0 < alpha_j_new < C`,
otherwise the average.

After the update, the error cache is adjusted for every sample:

```text
E_k += y_i (alpha_i_new - alpha_i) K_ik + y_j (alpha_j_new - alpha_j) K_jk
```

## 4. Kernel cache

The cache stores complete kernel columns. It keeps at most `cache_size` columns; when full,
the least recently loaded column is evicted. A request for an evicted column recomputes it
from the kernel function. This trades memory for repeated kernel evaluations without
changing the optimization result.

## 5. Supporting vectors

After training, samples with `alpha_i > 1e-8` become support vectors. The stored
coefficient is `alpha_i * y_i`. Decision evaluation contracts those coefficients with the
kernel between each support vector and the query.

The training multipliers are kept in memory for KKT diagnostics but are not serialized.
A loaded model contains only the dual expansion and bias, which is sufficient for
prediction.

## 6. Multiclass reduction

For `K` classes, train one binary classifier for each unordered pair `(a, b)`, using only
samples whose labels are `a` or `b`. At prediction time each classifier votes for one of
its two classes; the class with the most votes wins. Ties go to the lowest class id.

This is the standard one-vs-one reduction. It requires `K*(K-1)/2` models and can be more
accurate than one-vs-rest on small, imbalanced problems, at the cost of more training.

## 7. Kernels

| Kernel | Expression |
|--------|------------|
| linear | `x · z` |
| polynomial | `(gamma * x·z + coef0)^degree` |
| RBF | `exp(-gamma * ||x - z||^2)` |
| sigmoid | `tanh(gamma * x·z + coef0)` |

All parameters are validated. Kernel evaluations reject dimension mismatches.

## 8. Complexity

- One kernel evaluation: `O(d)`.
- One error-cache pass: `O(n^2)` kernel lookups (cached).
- One working-set update: `O(n)` plus cache fills.
- Training: up to `max_iterations` updates, intended for small and medium datasets.
- Prediction: `O(support_vectors * d)` per query.

## 9. Limitations

- No shrinking, second-order selection, or warm starts.
- No probability calibration.
- The working-set heuristic is deterministic but not guaranteed to be the fastest.
- CSV input is densified; libsvm input is also densified before training.
- Model files are project-specific rather than a standard interchange format.
