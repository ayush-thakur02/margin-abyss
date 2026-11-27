# margin-abyss

A kernel support vector machine trained with sequential minimal optimization, implemented
from scratch in Rust. The crate provides linear, polynomial, RBF, and sigmoid kernels, a
bounded kernel-column cache, one-vs-one multiclass classification, CSV/libsvm loaders, and
a versioned text model format.

## Why this exists

SVM libraries expose a `fit` call and hide the optimization. This project keeps the dual
problem, KKT working-set selection, and multiplier updates visible and testable. It does
not wrap libsvm or any other solver.

## Design overview

```text
CSV / libsvm -> Dataset (dense features, class ids)
                     |
                     v
             binary SMO (one-vs-one pairs)
               |              |
               v              v
        kernel cache     KKT working set
               |              |
               +-------> alpha, bias, support vectors
                     |
                     v
             MulticlassSvm voting -> prediction
```

### Binary SMO

- Labels must be `-1` or `+1`.
- Multipliers start at zero, with the error cache initialized to `E_i = -y_i`.
- Each iteration selects the maximum KKT-violating `i` and then the eligible `j` with the
  largest error difference.
- The pair update uses the standard analytic step clipped to the feasible box
  `[L, H]`, followed by the two-candidate bias rule.
- A bounded cache stores kernel columns; an evicted column is recomputed on demand.
- Training stops when no eligible pair remains or the iteration cap is reached.

### Multiclass

For `K` classes, all `K*(K-1)/2` pairs receive a binary classifier. Prediction uses
unweighted one-vs-one voting, with ties resolved to the lowest class id.

## Build

Requirements: Rust 1.75 or newer. No external crates.

```bash
cargo build --release
```

## Usage

```bash
# Train a three-class RBF model from CSV
cargo run --release -- train --csv data.csv --kernel rbf --gamma 0.5 \
  --c 2 --iterations 1000 --out svm.model

# Train from libsvm sparse format
cargo run --release -- train --libsvm data.libsvm --kernel linear --out linear.model

# Evaluate and inspect
cargo run --release -- eval --csv data.csv --model svm.model
cargo run --release -- predict --csv data.csv --model svm.model
cargo run --release -- inspect --model svm.model
```

Run `cargo run --release -- help` for the full option list.

### Input formats

**CSV:** numeric features followed by a label in the last column. A header row is detected
when the feature fields are non-numeric. Labels may be strings or numbers; class ids are
assigned in first-seen order.

**libsvm:** one sample per line, `label index:value index:value ...`, with 1-based
indices. Missing indices are filled with zero up to the maximum index in the file.

### Example output

**Illustrative only** — not produced by executing the code in this environment.

```text
$ cargo run --release -- train --csv blobs.csv --kernel rbf --gamma 0.3 --c 2
command=train samples=90 features=2 classes=3 classifiers=3
kernel=rbf
support_counts=[8, 9, 7]
train_accuracy=1.0000
saved=svm.model
```

```text
$ cargo run --release -- inspect --model svm.model
classes=3
classifiers=3
kernel=rbf
c=2.000000
support_counts=[8, 9, 7]
pair=(0, 1) bias=0.012345 support=8
...
```

## Model format

The model is a versioned text file:

```text
margin-abyss model v1
classes 3
c 2.00000000000000000e0
kernel rbf 3.00000000000000011e-1
classifiers 3
classifier 0 1
bias 1.23450000000000000e-2
support 8
4.20000000000000018e-1 1.00000000000000000e0 2.00000000000000000e0
...
end
```

Each support line is `coefficient feature_1 ... feature_d`. The loader validates the
header, kernel parameters, class indices, duplicate pairs, support dimensions, and
finiteness. Training multipliers are intentionally not serialized; KKT diagnostics are
available only on models trained in the current process.

## Tests

```bash
cargo test
```

Coverage includes:

- kernel values, dimension mismatches, and invalid parameters;
- linear separation, RBF XOR, KKT residual bounds, and invalid labels/configs;
- one-vs-one voting, support-count reporting, and accuracy;
- CSV header detection, ragged rows, libsvm densification, and invalid indices;
- model round-trip preserving predictions and corrupt-file rejection.

Tests were authored but not executed in the authoring environment; no pass claim is made.

## Benchmarks

```bash
cargo run --release --bin bench
```

The harness warms up and reports median and p95 wall-clock times as CSV:

```text
benchmark,samples,median_ms,p95_ms
binary_smo_train,200,...
binary_smo_train,2000,...
binary_svm_predict,400,...
multiclass_train,400,...
```

Results depend on hardware, compiler flags, and the iteration cap; they are not checked in.

## Limitations

- Binary SMO with a simple maximal-violating-pair heuristic; no shrinking or second-order
  working-set selection.
- No Platt probability calibration.
- One-vs-one multiclass only; no DAG or error-correcting output codes.
- The kernel cache is column-based and single-threaded.
- Training is `O(iterations * n^2)` in the worst case and intended for small/medium data.
- Model files do not include training multipliers or the original training set.

## Future work

- Second-order working-set selection and shrinking.
- Probability calibration and decision-function caching.
- Sparse feature vectors end to end instead of densifying libsvm input.
- Parallel kernel-column computation with deterministic reduction.
- Comparison against a reference implementation on standard toy datasets.

## Project status

Initial implementation. Source, tests, benchmarks, and documentation were authored without
building or executing the project. CI compiles, lints, and tests on push. All example
numbers are illustrative.

## License

MIT. See [LICENSE](LICENSE).
