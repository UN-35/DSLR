# Bonus 3 - Mini-Batch Gradient Descent

## Objective

Bonus 3 adds mini-batch gradient descent as a third optional optimizer for
logistic training. The mandatory/default optimizer remains full-batch gradient
descent, and Bonus 2 stochastic gradient descent remains available.

```bash
python3 logreg_train.py data/dataset_train.csv
python3 logreg_train.py data/dataset_train.csv --optimizer sgd --epochs 50 --seed 42
python3 logreg_train.py data/dataset_train.csv --optimizer mini-batch --epochs 50 --seed 42 --batch-size 32
```

Prediction remains unchanged. It loads saved preprocessing state and weights;
it does not depend on which optimizer produced those weights.

## Files Changed

- `logreg_train.py`
- `src/dslr/logistic_regression.py`
- `src/dslr/one_vs_rest.py`
- `src/dslr/training.py`
- `src/dslr/validation.py`
- `src/dslr/__init__.py`
- `tests/test_logistic_regression.py`
- `tests/test_one_vs_rest.py`
- `tests/test_model_io.py`
- `tests/test_training.py`
- `tests/test_validation.py`
- `README.md`
- `docs/phases/bonus_03_minibatch.md`

## Public API

New public API:

- `MiniBatchTrainingConfig`
- `validate_minibatch_training_config()`
- `train_binary_logistic_regression_minibatch()`

Default mini-batch configuration:

```text
learning_rate = 0.01
epochs = 50
seed = 42
batch_size = 32
```

The root training CLI now accepts:

```text
--optimizer {batch,sgd,mini-batch}
--epochs N
--seed N
--batch-size N
```

`--optimizer batch` is still the default and preserves mandatory behavior.

## Manual Update Rule

For every epoch:

1. Build row indices `0..n-1`.
2. Shuffle deterministically with `random.Random(seed)`.
3. Split shuffled indices into batches.
4. Include the final smaller batch when the row count is not divisible by the
   batch size.
5. For each batch, calculate:

```text
gradient =
    X_batch.T @ (sigmoid(X_batch @ weights) - y_batch)
    / batch_size_actual
```

6. Update all weights simultaneously:

```text
weights = weights - learning_rate * gradient
```

The implementation reuses the existing stable sigmoid, logit-based loss, input
validation, and binary result model. It does not duplicate preprocessing,
one-vs-rest, or mandatory batch gradient-descent code.

## Integration

One-vs-rest training accepts `optimizer="mini-batch"` and trains exactly one
binary classifier per canonical Hogwarts house. The model JSON serializes the
optimizer metadata and mini-batch configuration for traceability. Prediction
does not branch on optimizer type; it consumes only the saved preprocessing
state and class weights.

Boundary behavior is tested:

- `batch_size=1` matches the SGD update path for the same seed.
- A batch size larger than the dataset performs one full-data batch update.
- Final partial batches are included.

## Tests

Bonus 3 added 8 tests, covering:

- mini-batch configuration validation
- invalid batch sizes
- full-dataset single-batch manual update
- `batch_size=1` equivalence with SGD
- partial final batch behavior
- deterministic same-seed training
- different-seed weight changes
- synthetic loss improvement
- all four one-vs-rest classifiers trained with mini-batch
- model JSON round trip and prediction equality
- training orchestration determinism
- CLI `--optimizer mini-batch`
- holdout validation determinism

Full unittest count after Bonus 3: 443.

## Real DSLR Mini-Batch Validation

Configuration:

```text
optimizer = mini-batch
learning_rate = 0.01
epochs = 50
seed = 42
batch_size = 32
```

Full training result on `data/dataset_train.csv`:

```text
training accuracy = 0.981875
runtime = 0.512026 seconds
Gryffindor final loss = 0.064645081083
Hufflepuff final loss = 0.080139600996
Ravenclaw final loss = 0.082185000618
Slytherin final loss = 0.069839981835
```

Mini-batch holdout validation:

```text
seed 42   = 0.9875
seed 1337 = 0.98125
seed 2026 = 0.98125
minimum  = 0.98125
mean     = 0.983333
```

Mandatory batch holdout validation remains unchanged:

```text
seed 42   = 0.9875
seed 1337 = 0.98125
seed 2026 = 0.98125
```

## Scope

This bonus does not change the frozen feature list, preprocessing schema,
mandatory batch hyperparameters, prediction behavior, model feature contract, or
hidden-test policy. It does not use dataset test labels, external optimizers, or
ready-made logistic-regression implementations.

## Validation

Validation commands included:

- focused logistic/OvR/model/training/validation tests
- full unittest suite
- `make check`
- forbidden API audit
- `py_compile`
- all six mandatory CLIs with default options
- explicit mini-batch CLI
- mini-batch real training and holdout validation
- mandatory batch holdout validation
- SGD regression checks
- train-to-predict regression
- input SHA-256 checks
- `git diff --check`

No tuning was required because the preferred mini-batch defaults reached the
same frozen holdout accuracies as the mandatory batch path.
