# Bonus 2 - Stochastic Gradient Descent

## Objective

Bonus 2 adds stochastic gradient descent as an optional optimizer for logistic
training. The mandatory default remains full-batch gradient descent:

```bash
python3 logreg_train.py data/dataset_train.csv
```

SGD is used only when explicitly requested:

```bash
python3 logreg_train.py data/dataset_train.csv --optimizer sgd --epochs 50 --seed 42
```

Prediction remains unchanged. It loads saved weights and preprocessing state;
it does not depend on which optimizer produced the weights.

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
- `docs/phases/bonus_02_sgd.md`

## SGD API

New public API:

- `StochasticTrainingConfig`
- `validate_stochastic_training_config()`
- `train_binary_logistic_regression_sgd()`

Default SGD configuration:

```text
learning_rate = 0.01
epochs = 50
seed = 42
```

The root training CLI adds:

```text
--optimizer {batch,sgd}
--epochs N
--seed N
```

`--optimizer batch` is the default and preserves mandatory behavior.

## Manual Update Rule

For every epoch:

1. Build row indices `0..n-1`.
2. Shuffle deterministically with `random.Random(seed)`.
3. Visit one row at a time.
4. Compute the row logit.
5. Compute probability through the existing stable sigmoid.
6. Compute single-sample error:

```text
error = sigmoid(row dot weights) - label
```

7. Update all weights from that sample:

```text
weights = weights - learning_rate * error * row
```

The full-dataset logit-based binary cross-entropy is recorded at initialization
and after each epoch. The returned result uses the same immutable
`BinaryLogisticRegressionResult` model as batch gradient descent.

## Integration

One-vs-rest training accepts `optimizer="batch"` or `optimizer="sgd"` and trains
exactly one binary classifier per canonical house either way. Model JSON remains
prediction-compatible: prediction consumes the saved preprocessing state and
weights only. SGD metadata is serialized for traceability, but prediction does
not branch on optimizer type.

## Tests

New coverage includes:

- SGD configuration validation
- deterministic same-seed training
- different-seed weight changes
- hand-calculated single-epoch weight update
- multiple epochs and finite losses
- synthetic separable loss improvement
- no input mutation
- all four one-vs-rest classifiers trained with SGD
- SGD model JSON round trip and prediction equality
- `logreg_train.py --optimizer batch`
- `logreg_train.py --optimizer sgd --epochs N --seed N`
- batch default unchanged
- SGD holdout validation determinism

## Real DSLR SGD Validation

Configuration:

```text
optimizer = sgd
learning_rate = 0.01
epochs = 50
seed = 42
```

Full training result on `data/dataset_train.csv`:

```text
training accuracy = 0.981875
runtime = 1.770396 seconds
Gryffindor final loss = 0.044377470287
Hufflepuff final loss = 0.059611414762
Ravenclaw final loss = 0.068653582849
Slytherin final loss = 0.047475245687
```

SGD holdout validation:

```text
seed 42   = 0.9875
seed 1337 = 0.98125
seed 2026 = 0.98125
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
hidden-test policy. It does not introduce mini-batch training or any external
optimizer.

## Validation

Final validation commands included:

- focused SGD/logistic/OvR/model/training/validation tests
- full unittest suite
- `make check`
- forbidden API audit
- `py_compile`
- six mandatory CLIs with default options
- explicit SGD CLI
- SGD real training and holdout validation
- mandatory batch holdout validation
- input SHA-256 checks
- `git diff --check`

Known correction during implementation: holdout validation initially accepted
only the batch optimizer. It was extended with explicit optional optimizer
parameters while keeping batch as the default.
