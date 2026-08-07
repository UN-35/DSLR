# Bonus 4 - Training Diagnostics

## Objective

Bonus 4 adds optional diagnostic visualizations for the trained DSLR
one-vs-rest logistic-regression model. Mandatory training and prediction
behavior is unchanged: `logreg_train.py` still defaults to full-batch gradient
descent, and `logreg_predict.py` still consumes saved model weights without
training or fitting.

Diagnostic command:

```bash
MPLBACKEND=Agg python3 tools/training_diagnostics.py \
  data/dataset_train.csv \
  --output-dir /tmp/dslr_diagnostics
```

## Files Created

- `src/dslr/diagnostics.py`
- `tools/training_diagnostics.py`
- `tests/test_diagnostics.py`
- `docs/phases/bonus_04_training_diagnostics.md`

## Files Modified

- `README.md`
- `src/dslr/__init__.py`

## Public API

New diagnostics API:

- `ClassTrainingDiagnostic`
- `CheckpointAccuracy`
- `TrainingDiagnostics`
- `DIAGNOSTIC_CHECKPOINTS`
- `DIAGNOSTIC_OUTPUT_FILES`
- `DIAGNOSTIC_SPLIT_SEED`
- `analyze_training_diagnostics()`
- `analyze_training_diagnostics_file()`
- `render_training_diagnostics()`
- `create_training_diagnostics()`
- `format_diagnostics_report()`

The package exports are lazy. Importing `dslr` or `dslr.diagnostics` does not
import `matplotlib.pyplot`.

## Diagnostic Outputs

The tool writes four deterministic PNG files:

- `loss_curves.png`
- `convergence.png`
- `validation_accuracy.png`
- `weight_comparison.png`

Rendering uses `dslr.plotting.import_pyplot()` and does not force a Matplotlib
backend in production. Tests and headless validation use `MPLBACKEND=Agg`.

## Analysis Policy

Diagnostics use the frozen mandatory batch configuration:

```text
learning_rate = 0.1
max_iterations = 5000
tolerance = 1e-9
minimum_iterations = 1
```

The diagnostics module reuses:

- `fit_preprocessor()`
- `transform_dataset()`
- `make_one_vs_rest_targets()`
- `train_binary_logistic_regression()`
- `stratified_holdout_split()`
- `predict_house_labels()`
- `multiclass_accuracy()`

It does not duplicate sigmoid, loss, gradient-descent, preprocessing, or
one-vs-rest prediction math.

Validation-progress checkpoints:

```text
0, 250, 500, 1000, 2000, 3000, 5000
```

The checkpoint evaluation uses seed `42`, the existing deterministic stratified
train-only holdout, and never reads `dataset_test.csv`.

## Real DSLR Diagnostic Result

Run:

```bash
MPLBACKEND=Agg .venv/bin/python tools/training_diagnostics.py \
  data/dataset_train.csv \
  --output-dir /tmp/dslr_diagnostics_bonus4
```

Feature count: `10`
Matrix columns: `11`
Training rows: `1600`

Final class losses:

```text
Gryffindor = 0.045038249084
Hufflepuff = 0.059754764000
Ravenclaw = 0.068753340475
Slytherin = 0.047670841758
```

Validation checkpoint accuracies:

```text
0    = 0.203125
250  = 0.987500
500  = 0.987500
1000 = 0.987500
2000 = 0.987500
3000 = 0.987500
5000 = 0.987500
```

Generated PNG sizes:

```text
/tmp/dslr_diagnostics_bonus4/loss_curves.png          35300 bytes
/tmp/dslr_diagnostics_bonus4/convergence.png          25237 bytes
/tmp/dslr_diagnostics_bonus4/validation_accuracy.png  22916 bytes
/tmp/dslr_diagnostics_bonus4/weight_comparison.png    38667 bytes
```

All PNG signatures were `89504e470d0a1a0a`. A second run to
`/tmp/dslr_diagnostics_bonus4_repeat` produced the same report values and the
same PNG byte sizes.

## Regression Results

Full unittest suite after Bonus 4:

```text
450 tests passed
```

New diagnostics tests: `7`.

Mandatory batch validation remains unchanged:

```text
seed 42   = 0.9875
seed 1337 = 0.98125
seed 2026 = 0.98125
```

Bonus SGD and mini-batch training paths were rechecked and remain functional.
All six mandatory CLIs still pass with default options.

## Scope

This bonus does not change frozen features, mandatory hyperparameters,
preprocessing, model serialization, prediction behavior, or `houses.csv`
generation. It does not use dataset test labels, `dataset_truth.csv`, sklearn,
seaborn, pandas, SciPy optimizers, or external ML helpers.
