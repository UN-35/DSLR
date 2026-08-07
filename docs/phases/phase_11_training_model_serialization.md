# Phase 11 - Training CLI and Model Serialization

## Objective

Milestone 11 activates `logreg_train.py` and creates the persistent JSON model required for later prediction. It reuses the approved preprocessing, binary logistic-regression, and one-vs-rest foundations. It does not activate `logreg_predict.py`, does not generate `houses.csv`, and does not start prediction work.

## Files Created

- `src/dslr/model_io.py`
- `src/dslr/training.py`
- `tests/test_model_io.py`
- `tests/test_training.py`
- `docs/phases/phase_11_training_model_serialization.md`

## Files Modified

- `logreg_train.py`
- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_cli.py`
- `tests/test_errors.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

Modified existing test-file count: 2 (`tests/test_cli.py`, `tests/test_errors.py`).

## Model JSON Contract

The persistent model payload is JSON only and contains:

```text
schema_version
model_type
multiclass_strategy
target_column
index_column
class_order
features
one_vs_rest_state
```

Current values:

- schema version: `1`
- model type: `dslr_logistic_regression`
- multiclass strategy: `one_vs_rest`
- target column: `Hogwarts House`
- index column: `Index`
- class order: `Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin`

The embedded `one_vs_rest_state` contains the complete preprocessing state, feature contract, training configuration, class metadata, and one weight vector per class. Prediction can later load this payload without refitting preprocessing or accessing training data.

## Public Model I/O API

- `MODEL_SCHEMA_VERSION`
- `MODEL_TYPE`
- `MULTICLASS_STRATEGY`
- `INDEX_COLUMN`
- `model_state_to_dict(state)`
- `model_state_from_dict(payload)`
- `save_model(state, path)`
- `load_model(path)`

`save_model()` writes with a temporary file and replacement in the destination directory. Malformed JSON, unsupported versions, wrong model type, wrong strategy, missing keys, unexpected keys, duplicate features/classes, non-finite weights or preprocessing parameters, and inconsistent dimensions fail through the DSLR model exception hierarchy.

## Public Training API

- `TrainingClassSummary`
- `TrainingReport`
- `train_model_from_csv(dataset_path, config=None)`
- `train_and_save_model(dataset_path, output_path, config=None)`
- `format_training_report(report, saved_path)`

Training orchestration:

1. Load the labeled training CSV through `load_csv()`.
2. Train the one-vs-rest state through `train_one_vs_rest_classifier()`.
3. Calculate training predictions and training accuracy for reporting.
4. Save the persistent JSON model when requested.

The orchestration does not inspect `data/dataset_test.csv`, does not use `dataset_truth.csv`, and does not duplicate preprocessing, sigmoid, gradient, or one-vs-rest logic.

## CLI Behavior

`python3 logreg_train.py DATASET [--output PATH]`

- `--help`: exits `0`
- missing `DATASET`: argparse exit `2`
- successful training: exits `0`
- expected DSLR errors: exit `1`, concise stderr, no traceback
- default output: `weights.json`

`logreg_predict.py` remains a placeholder and exits `64` on valid placeholder invocation.

## Real Training Validation

Command probe saved:

```text
/tmp/dslr_weights.json
```

File size: `6021` bytes.

Training dataset: `data/dataset_train.csv`

Configuration:

```text
learning_rate = 0.1
max_iterations = 5000
tolerance = 1e-9
minimum_iterations = 10
```

Feature count: `10`

Features:

1. `Astronomy`
2. `Herbology`
3. `Divination`
4. `Muggle Studies`
5. `Ancient Runes`
6. `History of Magic`
7. `Transfiguration`
8. `Potions`
9. `Charms`
10. `Flying`

Rows: `1600`

Transformed columns: `11`

Classifiers: `4`

Per-class summary:

| Class | Weight count | Iterations | Converged | Final loss |
|---|---:|---:|---|---:|
| Gryffindor | 11 | 5000 | False | 0.04503824908358767 |
| Hufflepuff | 11 | 5000 | False | 0.059754763999883054 |
| Ravenclaw | 11 | 5000 | False | 0.06875334047524503 |
| Slytherin | 11 | 5000 | False | 0.0476708417576573 |

Training accuracy: `0.981875`

All weights and preprocessing parameters are finite.

## Round Trip

The real saved model passed:

- load equality: `True`
- prediction equality after reload: `True`
- normalized payload equality: `True`

## Tests

- model I/O tests: `8`
- training tests: `8`
- full unittest count after this milestone: `384`

Tests cover JSON round trip, save/load equality, reload prediction equality, corrupt JSON, missing/extra keys, unsupported versions, duplicate class/feature data, malformed embedded states, non-finite weights, nonexistent paths, invalid output destinations, deterministic serialization, deterministic training orchestration, CLI success/error behavior, and `logreg_predict.py` placeholder behavior.

## Validation Commands

Validation included:

- `MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v`
- `MPLBACKEND=Agg .venv/bin/python -m unittest tests.test_model_io tests.test_training -v`
- `MPLBACKEND=Agg make check`
- `py_compile` over project Python files
- real training and save/load probe for `/tmp/dslr_weights.json`
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- generated-output search for repository `weights.json` and `houses.csv`
- `git diff --check`
- `make clean`
- post-clean full unittest discovery

## Initial Failures And Corrections

No implementation failures were found in focused model I/O or training tests after the first implementation pass.

## Known Limitations

- `logreg_predict.py` remains a placeholder.
- `houses.csv` generation is not implemented.
- No final subject evaluation accuracy is claimed.
- The real model is validated outside the repository at `/tmp/dslr_weights.json`; no repository model file is retained.

## Next Proposed Milestone

Implement prediction loading and `houses.csv` generation only after review approval.
