# Phase 10 - One-vs-Rest Multiclass Foundation

## Objective

Milestone 10 implements the reusable four-class one-vs-rest foundation for DSLR house classification. It trains one binary logistic-regression classifier per canonical Hogwarts house using the approved Milestone 8 preprocessing pipeline and the approved Milestone 9 binary logistic-regression optimizer.

This milestone does not activate `logreg_train.py`, does not activate `logreg_predict.py`, does not write `weights.json`, and does not write `houses.csv`.

## Files Created

- `src/dslr/one_vs_rest.py`
- `tests/test_one_vs_rest.py`
- `docs/phases/phase_10_one_vs_rest_multiclass.md`

## Files Modified

- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

Modified existing test-file count: 1 (`tests/test_errors.py`).

## Public API

- `ONE_VS_REST_SCHEMA_VERSION`
- `CANONICAL_CLASS_ORDER`
- `BinaryClassifierState`
- `OneVsRestTrainingMetadata`
- `OneVsRestModelState`
- `make_one_vs_rest_targets(labels, positive_class)`
- `extract_training_labels(dataset)`
- `train_one_vs_rest_classifier(dataset, config=None, features=None)`
- `predict_class_probabilities(dataset, state)`
- `predict_house_labels(dataset, state)`
- `multiclass_accuracy(actual_labels, predicted_labels)`
- `validate_one_vs_rest_state(state)`
- `one_vs_rest_state_to_dict(state)`
- `one_vs_rest_state_from_dict(payload)`

The package exports the NumPy-backed one-vs-rest API lazily so importing `dslr` does not eagerly import the logistic module.

## Class Order

The canonical class order is:

1. `Gryffindor`
2. `Hufflepuff`
3. `Ravenclaw`
4. `Slytherin`

Prediction ties are resolved by this order because the argmax loop only replaces the current best class when a later probability is strictly greater.

## Architecture

Training flow:

1. Validate canonical training labels through the shared house module.
2. Fit preprocessing on the labeled training dataset.
3. Transform the training dataset with the fitted preprocessing state.
4. For each house, create a binary target vector where the target house is `1` and every other row is `0`.
5. Call `train_binary_logistic_regression()` once per class.
6. Store the preprocessing state, feature contract, class order, per-class weights, normalized training configuration, and metadata in immutable dataclasses.

The implementation reuses existing preprocessing and binary logistic-regression code. It does not duplicate sigmoid, cross-entropy, gradient, or gradient-descent calculations.

## Model State

Schema version: `1`

State includes:

- canonical class order
- preprocessing state
- feature contract through `PreprocessingState.features`
- one `BinaryClassifierState` per class
- training configuration
- metadata with row count, feature count, matrix column count, class order, and training configuration

Every nested public collection is a tuple in the frozen dataclasses.

## Validation

`validate_one_vs_rest_state()` verifies:

- schema version
- exact canonical class order
- preprocessing state validity
- normalized binary training configuration
- metadata consistency
- exactly four classifiers
- classifier order matches class order
- no duplicate classes
- finite weights
- correct weight dimensions
- finite losses and gradient magnitudes
- valid convergence flags

Malformed JSON payloads and malformed model states raise DSLR model exceptions.

## Serialization

`one_vs_rest_state_to_dict()` returns a fresh JSON-compatible payload. `one_vs_rest_state_from_dict()` reconstructs and validates a frozen state.

Validated round trip:

```text
state -> dict -> json.dumps -> json.loads -> state
```

Round-trip equality and prediction equality are both validated.

## Prediction

`predict_class_probabilities()` transforms incoming rows using the stored preprocessing state and returns one probability per canonical class. `predict_house_labels()` selects the highest probability with canonical-order tie-breaking and preserves row order.

`multiclass_accuracy()` is a simple manual helper for internal validation only. It does not use scikit-learn metrics and does not claim final subject evaluation accuracy.

## Real DSLR Validation

Training dataset: `data/dataset_train.csv`

Configuration:

```text
learning_rate = 0.1
max_iterations = 5000
tolerance = 1e-9
minimum_iterations = 10
```

Feature count: `10`

Feature contract:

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

Training rows: `1600`

Matrix columns: `11`

Classifier count: `4`

Per-class training summary:

| Class | Weight count | Iterations | Converged | Initial loss | Final loss | Final max abs gradient |
|---|---:|---:|---|---:|---:|---:|
| Gryffindor | 11 | 5000 | False | 0.6931471805599452 | 0.04503824908358767 | 0.0009408811599501395 |
| Hufflepuff | 11 | 5000 | False | 0.6931471805599452 | 0.059754763999883054 | 0.000569934927272573 |
| Ravenclaw | 11 | 5000 | False | 0.6931471805599452 | 0.06875334047524503 | 0.00045582910283102797 |
| Slytherin | 11 | 5000 | False | 0.6931471805599452 | 0.0476708417576573 | 0.0006752756233052243 |

Training-set multiclass accuracy: `0.981875`

All weights and probability values were finite. Repeated training produced equal state and equal predictions.

This is internal training-set validation only. It is not the final subject evaluation result and does not inspect `dataset_test.csv` labels or `dataset_truth.csv`.

## Tests

- one-vs-rest tests: `12`
- full unittest count after this milestone: `369`

Tests cover target creation, all four binary classifiers, canonical order, argmax selection, deterministic ties, malformed states and payloads, serialization round trip, prediction round trip, immutable results, no input mutation, no duplicated logistic math, deterministic repeated training, and real DSLR training validation.

## Forbidden Shortcut Audit

The AST audit for `src/dslr/one_vs_rest.py` rejects external ML packages and ready-made multiclass/model shortcuts, including scikit-learn-style one-vs-rest classifiers. The module imports no NumPy directly and does not define duplicate sigmoid, loss, gradient, or binary training algorithms.

## Validation Commands

Final validation included:

- `MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v`
- `MPLBACKEND=Agg .venv/bin/python -m unittest tests.test_one_vs_rest -v`
- `MPLBACKEND=Agg make check`
- `py_compile` over project Python files
- structured real multiclass probe
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- generated-output search for `weights.json` and `houses.csv`
- `git diff --check`
- `make clean`
- post-clean full unittest discovery

## Initial Failures And Corrections

The first one-vs-rest focused test run expected `OneVsRestError` for all label failures. The shared house-label validator correctly raises `VisualizationError` for missing or insufficient labels. The test was corrected to assert the shared `DSLRError` base where shared validation is expected.

## Known Limitations

- `logreg_train.py` is still a placeholder.
- `logreg_predict.py` is still a placeholder.
- No persistent model file is written.
- No `houses.csv` is generated.
- No final subject evaluation accuracy is claimed.

## Next Proposed Milestone

Implement the training CLI and model serialization only after review approval.
