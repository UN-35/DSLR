# Phase 09 - Binary Logistic Regression

## Objective

Milestone 9 implements the reusable binary logistic-regression mathematics and deterministic full-batch gradient descent required by the subject annex. This is a mathematical foundation only: `logreg_train.py` and `logreg_predict.py` remain placeholders, no one-vs-rest orchestration exists, and no model file is written.

## Files Created

- `src/dslr/logistic_regression.py`
- `tests/test_logistic_regression.py`
- `docs/phases/phase_09_binary_logistic_regression.md`

## Files Modified

- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

Modified existing test-file count: 1 (`tests/test_errors.py`).

## Subject Formulas

The implementation follows the subject annex:

```text
h_theta(x) = g(theta^T x)
g(z) = 1 / (1 + e^(-z))
J(theta) = -(1 / m) sum(y log(h) + (1 - y) log(1 - h))
dJ/dtheta_j = (1 / m) sum((h - y) x_j)
```

## Public API

- `BinaryTrainingConfig`
- `BinaryLogisticRegressionResult`
- `validate_binary_training_config(config)`
- `stable_sigmoid(value)`
- `validate_design_matrix(matrix)`
- `validate_binary_labels(labels, expected_rows=None, require_both_classes=False)`
- `validate_weights(weights, expected_columns)`
- `predict_binary_logits(matrix, weights)`
- `predict_binary_probabilities(matrix, weights)`
- `binary_cross_entropy_from_logits(labels, logits)`
- `compute_binary_gradient(matrix, labels, weights)`
- `predict_binary_labels(matrix, weights, threshold=0.5)`
- `train_binary_logistic_regression(matrix, labels, config=None, initial_weights=None)`

## Immutable Models

Default training configuration:

```text
learning_rate = 0.1
max_iterations = 5000
tolerance = 1e-9
minimum_iterations = 1
```

`BinaryLogisticRegressionResult` stores immutable tuple weights, immutable tuple losses, completed iteration count, convergence flag, and final maximum absolute gradient. It stores no training matrix, source `Dataset`, or preprocessing state.

## Numerical Input Policy

Design matrices must have at least one row and one column, must be rectangular, and must contain only finite non-bool real values. Labels must be exactly `0` or `1`; training requires both classes. Weights must be finite and match the matrix column count.

The logistic module does not impute, scale, add a bias column, delete rows, or alter feature order. Milestone 8 preprocessing owns those transformations.

## Stable Sigmoid

Scalar sigmoid uses a stable branch:

```text
z >= 0: 1 / (1 + exp(-z))
z < 0:  exp(z) / (1 + exp(z))
```

Probe values:

- `sigmoid(-1000) = 0.0`
- `sigmoid(-1) = 0.2689414213699951`
- `sigmoid(0) = 0.5`
- `sigmoid(1) = 0.7310585786300049`
- `sigmoid(1000) = 1.0`

Vector prediction uses an equivalent NumPy branch and does not call `scipy.special.expit`.

## Cross-Entropy

Loss is computed from logits with the stable expression:

```text
max(z, 0) - y * z + log(1 + exp(-abs(z)))
```

Neutral loss for labels `(0, 1)` and logits `(0, 0)` is `0.6931471805599453`.

## Manual Gradient

Gradient uses the full-batch subject formula:

```text
gradient = X^T @ (sigmoid(X @ weights) - labels) / m
```

The bias column is treated like any other supplied column. The logistic layer does not add an intercept internally.

## Batch Gradient Descent

Every iteration uses the complete matrix. Default initialization is a zero vector; explicit initial weights are validated and respected. Updates are simultaneous:

```text
new_weights = weights - learning_rate * gradient
```

The initial loss is recorded first. Every later loss is recorded after a completed update, so `len(losses) == iterations_run + 1`.

Convergence is checked after `minimum_iterations` when `tolerance > 0` and absolute loss change is less than or equal to tolerance. `tolerance = 0` disables convergence and runs exactly `max_iterations`.

Expected non-finite logits, probabilities, gradients, weight updates, or losses raise `OptimizationError`.

## Hand And Gradient Checks

Hand-calculated case:

```text
X = ((1.0, 0.0), (1.0, 1.0))
y = (0.0, 1.0)
weights = (0.0, 0.0)
probabilities = (0.5, 0.5)
gradient = (0.0, -0.25)
one-step weights at learning_rate 1.0 = (0.0, 0.25)
initial loss = log(2)
```

Finite-difference check:

- analytical gradient: `(0.03886099495420883, -0.6104153996303134, -0.24268810023078338)`
- finite-difference gradient: `(0.038860994977518715, -0.6104153996711048, -0.24268810017158415)`
- maximum difference: `5.919922885233575e-11`

## Synthetic Training

Simple separable fixture:

- initial loss: `0.6931471805599453`
- final loss: `0.0038332862439655517`
- iterations: `500`
- converged: `False`

Additional tests cover nonzero-bias data, overlapping data, explicit initial weights, deterministic repeats, convergence, max-iteration termination, and non-finite update rejection.

## Preprocessing Integration

`TransformedMatrix.rows` is accepted directly. Bias-enabled matrices produce a weight vector with one bias weight plus feature weights. `add_bias=False` matrices also train with the matching column count. The logistic layer does not refit preprocessing and does not mutate preprocessing state or transformed matrices.

## Real Binary Smoke

The real-data smoke is a controlled test-only binary model:

1. Load `data/dataset_train.csv`.
2. Fit the approved Milestone 8 preprocessor.
3. Transform the full training dataset.
4. Build temporary labels: `1` for Slytherin and `0` for every other house.
5. Train one binary model.
6. Persist nothing.

This is not one-vs-rest orchestration and is not a final 98% multiclass accuracy claim.

Configuration:

```text
learning_rate = 0.1
max_iterations = 5000
tolerance = 1e-9
minimum_iterations = 10
```

Observed result:

- training rows: `1600`
- matrix columns: `11`
- positive labels: `301`
- negative labels: `1299`
- initial loss: `0.6931471805599452`
- final loss: `0.0476708417576573`
- iterations run: `5000`
- converged: `False`
- final max absolute gradient: `0.0006752756233052243`
- binary training accuracy: `0.993125`
- majority-class baseline: `0.811875`

Final 11 weights:

```text
(-3.632765064380977,
 -1.3724366550431224,
 -0.8312589668348921,
 -1.754342192598077,
 -0.291856738585793,
 -0.6195336236868964,
 -0.19196015562637608,
 0.7760206167594373,
 0.6156179131303499,
 -0.5924664885074549,
 -0.6617038324436949)
```

All weights, losses, logits, and probabilities are finite. Repeated training is deterministic.

## Forbidden Shortcut Audit

`tests/test_logistic_regression.py` parses `src/dslr/logistic_regression.py` with AST checks. It rejects external model/optimizer imports and calls from scikit-learn, SciPy, statsmodels, pandas, TensorFlow, PyTorch, JAX, XGBoost, LightGBM, `expit`, optimizer calls, framework loss functions, and model `.fit()` APIs.

Production logistic code contains no Hogwarts house-name special cases.

## Tests

- logistic-regression tests: `24`
- full unittest count: `357`

## Commands Run

Validation included environment checks, full unittest discovery, focused logistic tests, prior focused suites, Makefile checks, all help commands, logistic placeholder regressions, py_compile, structured mathematical probe, real binary smoke probe, input hashes, generated-output checks, repository checks, `make clean`, and post-clean full test/diff reruns.

## Initial Failures And Corrections

The deliberate non-finite update test initially emitted a NumPy overflow warning while still raising the expected `OptimizationError`. The update calculation now uses `numpy.errstate` so the expected failure is clean.

Full-suite import-safety validation showed that eagerly exporting the NumPy-backed logistic module from `dslr.__init__` made `import dslr.houses` import NumPy. The logistic public names now use a lazy `__getattr__` export, so lightweight submodule imports remain lightweight and direct logistic imports still work.

No valid test was weakened, skipped, or deleted.

## Validation Results

Final validation passed. Source PDF and datasets remain unchanged.

## Known Limitations

No one-vs-rest training, house encoding in production, train/validation split, model serialization, prediction CLI behavior, `weights.json`, `houses.csv`, or final multiclass accuracy exists yet.

## Next Proposed Milestone

Milestone 10 should implement one-vs-rest orchestration and training integration using this binary optimizer and the Milestone 8 preprocessing state.
