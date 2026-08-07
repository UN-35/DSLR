# DSLR - Data Science x Logistic Regression

This repository contains the complete mandatory 42 DSLR project for the Harry
Potter student dataset plus optional bonus extensions. It provides the required
data-analysis programs, visualizations, logistic-regression training, and
prediction workflow without using forbidden high-level statistics or
machine-learning libraries.

The implementation is intentionally explicit: descriptive statistics, Pearson
correlation, preprocessing, binary logistic-regression math, batch gradient
descent, one-vs-rest classification, model serialization, and prediction are
implemented in project code and covered by tests.

## Mandatory Requirements Covered

- `describe.py` prints the eight required descriptive statistics.
- `histogram.py` answers which course has the most homogeneous score
  distribution between houses.
- `scatter_plot.py` answers which two features are most similar.
- `pair_plot.py` renders the course scatter matrix and freezes the model feature
  decision.
- `logreg_train.py` trains a one-vs-rest logistic-regression model and writes
  `weights.json`.
- `logreg_predict.py` loads a saved model and writes the mandatory `houses.csv`.

No hidden labels, `dataset_truth.csv`, scikit-learn, pandas, SciPy optimizers,
or ready-made model implementations are used.

## Installation

Use the repository-local virtual environment and install only the declared
requirements:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Declared runtime dependencies:

- `numpy>=1.20`
- `matplotlib>=3.5`

Matplotlib is imported lazily only when a plot is actually rendered. The help
commands work with ordinary `python3` even if Matplotlib is not globally
installed.

For headless plot generation, set `MPLBACKEND=Agg` in the command environment.
Production code does not force a Matplotlib backend.

## Required Commands

After activating the virtual environment, the six subject-style commands are:

```bash
python3 describe.py data/dataset_train.csv
python3 histogram.py data/dataset_train.csv
python3 scatter_plot.py data/dataset_train.csv
python3 pair_plot.py data/dataset_train.csv
python3 logreg_train.py data/dataset_train.csv
python3 logreg_predict.py data/dataset_test.csv weights.json
```

The visualization programs also support saving files instead of opening an
interactive window:

```bash
MPLBACKEND=Agg python3 histogram.py data/dataset_train.csv --save /tmp/dslr_hist.png
MPLBACKEND=Agg python3 scatter_plot.py data/dataset_train.csv --save /tmp/dslr_scatter.png
MPLBACKEND=Agg python3 pair_plot.py data/dataset_train.csv --save /tmp/dslr_pair.png
```

Training and prediction output paths are configurable:

```bash
python3 logreg_train.py data/dataset_train.csv --output weights.json
python3 logreg_predict.py data/dataset_test.csv weights.json --output houses.csv
```

The mandatory training optimizer remains deterministic full-batch gradient
descent. Bonus optimizers are available only when explicitly requested:

```bash
python3 logreg_train.py data/dataset_train.csv --optimizer sgd --epochs 50 --seed 42 --output /tmp/dslr_sgd_weights.json
python3 logreg_train.py data/dataset_train.csv --optimizer mini-batch --epochs 50 --seed 42 --batch-size 32 --output /tmp/dslr_minibatch_weights.json
```

Optional training diagnostics can be generated without changing training or
prediction behavior:

```bash
MPLBACKEND=Agg python3 tools/training_diagnostics.py data/dataset_train.csv --output-dir /tmp/dslr_diagnostics
```

The mandatory prediction CSV format is exactly:

```csv
Index,Hogwarts House
```

It contains one prediction row per input row, preserves the source `Index`
values when present, and writes only one of the four canonical houses:
`Gryffindor`, `Hufflepuff`, `Ravenclaw`, or `Slytherin`.

## Repository Structure

- `data/`: verified training and test CSV inputs.
- `subject/`: project subject PDF.
- `src/dslr/`: reusable implementation modules.
- `tests/`: unittest suite and small fixtures.
- `tools/forbidden_api_audit.py`: AST audit for prohibited APIs and shortcuts.
- `docs/`: phase reports, feature-selection notes, model decisions, and defense
  notes.
- Root scripts: the six mandatory project entrypoints.

## Data Loading And Describe Statistics

CSV input is loaded through `src/dslr/csv_loader.py`, preserving source row and
header order while normalizing empty cells as missing values.

The describe implementation uses only manual statistics from
`src/dslr/statistics.py`:

- count
- sum
- arithmetic mean
- sample standard deviation with denominator `n - 1`
- minimum and maximum
- linear-interpolation quantiles for `25%`, `50%`, and `75%`

Missing numerical cells are ignored. Invalid values such as strings in numerical
features, booleans, NaN, and infinity are rejected.

Bonus describe output appends additional manually calculated rows after the
mandatory eight rows:

- sample variance, using denominator `n - 1`
- range, as `Max - Min`
- IQR, as `75% - 25%`
- missing count, as dataset rows minus observed numeric values
- skewness, using the population central-moment coefficient `m3 / m2^(3/2)`

Undefined bonus values, such as skewness for constant or too-small samples, are
shown as `NaN`.

## Visualization Findings

Histogram analysis ranks course features by average pairwise two-sample ECDF
maximum distance between houses. The most homogeneous real training feature is:

- `Care of Magical Creatures`, score `0.06356550894919492`

Scatter analysis ranks unordered feature pairs by absolute manual Pearson
correlation while preserving the signed correlation. The strongest real pair is:

- `Astronomy` and `Defense Against the Dark Arts`
- signed correlation `-0.9999999999999987`

The pair plot renders all 13 numerical course candidates. Diagonal cells show
per-house distributions, lower-triangle cells show house-grouped scatter plots,
and upper-triangle cells show signed correlation evidence and paired counts.

## Final Feature Selection

The final logistic-regression feature contract is frozen from the labeled
training dataset only. The project applies these thresholds:

- homogeneity exclusion threshold: `0.10`
- redundancy absolute-correlation threshold: `0.999999`

Excluded features:

- `Care of Magical Creatures`: low house discrimination, evidence
  `0.06356550894919492`
- `Arithmancy`: low house discrimination, evidence `0.06946663894999101`
- `Defense Against the Dark Arts`: redundant with `Astronomy`, absolute
  correlation `0.9999999999999987`

The final 10 features, in source-column order, are:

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

Prediction uses the feature names stored in the model file. It never derives a
new feature selection from `dataset_test.csv`.

## Preprocessing

Preprocessing is fitted only on training rows and then stored in the model:

- selected missing values are imputed with the training-only arithmetic mean
- scaling uses training-only population z-score parameters
- the scale denominator is `n`, not `n - 1`
- a leading bias column of `1.0` is added for the intercept
- validation and test data are transformed by column name using the stored
  feature order
- extra columns are ignored and missing required model columns fail explicitly

This prevents leakage: validation and test values do not change the fitted
means, scales, or feature contract.

## Logistic Regression

Binary logistic regression follows the subject formulas:

```text
h(theta, x) = sigmoid(theta^T x)
sigmoid(z) = 1 / (1 + exp(-z))
```

The scalar sigmoid is implemented with a stable branch form so large positive or
negative logits do not overflow.

Binary cross-entropy is calculated from logits with the stable expression:

```text
max(z, 0) - y*z + log(1 + exp(-abs(z)))
```

The manual gradient is:

```text
gradient = X^T * (sigmoid(X * weights) - labels) / row_count
```

Training uses deterministic full-batch gradient descent:

- all weights start at zero
- every update uses the complete matrix
- all weights update simultaneously
- no regularization or external optimizer is used
- loss history records the initial loss and every post-update loss

Frozen training hyperparameters:

- learning rate: `0.1`
- maximum iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`

Bonus stochastic gradient descent is implemented as an optional optimizer. For
each epoch it shuffles row indices with `random.Random(seed)`, visits one row at
a time, computes that row's logistic error, and updates all weights from that
single sample.

Bonus mini-batch gradient descent is also optional. It uses the same
deterministic shuffle policy, splits rows into batches, computes the batch
gradient, updates all weights simultaneously for that batch, and includes the
final partial batch. Neither bonus optimizer is the mandatory default, and
prediction is independent of optimizer type after weights are saved.

Optional diagnostics render loss curves, convergence summaries, validation
accuracy by batch-GD checkpoint, and learned coefficient comparisons. They use
the frozen training configuration and train-only holdout validation; they do not
inspect `dataset_test.csv`.

## One-Vs-Rest Classification

The multiclass classifier trains exactly one binary model per canonical house:

1. `Gryffindor`
2. `Hufflepuff`
3. `Ravenclaw`
4. `Slytherin`

For each class, the target house is encoded as `1` and every other house as
`0`. Prediction computes one probability per class and chooses the highest
probability. Exact ties are resolved by the saved canonical class order.

One-vs-rest probabilities are independent binary classifier outputs, so they do
not need to sum to `1.0`.

## Model Format

`weights.json` is deterministic JSON. It contains everything prediction needs
without the training CSV:

- schema version
- model type
- multiclass strategy
- target and index column names
- canonical class order
- frozen feature names and order
- complete preprocessing state
- one weight vector per class
- training configuration and deterministic training metadata

The model loader fully validates schema, class order, feature contract,
preprocessing state, finite parameters, finite weights, and weight dimensions.

## Validation Results

Validation uses deterministic stratified holdout splits over `Hogwarts House`.
Preprocessing is fitted only on split-train rows, validation rows are transformed
with the split-train state, and metrics are calculated manually.

Frozen validation seeds and accuracies:

| Seed | Accuracy |
| ---: | ---: |
| 42 | 98.75% |
| 1337 | 98.125% |
| 2026 | 98.125% |

- minimum validation accuracy: `98.125%`
- mean validation accuracy: `98.3333%`
- full-training accuracy: `98.1875%`

These are local validation results on labeled training data only. Hidden test
accuracy is not measured or claimed.

## Limitations

- The mandatory workflow remains the default; bonus describe, SGD, mini-batch,
  and diagnostics paths are opt-in.
- No hidden test accuracy is available locally.
- The feature and hyperparameter decisions are project-specific, not universal
  machine-learning recommendations.
- The model is trained from the provided labeled training CSV and predicts the
  provided unlabeled test CSV structure.

## Forbidden Libraries And Shortcuts

The implementation deliberately avoids:

- pandas
- scikit-learn
- SciPy models and optimizers
- seaborn shortcuts
- Python `statistics` helpers for mandatory statistics
- ready-made logistic-regression models
- ready-made one-vs-rest classifiers
- ready-made scalers or imputers
- automatic differentiation

NumPy is used only where approved for dense arrays and matrix arithmetic in the
logistic-regression foundation.

## Verification

Run the regression suite and API audit with:

```bash
python3 -m unittest discover -s tests -v
MPLBACKEND=Agg make check
python3 tools/forbidden_api_audit.py
```

The final verified state has 450 tests passing, the forbidden API audit passing
with 27 production files scanned, and a clean Git status.

## Credits

This is an implementation of the 42 DSLR subject for this repository. The code,
tests, and documentation are written for the local project structure and do not
copy a public solution.
