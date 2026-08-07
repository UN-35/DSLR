# Phase 03 Manual Statistics

## Objective

Implement the reusable manual descriptive-statistics foundation required by the Version 5 subject, without wiring it into `describe.py` yet.

## Files Created

- `src/dslr/statistics.py`
- `tests/test_statistics.py`
- `docs/phases/phase_03_manual_statistics.md`

## Files Modified

- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

No root CLI scripts, datasets, subject files, plots, preprocessing modules, model modules, or prediction files were modified.

## Public Statistics API

`src/dslr/statistics.py` exports:

- `manual_count(values) -> int`
- `manual_sum(values) -> float`
- `manual_mean(values) -> float | None`
- `manual_std(values) -> float | None`
- `manual_min(values) -> float | None`
- `manual_max(values) -> float | None`
- `manual_quantile(values, probability) -> float | None`
- `summarize(values) -> DescriptiveStatistics`

`DescriptiveStatistics` is a frozen dataclass with the eight mandatory describe fields in order:

- `count`
- `mean`
- `std`
- `minimum`
- `q1`
- `median`
- `q3`
- `maximum`

The object contains no display, CSV, plotting, preprocessing, or machine-learning behavior.

## Input Contract

Public functions accept iterables containing `int`, `float`, and `None`. `None` represents a missing value and is ignored. Non-missing values are converted to finite `float` values during explicit validation.

Rejected values raise `StatisticsError`:

- `bool`
- strings, including numeric-looking strings
- `NaN`
- positive or negative infinity
- unsupported objects
- invalid quantile probabilities

Messages include useful context such as the offending value, position, type, or probability. Normal validation failures are not exposed as raw `TypeError`, `ValueError`, `OverflowError`, `IndexError`, or `ZeroDivisionError`.

## Error Hierarchy

`StatisticsError` derives from `DSLRError`. Dataset and model exception hierarchies were preserved.

## Manual Algorithms

- Count uses an explicit loop and counter over validated non-missing values.
- Sum uses an explicit loop and accumulator.
- Mean uses `total / count` after manual accumulation.
- Sample standard deviation uses two passes over validated values:

```text
sqrt(sum((x - mean)^2) / (n - 1))
```

The `n - 1` denominator applies Bessel's correction because the mandatory describe table conventionally reports sample standard deviation. Empty and one-value inputs return `None` for standard deviation.

- Minimum and maximum track whether the first valid value has been encountered, then compare each later value in explicit loops.

## Quartile Policy

Quantiles sort a copied validated list and use linear interpolation:

```text
position = (n - 1) * probability
lower_index = floor(position)
upper_index = ceil(position)
result = lower_value + fraction * (upper_value - lower_value)
```

This policy was selected because the subject requires quartiles but does not define an interpolation method. It gives endpoint behavior where probability `0.0` equals the manual minimum and probability `1.0` equals the manual maximum.

Empty inputs return `None` for mean, standard deviation, minimum, quantiles, and maximum. One-value inputs return that value for mean, minimum, q1, median, q3, and maximum, while standard deviation remains `None`.

## Generator And Mutation Guarantees

`summarize()` materializes and validates the iterable once, so one-shot generators are supported safely. Public functions sort only copied validated values when quantiles are needed. Caller-owned lists are not mutated.

## Prohibited Functions And Imports

`src/dslr/statistics.py` does not import:

- NumPy
- pandas
- Python `statistics`
- scipy
- scikit-learn
- Matplotlib
- seaborn

It does not call shortcut functions for the required work, including direct calls to `len`, `sum`, `min`, or `max`, and does not call prohibited statistical attributes such as `count`, `mean`, `std`, `median`, `percentile`, `quantile`, `describe`, or `fsum`.

## AST Audit

`tests/test_statistics.py` parses `src/dslr/statistics.py` with `ast` and checks imports and call nodes. The audit intentionally examines syntax-level calls instead of docstrings or comments, so manual API names such as `manual_count` and `manual_quantile` are allowed.

## Hand-Calculated Test Cases

The statistics suite uses independent expected values for:

- `[1, 2, 3, 4, 5]`
- `[1, 2, 3, 4]`
- `[-1, -5, -3]`
- `[1, None, 3, None]`
- duplicate values
- repeated constants
- decimals
- mixed `int` and `float` values
- tuples
- generators
- empty inputs
- all-missing inputs
- one-value and two-value inputs
- endpoint and quartile probabilities
- input mutation safety
- frozen summary objects
- deterministic repeated calls
- invalid values and invalid probabilities

## Real DSLR Smoke Results

Read-only checks through `load_csv()` and `numeric_values("Index")`:

| Dataset | Count | Mean | Std | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train Index | 1600 | 799.5 | 462.0245303732981 | 0.0 | 399.75 | 799.5 | 1199.25 | 1599.0 |
| Test Index | 400 | 199.5 | 115.61430130683084 | 0.0 | 99.75 | 199.5 | 299.25 | 399.0 |

A training course column containing missing source cells, `Arithmancy`, was also summarized after `numeric_values()` skipped missing cells. The summary count is `1566`.

No source dataset is modified. No test target labels are inspected or inferred. No final model feature decision is made.

## Tests

- Total unittest count: 117.
- New statistics tests: 43.
- Earlier 73 Milestone 1 and Milestone 2 tests still pass.
- `tests/test_errors.py` includes the new `StatisticsError` hierarchy check.

## Commands Run

- `python3 -m unittest discover -s tests -v`
- `python3 -m unittest tests.test_statistics -v`
- `make test`
- `make check`
- `python3 describe.py --help`
- `python3 histogram.py --help`
- `python3 scatter_plot.py --help`
- `python3 pair_plot.py --help`
- `python3 logreg_train.py --help`
- `python3 logreg_predict.py --help`
- `python3 -m py_compile ...`
- fresh-process manual smoke probe
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`
- `git status --short --untracked-files=all`
- generated-output absence check
- `make clean`
- post-clean `python3 -m unittest discover -s tests -v`
- post-clean `git diff --check`

## Validation Results

- Unittest discovery: passed, 117 tests.
- Statistics-only tests: passed, 43 tests.
- `make test`: passed.
- `make check`: passed.
- CLI help checks: passed.
- `py_compile`: passed.
- Fresh-process smoke probe: passed.
- `git diff --check`: passed.
- Matplotlib remains uninstalled and unnecessary for tests.

Input hashes:

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Known Limitations

- `describe.py` remains a placeholder and does not print the mandatory table.
- No table formatting exists.
- No plotting exists.
- No feature selection, preprocessing, training, prediction, or model serialization exists.

## Scope Confirmation

No descriptive table output was implemented. No plotting or machine-learning work was performed. No model features were selected. No `weights.json`, `houses.csv`, or generated plot files were created.

## Next Proposed Milestone

Milestone 4 - integrate the manual statistics foundation into `describe.py` and implement the mandatory describe output.
