# Phase 04 Describe Program

## Objective

Implement the mandatory `describe.py DATASET` program required by the Version 5 subject using the shared CSV loader and manual statistics foundation.

## Files Created

- `src/dslr/describe.py`
- `tests/test_describe.py`
- `docs/phases/phase_04_describe_program.md`
- `tests/fixtures/describe_basic.csv`
- `tests/fixtures/describe_missing.csv`
- `tests/fixtures/describe_single_value.csv`
- `tests/fixtures/describe_no_numeric_features.csv`
- `tests/fixtures/describe_index_only.csv`
- `tests/fixtures/describe_without_metadata.csv`
- `tests/fixtures/describe_long_headers.csv`
- `tests/fixtures/describe_malformed.csv`
- `tests/fixtures/describe_malformed_numeric.csv`

## Files Modified

- `describe.py`
- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `tests/test_cli.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

No visualization, preprocessing, model, prediction, or plotting modules were created.

## Subject Invocation

Required invocation:

```bash
python3 describe.py DATASET
```

`describe.py --help` remains handled by argparse and does not load a dataset.

## Architecture

The root `describe.py` is only CLI orchestration:

1. Build and parse argparse arguments.
2. Call `describe_dataset()`.
3. Print the returned table with one final newline.
4. Catch `DSLRError` at the CLI boundary and exit `1` for expected input errors.

`src/dslr/describe.py` contains describe-specific behavior:

- feature-role selection
- summary orchestration
- fixed-width table formatting

All numerical statistics come from `src/dslr/statistics.py`.

## Public API

- `DEFAULT_DESCRIBE_EXCLUDED_COLUMNS`
- `DESCRIBE_ROW_LABELS`
- `FeatureDescription`
- `select_describe_columns(dataset, excluded=None)`
- `summarize_dataset(dataset, columns=None)`
- `format_describe_table(feature_descriptions)`
- `describe_dataset(path)`

`FeatureDescription` is a frozen dataclass containing a feature name and a `DescriptiveStatistics` value.

## Feature Role Policy

For describe output:

- `Index` is excluded because it is a numerical identifier, not a data feature.
- `Hogwarts House` is excluded because it is the target.
- `First Name`, `Last Name`, `Birthday`, and `Best Hand` are non-numerical metadata and are ignored by numeric detection.
- Finite numerical columns not explicitly excluded are described.

This is describe-role handling only. It is not final logistic-regression feature selection.

## Real DSLR Describe Columns

The real train and test datasets select exactly these 13 columns in source order:

1. `Arithmancy`
2. `Astronomy`
3. `Herbology`
4. `Defense Against the Dark Arts`
5. `Divination`
6. `Muggle Studies`
7. `Ancient Runes`
8. `History of Magic`
9. `Transfiguration`
10. `Potions`
11. `Care of Magical Creatures`
12. `Charms`
13. `Flying`

## Missing Values And Statistics

Missing numerical cells are ignored by `Dataset.numeric_values()` before the manual summary is calculated. Missing values reduce `Count`; they are not converted to zero and are not imputed.

`Count` is the number of finite non-missing values. `Std` remains the sample standard deviation inherited from Milestone 3, using `n - 1`. Quartiles inherit the Milestone 3 linear interpolation policy.

## Table Formatting

The formatter uses:

- `STATISTIC_COLUMN_WIDTH = 9`
- `FEATURE_COLUMN_WIDTH = 28`
- `FEATURES_PER_BLOCK = 4`
- `COLUMN_SEPARATOR = "  "`

Features are rendered in sequential blocks of at most four. Blocks are separated by exactly one blank line. The first header cell is `Statistic`. Values are right-aligned and formatted with exactly six digits after the decimal point. Unavailable values render as `NaN`.

Long feature names are wrapped with a deterministic `textwrap` policy using the feature-column width. Words are preserved where possible, and names are not truncated or replaced with ellipses.

## CLI Exit Codes

- `0`: successful describe output
- `1`: expected DSLR input or describe error
- `2`: argparse usage error

The other five root scripts remain placeholders and still exit `64` for syntactically valid placeholder invocations.

## Error Mapping

- Missing dataset path: `DatasetNotFoundError`, reported by CLI as exit `1`
- Malformed CSV: `DatasetFormatError`, reported by CLI as exit `1`
- Missing explicit internal column request: `MissingColumnError`
- Invalid numeric content reaching numeric extraction/statistics: `DatasetFormatError` or `StatisticsError`
- No usable numerical describe features: `DescribeError`

## Golden Fixture

`tests/fixtures/describe_basic.csv`:

```csv
Index,Hogwarts House,Feature A,Feature B
0,Gryffindor,1,10
1,Hufflepuff,2,20
2,Ravenclaw,3,30
3,Slytherin,4,
```

Expected statistics:

| Feature | Count | Mean | Std | Min | 25% | 50% | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Feature A | 4 | 2.5 | 1.2909944487358056 | 1 | 1.75 | 2.5 | 3.25 | 4 |
| Feature B | 3 | 20 | 10 | 10 | 15 | 20 | 25 | 30 |

Golden CLI output SHA-256, including the final newline: `76c9cbc0bf3c8eba42eb26e9ad74970d78255645285b62af0cd0c235716dfbc9`.

## Real Train Counts

| Feature | Count |
|---|---:|
| Arithmancy | 1566 |
| Astronomy | 1568 |
| Herbology | 1567 |
| Defense Against the Dark Arts | 1569 |
| Divination | 1561 |
| Muggle Studies | 1565 |
| Ancient Runes | 1565 |
| History of Magic | 1557 |
| Transfiguration | 1566 |
| Potions | 1570 |
| Care of Magical Creatures | 1560 |
| Charms | 1600 |
| Flying | 1600 |

## Real Test Smoke Result

`data/dataset_test.csv` is describable through the same generic path. It selects the same 13 numerical course columns, excludes `Index` and `Hogwarts House`, and renders four table blocks.

## Forbidden Shortcut Audit

The existing AST audit for `src/dslr/statistics.py` still passes. A new AST audit covers `src/dslr/describe.py` and root `describe.py` for forbidden imports and statistical shortcut calls. Approved project calls such as `summarize()`, `summarize_dataset()`, `format_describe_table()`, `describe_dataset()`, `detect_numeric_columns()`, and `numeric_values()` are allowed.

## Tests

- Total unittest count: 178.
- New describe tests: 61.
- Modified existing CLI/error test files: 2 (`tests/test_cli.py`, `tests/test_errors.py`).
- Previous statistics suite still passes: 43 tests.
- Previous CSV loader suite still passes: 50 tests.

## Commands Run

- `python3 -m unittest discover -s tests -v`
- `python3 -m unittest tests.test_describe -v`
- `python3 -m unittest tests.test_statistics -v`
- `python3 -m unittest tests.test_csv_loader -v`
- `make test`
- `make check`
- `python3 describe.py --help`
- `python3 histogram.py --help`
- `python3 scatter_plot.py --help`
- `python3 pair_plot.py --help`
- `python3 logreg_train.py --help`
- `python3 logreg_predict.py --help`
- `python3 describe.py tests/fixtures/describe_basic.csv`
- `python3 describe.py data/dataset_train.csv`
- `python3 describe.py data/dataset_test.csv`
- `python3 describe.py tests/fixtures/describe_no_numeric_features.csv`
- `python3 describe.py tests/fixtures/describe_index_only.csv`
- `python3 describe.py does-not-exist.csv`
- placeholder regression commands for the remaining five scripts
- `python3 -m py_compile ...`
- fresh-process structured describe probe
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- generated-output absence check
- `git diff --check`
- `git status --short --untracked-files=all`
- `make clean`
- post-clean `python3 -m unittest discover -s tests -v`
- post-clean `git diff --check`

## Validation Results

- Unittest discovery: passed, 178 tests.
- Describe-only tests: passed, 61 tests.
- Statistics-only tests: passed, 43 tests.
- CSV-loader-only tests: passed, 50 tests.
- `make test`: passed.
- `make check`: passed.
- CLI help checks: passed.
- Describe success and expected-error commands: passed.
- Remaining placeholder scripts still exit `64`.
- `py_compile`: passed.
- `git diff --check`: passed.
- Matplotlib remains uninstalled and unnecessary.

Input hashes:

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Known Limitations

- No histogram, scatter plot, or pair plot has been implemented.
- No final classifier feature selection has been performed.
- No preprocessing, model training, prediction, or model serialization exists.

## Scope Confirmation

No visualization or machine-learning work was performed. No final model features were selected. No `weights.json`, `houses.csv`, or generated plot files were created.

## Next Proposed Milestone

Milestone 5 - first visualization program, pending review and approval.
