# Phase 02 Shared CSV Loader

## Objective

Implement one reusable, strict, standard-library CSV loader for later milestones while preserving the six root scripts as clean placeholder CLIs.

## Files Created

- `src/dslr/csv_loader.py`
- `tests/test_csv_loader.py`
- `docs/phases/phase_02_shared_csv_loader.md`
- `tests/fixtures/valid_mixed.csv`
- `tests/fixtures/quoted_commas.csv`
- `tests/fixtures/missing_values.csv`
- `tests/fixtures/duplicate_headers.csv`
- `tests/fixtures/inconsistent_rows.csv`
- `tests/fixtures/header_only.csv`
- `tests/fixtures/empty.csv`
- `tests/fixtures/numeric_detection.csv`
- `tests/fixtures/malformed_numeric.csv`
- `tests/fixtures/nonfinite_numeric.csv`
- `tests/fixtures/empty_header.csv`
- `tests/fixtures/malformed_csv.csv`

## Files Modified

- `src/dslr/__init__.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

No root CLI scripts were modified.

## Dataset Object

`Dataset` is a small dataclass with:

- `headers: list[str]`
- `rows: list[dict[str, str | None]]`
- `source_path: pathlib.Path`
- `row_count` read-only property

Headers and rows preserve source-file order. Every row dictionary contains every header. Missing cells are stored as `None`; non-missing cells remain strings.

## Public API

- `load_csv(path) -> Dataset`
- `Dataset.require_column(name) -> str`
- `Dataset.get_column(name) -> list[str | None]`
- `Dataset.numeric_values(name) -> list[float]`
- `Dataset.categorical_values(name) -> list[str]`
- `Dataset.detect_numeric_columns(excluded=None) -> list[str]`
- `Dataset.validate_schema(required_columns) -> None`

`src/dslr/__init__.py` exports `Dataset` and `load_csv` while preserving all public exception exports.

## Encoding Decision

Files are opened read-only with `newline=""` and `encoding="utf-8-sig"`. This accepts normal UTF-8 and safely handles a UTF-8 BOM.

## Missing-Value Rules

A value is normalized to `None` when its trimmed value is exactly one of:

```text
""
NaN
nan
NULL
null
None
```

Rows are not removed. Values are not imputed. Non-missing strings are preserved exactly.

## Malformed-Row Policy

The loader uses `csv.reader(..., strict=True)`. It rejects:

- empty files
- missing header rows
- duplicate headers
- empty header names
- short rows
- long rows
- malformed CSV syntax
- directory paths or unreadable/undecodable files

Physical blank rows after the header are rejected because they do not match the header field count.

## Header-Only Policy

A header-only CSV is valid and loads with `row_count == 0`. `get_column()` returns an empty list and `detect_numeric_columns()` returns no columns because every column is all-missing by absence.

## Numerical-Column Definition

A column is numerical when:

- it contains at least one non-missing value
- every non-missing value parses with `float()`
- every parsed value is finite via `math.isfinite()`
- it is not excluded

`Hogwarts House` is excluded by default. `Index` is not excluded automatically at the loader level.

## Exception Mapping

- Missing path: `DatasetNotFoundError`
- Not a regular file: `DatasetFormatError`
- Empty/malformed/unreadable/undecodable CSV: `DatasetFormatError`
- Missing required column: `MissingColumnError`

Normal loader failures do not surface raw `FileNotFoundError`, `csv.Error`, `KeyError`, `IndexError`, or `ValueError`.

## Test Fixtures

Fixtures cover mixed data, UTF-8 text, quoted commas, escaped quotes, all supported missing tokens, duplicate headers, inconsistent rows, header-only files, empty files, malformed numeric strings, non-finite numeric strings, empty header names, malformed CSV syntax, all-missing columns, and stable column order.

## Real-Dataset Smoke Results

Read-only probe:

```text
train rows: 1600
test rows: 400
header count: 19
detected numerical columns: Index, Arithmancy, Astronomy, Herbology, Defense Against the Dark Arts, Divination, Muggle Studies, Ancient Runes, History of Magic, Transfiguration, Potions, Care of Magical Creatures, Charms, Flying
train target non-missing count: 1600
test target missing count: 400
```

Both real datasets detect exactly 14 numerical columns. The source file hashes remain unchanged.

## Commands Run

- `python3 -m unittest discover -s tests -v`
- `make test`
- `make check`
- `python3 describe.py --help`
- `python3 histogram.py --help`
- `python3 scatter_plot.py --help`
- `python3 pair_plot.py --help`
- `python3 logreg_train.py --help`
- `python3 logreg_predict.py --help`
- `python3 -m py_compile ...`
- read-only real-dataset probe
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`
- `git status --short --untracked-files=all`
- `make clean`
- post-clean `python3 -m unittest discover -s tests -v`
- post-clean `git diff --check`

## Validation Results

- Total unittest count: 73.
- New loader tests: 50.
- Existing Milestone 1 tests still pass: 23.
- `make test`: passed.
- `make check`: passed.
- `py_compile`: passed.
- `git diff --check`: passed.
- Matplotlib remains unnecessary and uninstalled.

Input hashes:

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Known Limitations

- The root scripts still do not load datasets.
- No table formatting or descriptive statistics exist.
- No model feature list has been selected.
- No preprocessing, training, prediction, plotting, or model serialization exists.

## Scope Confirmation

No descriptive statistics were implemented. No model feature selection was performed. No preprocessing or machine-learning algorithm was implemented. No `weights.json`, `houses.csv`, or generated plot files were created.

## Next Proposed Milestone

Milestone 3 - Manual statistics foundation.
