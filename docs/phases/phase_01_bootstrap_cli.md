# Phase 01 Bootstrap CLI

## Objective

Create the exact mandatory root program names and a lightweight Python package skeleton without implementing statistics, plotting, CSV loading, preprocessing, logistic regression, training, prediction, feature selection, or model serialization.

## Files Created

- `describe.py`
- `histogram.py`
- `scatter_plot.py`
- `pair_plot.py`
- `logreg_train.py`
- `logreg_predict.py`
- `src/__init__.py`
- `src/dslr/__init__.py`
- `src/dslr/cli.py`
- `src/dslr/errors.py`
- `tests/__init__.py`
- `tests/fixtures/.gitkeep`
- `tests/test_cli.py`
- `tests/test_errors.py`
- `assets/plots/.gitkeep`
- `requirements.txt`
- `Makefile`
- `.gitignore`

## Package And Import Strategy

The six required root scripts insert the repository-local `src/` directory into `sys.path` at runtime. This allows commands such as `python3 describe.py --help` to work directly from the repository root without package installation or `PYTHONPATH` setup.

`src/dslr/cli.py` contains only argparse helpers and placeholder reporting. It does not import NumPy or Matplotlib and does not open datasets.

## CLI Matrix

| Script | Contract | Placeholder output behavior |
|---|---|---|
| `describe.py` | `python3 describe.py DATASET` | Parses args, prints pending message to stderr, exits 64 |
| `histogram.py` | `python3 histogram.py DATASET [--save PATH]` | Parses args, prints pending message to stderr, exits 64 |
| `scatter_plot.py` | `python3 scatter_plot.py DATASET [--save PATH]` | Parses args, prints pending message to stderr, exits 64 |
| `pair_plot.py` | `python3 pair_plot.py DATASET [--save PATH]` | Parses args, prints pending message to stderr, exits 64 |
| `logreg_train.py` | `python3 logreg_train.py DATASET [--output PATH]` | Parses args, prints pending message to stderr, exits 64 |
| `logreg_predict.py` | `python3 logreg_predict.py DATASET WEIGHTS [--output PATH]` | Parses args, prints pending message to stderr, exits 64 |

Help commands exit 0 before placeholder behavior.

Default future output paths:

- `logreg_train.py --output`: `weights.json`
- `logreg_predict.py --output`: `houses.csv`

## Placeholder Behavior

The deterministic placeholder exit code is `64`. Placeholder execution never creates `weights.json`, `houses.csv`, plot files, or any model output.

The message format is:

```text
<script>: implementation pending for a later milestone.
```

## Dependency Declaration

`requirements.txt` contains only:

```text
numpy>=1.20
matplotlib>=3.5
```

No dependencies were installed in this milestone. Matplotlib remains absent in the current environment, and all CLI help/tests still pass because imports are lazy/not yet used.

## Exception Hierarchy

`src/dslr/errors.py` defines:

- `DSLRError`
- `DatasetError`
- `DatasetNotFoundError`
- `DatasetFormatError`
- `MissingColumnError`
- `ModelError`
- `ModelFormatError`

Dataset-related exceptions derive from `DatasetError`; model-related exceptions derive from `ModelError`; all custom exceptions derive from `DSLRError`.

## Makefile Targets

- `make help`: prints available targets.
- `make install`: runs `$(PYTHON) -m pip install -r requirements.txt`; not executed in Milestone 1.
- `make cli-check`: runs `--help` for all six mandatory scripts.
- `make test`: runs standard-library unittest discovery.
- `make check`: runs `cli-check` and `test`.
- `make clean`: removes only Python cache artifacts.

## Tests Added

`tests/test_cli.py` covers:

- `--help` exit status 0 for all six scripts.
- Help text includes `usage:` and expected argument names.
- Missing required arguments exit with argparse status 2.
- Placeholder executions exit 64, report pending implementation, create no generated outputs, and produce no traceback.
- Root module imports do not execute `main()`.

`tests/test_errors.py` covers:

- Public exception imports.
- Dataset/model hierarchy relationships.
- Message preservation when caught through `DSLRError`.

## Commands Run

- `python3 describe.py --help`
- `python3 histogram.py --help`
- `python3 scatter_plot.py --help`
- `python3 pair_plot.py --help`
- `python3 logreg_train.py --help`
- `python3 logreg_predict.py --help`
- `python3 -m unittest discover -s tests -v`
- `python3 describe.py data/dataset_train.csv`
- `python3 logreg_predict.py data/dataset_test.csv weights.json`
- `make help`
- `make cli-check`
- `make test`
- `make check`
- `python3 -m py_compile ...`
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`
- `git status --short --untracked-files=all`
- `make clean`

## Validation Results

- Unittest count: 23.
- Placeholder exit code: 64.
- All six help commands pass.
- `make cli-check`, `make test`, and `make check` pass.
- `py_compile` passes.
- `git diff --check` passes.
- Subject and dataset SHA-256 hashes remain unchanged.

## Known Limitations

- All six root programs are placeholders.
- No data loading, statistics, plotting, training, prediction, or model serialization is implemented.
- Matplotlib is declared but not installed in the current environment.

## Scope Confirmation

No algorithm was implemented. No project dependency was installed. The verified subject PDF and datasets were not modified.

## Next Proposed Milestone

Milestone 2 - Shared CSV loader.
