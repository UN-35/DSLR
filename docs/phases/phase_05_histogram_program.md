# Phase 05 Histogram Program

## Objective

Implement the mandatory `histogram.py DATASET` program that answers:

```text
Which Hogwarts course has a homogeneous score distribution between all four houses?
```

The implementation ranks all eligible numerical course columns by a manual average pairwise ECDF maximum-distance score and renders the selected course with shared histogram bins.

## Files Created

- `src/dslr/histogram.py`
- `src/dslr/plotting.py`
- `tests/test_histogram.py`
- `tests/test_plotting.py`
- `docs/phases/phase_05_histogram_program.md`
- `tests/fixtures/histogram_basic.csv`
- `tests/fixtures/histogram_missing.csv`
- `tests/fixtures/histogram_no_numeric_features.csv`
- `tests/fixtures/histogram_index_only.csv`
- `tests/fixtures/histogram_missing_target.csv`
- `tests/fixtures/histogram_two_houses.csv`
- `tests/fixtures/histogram_malformed_numeric.csv`
- `tests/fixtures/histogram_constant.csv`
- `.venv/` local environment, ignored by Git

## Files Modified

- `histogram.py`
- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_cli.py`
- `tests/test_errors.py`
- `Makefile`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

No scatter plot, pair plot, preprocessing, model, prediction, or metric modules were created.

## Dependency Environment

A local `.venv` was created and only `requirements.txt` was installed into it. Direct project requirements remain:

```text
numpy>=1.20
matplotlib>=3.5
```

Installed runtime versions:

- Python `3.12.3`
- NumPy `2.5.1`
- Matplotlib `3.11.1`

Matplotlib dependencies installed transitively by Matplotlib include `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `packaging`, `pillow`, `pyparsing`, `python-dateutil`, and `six`.

## Public API

- `TARGET_COLUMN`
- `DEFAULT_HISTOGRAM_EXCLUDED_COLUMNS`
- `DEFAULT_HISTOGRAM_BIN_COUNT`
- `HOUSE_ORDER`
- `PairwiseHouseDistance`
- `CourseHistogramAnalysis`
- `HistogramAnalysisReport`
- `select_histogram_columns(dataset, excluded=None)`
- `ecdf_max_distance(sample_a, sample_b)`
- `shared_histogram_bins(values_by_house, bin_count=20)`
- `analyze_histogram_dataset(dataset, columns=None)`
- `analyze_histogram_file(path)`
- `create_histogram_figure(analysis, house_order, bin_count=20)`
- `render_histogram(analysis, house_order, output_path=None, bin_count=20)`
- `format_histogram_report(report)`
- `create_histogram(path, output_path=None)`
- `import_pyplot()`

## Feature Policy

Histogram candidates start from `Dataset.detect_numeric_columns()`, then exclude:

- `Index`
- `Hogwarts House`

Non-numerical metadata is ignored by numeric detection. This is visualization analysis only, not final logistic-regression feature selection.

## ECDF Distance

`ecdf_max_distance()` implements the two-sample maximum ECDF distance manually:

1. Sort copied samples.
2. Walk both sorted lists in value order.
3. Update both empirical CDFs at each observed value.
4. Track the largest absolute CDF difference.

No SciPy, scikit-learn, pandas, or NumPy statistic is used for this score.

## Ranking Method

For each eligible course:

1. Group finite non-missing values by house.
2. Require samples for all four houses.
3. Compute the six pairwise ECDF maximum distances.
4. Average the six distances manually.
5. Sort ascending by average distance, with source-column order as the tie-breaker.

Lower score means more homogeneous distributions.

## Shared Histogram Bins

Rendering uses one shared set of equal-width bin edges across all four house samples for the selected course. Constant-valued data expands to a small visible range. The default bin count is `20`, producing `21` bin edges.

For the real selected course, the exact bin edges are:

```text
-3.313675764124
-2.995164687223
-2.676653610322
-2.358142533421
-2.039631456520
-1.721120379619
-1.402609302718
-1.084098225817
-0.765587148916
-0.447076072014
-0.128564995113
0.189946081788
0.508457158689
0.826968235590
1.145479312491
1.463990389392
1.782501466293
2.101012543194
2.419523620096
2.738034696997
3.056545773898
```

Each house is normalized independently with per-sample weights that sum to approximately `1.0`; normalization does not use the combined sample count. Missing values are skipped before plotting and are not converted to zero.

## Lazy Matplotlib

`src/dslr/plotting.py` provides `import_pyplot()`, a small lazy import helper. It imports `matplotlib.pyplot` only when plotting is requested, converts expected missing Matplotlib imports to `PlottingDependencyError`, and tells the user to run `make install`.

Importing `dslr`, `dslr.plotting`, `dslr.histogram`, or root `histogram.py` does not import `matplotlib.pyplot`, create figures, print output, or create files.

## Backend Policy

Production code does not call `matplotlib.use(...)`, `pyplot.switch_backend(...)`, or any equivalent backend-changing operation. Automated tests and scripted PNG validation use `MPLBACKEND=Agg` externally. Interactive execution without `--save` remains able to use the normal environment backend.

`import_pyplot()` sets only `MPLCONFIGDIR=/tmp/dslr_matplotlib_config` before the lazy Matplotlib import so Matplotlib can write its config/cache in the restricted execution environment.

## Figure Contract

`create_histogram_figure()` returns a Matplotlib `Figure` with exactly one Axes. The title contains the complete selected course name and homogeneity score. The x-axis label is `Score`; the y-axis label is `Proportion`. The legend labels are exactly:

```text
Gryffindor
Hufflepuff
Ravenclaw
Slytherin
```

The histogram is not stacked. `create_histogram_figure()` does not call `show()` and does not save files. `render_histogram()` shows exactly once without a save path, never shows when saving, and closes the figure on both paths. Failed saves remove partial output created by that failed save. Nested output directories are created for requested save paths.

## CLI Behavior

`histogram.py` now implements:

```bash
.venv/bin/python histogram.py DATASET
.venv/bin/python histogram.py DATASET --save PATH
```

Ordinary `python3 histogram.py --help` works without global Matplotlib because help does not render a plot.

Exit codes:

- `0`: analysis and rendering succeeded
- `1`: expected project input or histogram error
- `2`: argparse usage error

The command prints the ranked analysis to stdout. With `--save PATH`, it writes a PNG to the requested path. Without `--save`, it displays the Matplotlib figure.

## Real Training Ranking

The result is calculated from `data/dataset_train.csv`; it is not hardcoded in implementation code.

| Rank | Course | Average pairwise ECDF distance |
|---:|---|---:|
| 1 | Care of Magical Creatures | 0.063565508949 |
| 2 | Arithmancy | 0.069466638950 |
| 3 | Transfiguration | 0.522850551058 |
| 4 | Divination | 0.524216882963 |
| 5 | Muggle Studies | 0.532460225124 |
| 6 | History of Magic | 0.534792752435 |
| 7 | Potions | 0.580447767219 |
| 8 | Herbology | 0.664566088186 |
| 9 | Ancient Runes | 0.668621194705 |
| 10 | Defense Against the Dark Arts | 0.672679547032 |
| 11 | Astronomy | 0.674476207177 |
| 12 | Flying | 0.699124544794 |
| 13 | Charms | 0.838669443021 |

Selected course:

- `Care of Magical Creatures`
- score `0.063565508949`

Runner-up:

- `Arithmancy`
- score `0.069466638950`

Selected-course house sample counts:

- Gryffindor: `323`
- Hufflepuff: `515`
- Ravenclaw: `431`
- Slytherin: `291`

## PNG Validation

Fixture command:

```bash
MPLBACKEND=Agg .venv/bin/python histogram.py tests/fixtures/histogram_basic.csv --save /tmp/dslr_histogram_fixture.png
```

Validation:

- File exists: yes
- Regular file: yes
- Non-empty: yes
- Size: `34166` bytes
- PNG signature: `89504e470d0a1a0a`
- Path is outside the repository

Real training command:

```bash
MPLBACKEND=Agg .venv/bin/python histogram.py data/dataset_train.csv --save /tmp/dslr_histogram_real.png
```

Validation:

- File exists: yes
- Regular file: yes
- Non-empty: yes
- Size: `44790` bytes
- PNG signature: `89504e470d0a1a0a`
- Path is outside the repository

## Tests

- Total unittest count: `233`
- Histogram tests: `47`
- Plotting tests: `7`
- Modified existing test files: `2` (`tests/test_cli.py`, `tests/test_errors.py`)
- Previous Milestone 4 tests still pass under full discovery.

Coverage includes ECDF distance, shared bins, feature selection, missing values, target errors, insufficient houses, malformed numeric values through explicit columns, deterministic ranking, one-Axes figure creation, axis labels, legend labels, same-bin verification, independent normalization, show/save branching, close guarantees, partial-save cleanup, PNG rendering, CLI success/error behavior, real train ranking, lazy plotting imports, plotting dependency errors, and forbidden dependency/backend auditing.

## Makefile Update

`Makefile` now defaults `PYTHON` to `.venv/bin/python` and `install` creates `.venv` before installing `requirements.txt`.

## Commands Run

- `python3 -m venv .venv`
- `.venv/bin/python -m pip install -r requirements.txt` (sandboxed attempt failed due DNS; rerun with approved network access succeeded)
- `.venv/bin/python -m unittest tests.test_histogram -v`
- `.venv/bin/python -m unittest discover -s tests -v`
- `.venv/bin/python histogram.py data/dataset_train.csv --save /tmp/dslr_histogram_validation.png`
- `python3 histogram.py --help`
- dependency version probes
- PNG signature/size probe
- real ranking structured probe

Additional final validation commands are recorded in the final Milestone 5 report.

## Validation Results

Focused histogram and plotting tests pass. Full unittest discovery passes with `233` tests. Real training data selects `Care of Magical Creatures`. The generated PNGs are valid. Input hashes remain unchanged.

Input hashes:

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Known Limitations

- The scatter plot and pair plot are still placeholders.
- No final model feature selection has been performed.
- No preprocessing, training, prediction, model serialization, or accuracy validation exists.

## Scope Confirmation

No Milestone 6 work was started. No machine-learning implementation was added. No `weights.json`, `houses.csv`, or repository plot artifact was created.

## Verification Pass Corrections

The focused completion pass added the previously missing `src/dslr/plotting.py` and `tests/test_plotting.py`, removed production backend forcing from histogram rendering, added `PlottingDependencyError` and `VisualizationError`, added `create_histogram_figure()`, changed histogram rendering from counts to independently normalized proportions, and expanded tests to prove the rendering contract.

## Next Proposed Milestone

Milestone 6 - mandatory scatter plot program, pending review and approval.
