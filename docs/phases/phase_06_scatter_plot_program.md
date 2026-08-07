# Phase 06 Scatter Plot Program

## Objective

Implement the mandatory `scatter_plot.py DATASET [--save PATH]` program and answer the subject question:

```text
What are the two features that are similar?
```

This project interprets similar as the eligible numerical feature pair with the strongest absolute manual Pearson correlation. The signed correlation is preserved because both positive and inverse linear relationships indicate redundancy.

## Files Created

- `src/dslr/houses.py`
- `src/dslr/scatter.py`
- `tests/test_houses.py`
- `tests/test_scatter.py`
- `docs/phases/phase_06_scatter_plot_program.md`
- `docs/FEATURE_SELECTION.md`
- `tests/fixtures/scatter_known_answer.csv`
- `tests/fixtures/scatter_missing_values.csv`
- `tests/fixtures/scatter_constant_feature.csv`
- `tests/fixtures/scatter_no_house_column.csv`
- `tests/fixtures/scatter_missing_house.csv`
- `tests/fixtures/scatter_one_house.csv`
- `tests/fixtures/scatter_no_numeric_features.csv`
- `tests/fixtures/scatter_index_only.csv`
- `tests/fixtures/scatter_insufficient_pairs.csv`
- `tests/fixtures/scatter_tie.csv`
- `tests/fixtures/scatter_malformed_numeric.csv`
- `tests/fixtures/scatter_unknown_houses.csv`

## Files Modified

- `scatter_plot.py`
- `src/dslr/histogram.py`
- `src/dslr/__init__.py`
- `tests/test_cli.py`
- `tests/test_plotting.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

## Shared House Module

`src/dslr/houses.py` centralizes:

- `HOUSE_COLUMN = "Hogwarts House"`
- `CANONICAL_HOUSE_ORDER = ("Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin")`
- `extract_house_labels(dataset, minimum_houses=2)`

The helper requires the target column, rejects missing labels, returns canonical known labels first, preserves first-seen unknown labels afterward, returns an immutable tuple, imports no Matplotlib or NumPy, and performs no plotting.

## Histogram Refactor

`src/dslr/histogram.py` now imports shared house constants and extraction. Histogram-specific grouping, ECDF distance, ranking, bins, and rendering remain in the histogram module.

Regression result is unchanged:

- Selected histogram course: `Care of Magical Creatures`
- Score: `0.06356550894919492`
- Runner-up: `Arithmancy`

## Dependency Versions

- Python `3.12.3`
- NumPy `2.5.1`
- Matplotlib `3.11.1`

No new dependencies were added.

## Lazy Pyplot And Backend Policy

Scatter rendering imports `matplotlib.pyplot` only through `import_pyplot()` from `src/dslr/plotting.py`. Analysis and `--help` do not import pyplot.

Production code does not call `matplotlib.use(...)`, `pyplot.switch_backend(...)`, or equivalent backend-changing APIs. Tests and headless validation use `MPLBACKEND=Agg` externally.

## Public API

- `DEFAULT_SCATTER_EXCLUDED_COLUMNS`
- `MIN_PAIRED_POINTS`
- `FeaturePairSimilarity`
- `ScatterAnalysis`
- `select_scatter_columns(dataset, excluded=None)`
- `extract_paired_points_by_house(dataset, x_feature, y_feature, houses)`
- `manual_pearson_correlation(x_values, y_values)`
- `calculate_pair_similarity(dataset, x_feature, y_feature)`
- `rank_feature_pairs(dataset)`
- `select_most_similar_pair(dataset)`
- `analyze_scatter_dataset(dataset)`
- `analyze_scatter_file(path)`
- `create_scatter_figure(analysis)`
- `render_scatter(analysis, save_path=None)`
- `format_scatter_report(analysis, saved_path=None)`
- `create_scatter(path, save_path=None)`

## Candidate And Pairing Policy

Candidates start from `Dataset.detect_numeric_columns()` and exclude `Index` and `Hogwarts House`. Metadata and all-missing columns are ignored by numeric detection. Source feature order is preserved.

Rows are used for a pair only when both feature values are present and finite. Missing paired observations are skipped, never converted to zero. Constant-feature pairs and pairs with fewer than two paired observations are ineligible.

This is not final model feature selection.

## Manual Pearson Formula

Pearson correlation is calculated manually:

```text
mean_x = sum(x) / n
mean_y = sum(y) / n
numerator = sum((x_i - mean_x) * (y_i - mean_y))
denominator = sqrt(sum((x_i - mean_x)^2) * sum((y_i - mean_y)^2))
r = numerator / denominator
```

The implementation uses explicit loops, rejects invalid/non-finite values, rejects bool and strings, rejects constant x or y sequences, and clamps only tiny floating-point drift outside `[-1, 1]`.

## Ranking Rule

Every unordered pair is generated once in source-feature order. Ranking uses descending `abs(correlation)`, while retaining the signed correlation. Exact ties preserve original pair-generation order.

## Plot Structure

`create_scatter_figure()` returns one Figure with one Axes. It plots one scatter series per house in deterministic house order using Matplotlib's default color cycle. It uses complete feature names for axes, includes both feature names and signed Pearson correlation in the title, includes a legend, applies a light grid, and calls `tight_layout()`.

`render_scatter()` calls `show()` exactly once without a save path, never calls `show()` when saving, closes figures on both paths, creates nested output directories for requested paths, and removes partial output on expected save failure.

## CLI Behavior

`scatter_plot.py` implements:

```bash
python3 scatter_plot.py DATASET [--save PATH]
```

Exit codes:

- `0`: success
- `1`: expected DSLR or visualization error
- `2`: argparse usage error

The remaining unfinished scripts remain placeholders with exit code `64`:

- `pair_plot.py`
- `logreg_train.py`
- `logreg_predict.py`

## Fixture Results

`scatter_known_answer.csv` ranks `Similar A` / `Similar B` first with correlation `1.0` and `8` paired observations. The fixture also contains a perfect inverse feature to confirm signed negative correlations are retained and absolute correlation is used for ranking.

## Real Dataset Validation

Exact eligible feature names:

```text
Arithmancy
Astronomy
Herbology
Defense Against the Dark Arts
Divination
Muggle Studies
Ancient Runes
History of Magic
Transfiguration
Potions
Care of Magical Creatures
Charms
Flying
```

Eligible feature count: `13`

Evaluated unordered pair count: `78`

House labels:

```text
Gryffindor
Hufflepuff
Ravenclaw
Slytherin
```

Top 10 ranked real pairs:

| Rank | X feature | Y feature | Signed correlation | Absolute correlation | Paired count |
|---:|---|---|---:|---:|---:|
| 1 | Astronomy | Defense Against the Dark Arts | -0.999999999999999 | 0.999999999999999 | 1537 |
| 2 | History of Magic | Flying | -0.896283424888277 | 0.896283424888277 | 1557 |
| 3 | Transfiguration | Flying | -0.873672605002140 | 0.873672605002140 | 1566 |
| 4 | History of Magic | Transfiguration | 0.849202717646187 | 0.849202717646187 | 1523 |
| 5 | Muggle Studies | Charms | 0.847607031393480 | 0.847607031393480 | 1565 |
| 6 | Herbology | Charms | 0.746614078857202 | 0.746614078857202 | 1567 |
| 7 | History of Magic | Potions | 0.602210805894287 | 0.602210805894287 | 1529 |
| 8 | Astronomy | Muggle Studies | -0.578511284102264 | 0.578511284102264 | 1533 |
| 9 | Defense Against the Dark Arts | Muggle Studies | 0.576553051610411 | 0.576553051610411 | 1534 |
| 10 | Muggle Studies | Ancient Runes | 0.569814403674500 | 0.569814403674500 | 1530 |

Selected pair:

- X: `Astronomy`
- Y: `Defense Against the Dark Arts`
- Signed correlation: `-0.9999999999999987`
- Absolute correlation: `0.9999999999999987`
- Paired observations: `1537`

Per-house paired counts:

- Gryffindor: `317`
- Hufflepuff: `506`
- Ravenclaw: `426`
- Slytherin: `288`

Runner-up:

- Pair: `History of Magic` / `Flying`
- Signed correlation: `-0.8962834248882773`
- Paired observations: `1557`

Supporting validation evidence: `Defense Against the Dark Arts` is approximately `-0.01 * Astronomy` for the paired real observations.

## PNG Validation

Fixture PNG:

- Path: `/tmp/dslr_scatter_fixture.png`
- Size: `36066` bytes
- Regular file: yes
- Non-empty: yes
- PNG signature: `89504e470d0a1a0a`
- Outside repository: yes

Real PNG:

- Path: `/tmp/dslr_scatter_real.png`
- Size: `72408` bytes
- Regular file: yes
- Non-empty: yes
- PNG signature: `89504e470d0a1a0a`
- Outside repository: yes

## Tests

- Full unittest count: `282`
- House tests: `14`
- Scatter tests: `35`
- Modified existing test files: `3` (`tests/test_cli.py`, `tests/test_plotting.py`, `tests/test_histogram.py` via histogram regression coverage already present)

Coverage includes house extraction, feature selection, paired extraction, manual Pearson, pair ranking, real data validation, figure structure, rendering paths, CLI success/errors, lazy pyplot behavior, placeholder regressions, histogram house-order regression, and forbidden shortcut audits.

## Commands Run

Validation commands include full unittest discovery, focused suites for house, scatter, histogram, plotting, describe, statistics, and CSV loader, Makefile targets, system-Python help commands, fixture and real scatter PNG generation, expected error commands, placeholder regressions, py_compile, structured real-data probe, SHA-256 checks, generated-output checks, `git diff --check`, `git status --short --untracked-files=all`, `make clean`, and post-clean test/diff reruns.

## Initial Failures And Corrections

- Initial scatter import-safety assertion checked the same test process after previous rendering tests had already imported `matplotlib.pyplot`. It was corrected to use a fresh subprocess.
- A parallel metadata probe checked `/tmp/dslr_scatter_real.png` before the real save command completed. The metadata check was rerun after completion and recorded the correct file size/signature.

## Known Limitations

- `pair_plot.py` is still a placeholder.
- Final classifier feature selection is not frozen.
- Preprocessing, gradient descent, one-vs-rest logistic regression, model serialization, prediction, `weights.json`, and `houses.csv` are not implemented.

## Next Proposed Milestone

Milestone 7 - mandatory pair plot program, pending review and approval.
