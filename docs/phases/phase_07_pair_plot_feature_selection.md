# Phase 07 - Pair Plot And Feature Selection

## Objective

Milestone 7 implements the mandatory `pair_plot.py` program and answers the subject question: from the visualization, which features will be used for logistic regression?

## Files Created

- `src/dslr/feature_selection.py`
- `src/dslr/pair_plot.py`
- `tests/test_feature_selection.py`
- `tests/test_pair_plot.py`
- `docs/phases/phase_07_pair_plot_feature_selection.md`
- Pair-plot fixtures under `tests/fixtures/`

## Files Modified

- `pair_plot.py`
- `src/dslr/__init__.py`
- `src/dslr/errors.py`
- `tests/test_cli.py`
- `tests/test_errors.py`
- `tests/test_plotting.py`
- `docs/FEATURE_SELECTION.md`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

Modified existing test-file count: 3 (`tests/test_cli.py`, `tests/test_errors.py`, `tests/test_plotting.py`).

## Dependency Versions

- Python: `3.12.3`
- NumPy: `2.5.1`
- Matplotlib: `3.11.1`

Production still imports Matplotlib lazily through `import_pyplot()` and does not force a backend. Validation uses `MPLBACKEND=Agg`.

## Public APIs

Feature selection:

- `HOMOGENEITY_EXCLUSION_THRESHOLD`
- `REDUNDANCY_ABSOLUTE_CORRELATION_THRESHOLD`
- `FeatureExclusion`
- `FeatureSelectionDecision`
- `derive_model_feature_selection(dataset)`
- `validate_feature_selection(dataset, decision)`
- `selected_model_features(dataset)`

Pair plot:

- `PairPlotAnalysis`
- `analyze_pair_plot_dataset(dataset)`
- `analyze_pair_plot_file(path)`
- `create_pair_plot_figure(dataset, analysis)`
- `render_pair_plot(dataset, analysis, save_path=None)`
- `format_pair_plot_report(analysis, saved_path=None)`
- `create_pair_plot(path, save_path=None)`

## Candidate Features

The 13 real course candidates are:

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

House order is canonical: `Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin`.

## Matrix Structure

For 13 features, the real matrix is `13 x 13` with `169` Axes:

- diagonal distribution cells: `13`
- lower-triangle scatter cells: `78`
- upper-triangle evidence cells: `78`

The diagonal uses per-feature shared bins and independently normalized house distributions. The lower triangle uses paired non-missing observations grouped by house. The upper triangle shows signed manual Pearson correlation and paired observation count from the approved scatter implementation.

Long labels are wrapped deterministically with `PAIR_PLOT_LABEL_WRAP_WIDTH = 18`. Complete feature names remain visible.

## Selection Policy

Approved thresholds:

- Homogeneity exclusion threshold: `0.10`
- Redundancy absolute-correlation threshold: `0.999999`

Decision order:

1. Begin with all 13 numerical course candidates.
2. Exclude low-discrimination features using the approved histogram ECDF-distance ranking.
3. Among remaining features, exclude later features that are redundant with earlier features using the approved scatter Pearson ranking.
4. Preserve source-column order in the selected contract.

This selection uses training labels only. Prediction must later use the feature list serialized by training.

## Final Feature Contract

Selected features:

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

Exclusions:

- `Care of Magical Creatures`: low house discrimination, evidence `0.06356550894919492`
- `Arithmancy`: low house discrimination, evidence `0.06946663894999101`
- `Defense Against the Dark Arts`: redundant with `Astronomy`, evidence `0.9999999999999987`

`Astronomy` is retained because it appears earlier than `Defense Against the Dark Arts` in source-column order.

## CLI Behavior

- success: exit `0`
- expected DSLR/visualization errors: exit `1`
- argparse errors: exit `2`
- `logreg_train.py` and `logreg_predict.py` remain placeholders with exit `64`

`pair_plot.py DATASET [--save PATH]` supports interactive display and PNG save paths.

## Fixture Result

`tests/fixtures/pair_plot_known_selection.csv` proves both exclusion rules:

- selected: `Useful A`, `Useful B`
- excluded: `Homogeneous` for low discrimination, evidence `0.0`
- excluded: `Redundant A` as redundant with `Useful A`, evidence `1.0`

Fixture PNG:

- path: `/tmp/dslr_pair_plot_fixture.png`
- size: `64176` bytes
- PNG signature: `89504e470d0a1a0a`

Real PNG:

- path: `/tmp/dslr_pair_plot_real.png`
- size: `2237741` bytes
- PNG signature: `89504e470d0a1a0a`

Both files are outside the repository.

## Tests

- feature-selection tests: `11`
- pair-plot tests: `15`
- full unittest count: `308`

The tests cover threshold validation, decision ordering, broken-contract validation, real DSLR decision, pair-plot analysis failures, matrix structure, rendering, CLI behavior, import safety, PNG validation, and forbidden shortcut audits.

## Commands Run

Validation included full unittest discovery, focused suites, Makefile checks, all help commands, fixture and real pair-plot rendering, expected-error commands, placeholder regressions, py_compile, structured real-data probe, input hashes, generated-output checks, `git diff --check`, `git status --short --untracked-files=all`, `make clean`, and post-clean test reruns.

## Initial Failures And Corrections

- The first pair-plot fixture used a second useful feature that was accidentally perfectly inverse to the first useful feature. The fixture was corrected so the intended redundant feature is the only redundant exclusion.
- Malformed mixed numeric columns were initially excluded by numeric detection rather than failing. Pair-plot analysis now rejects columns that mix finite numeric values with malformed numeric text.
- One import-laziness assertion was made subprocess-based so it remains reliable in full-suite order after other plotting tests import pyplot.

## Validation Results

All final validation passed. Source PDF and dataset hashes remain unchanged.

## Known Limitations

Preprocessing, imputation, scaling, logistic regression, gradient descent, one-vs-rest classification, model serialization, prediction, `weights.json`, and `houses.csv` remain unimplemented.

## Next Proposed Milestone

Milestone 8 should implement the training data preprocessing foundation needed by `logreg_train.py`, using the frozen feature contract serialized into the future model file.
