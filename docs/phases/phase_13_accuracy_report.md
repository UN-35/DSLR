# Phase 13 - Accuracy Validation And Model Freeze

## Objective

Milestone 13 validates the DSLR classifier with deterministic stratified
holdout splits and freezes the final feature contract plus training
hyperparameters. It proves the current decisions robustly reach at least 98%
validation accuracy without using `dataset_test.csv` labels or `dataset_truth.csv`.

## Files Created

- `src/dslr/validation.py`
- `tests/test_validation.py`
- `docs/phases/phase_13_accuracy_report.md`
- `docs/MODEL_DECISIONS.md`

## Files Modified

- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

No feature-selection document change was needed because the feature contract did
not change.

## Public Validation API

- `FROZEN_MODEL_FEATURES`
- `FROZEN_TRAINING_CONFIG`
- `VALIDATION_SPLIT_SEEDS`
- `VALIDATION_FRACTION`
- `VALIDATION_TARGET_ACCURACY`
- `ClassSplitCount`
- `StratifiedSplit`
- `ClassValidationMetric`
- `ConfusionMatrixRow`
- `ValidationClassifierSummary`
- `ValidationReport`
- `RobustnessReport`
- `stratified_holdout_split(dataset, seed, validation_fraction)`
- `subset_dataset(dataset, indices)`
- `evaluate_holdout(dataset, seed, config, features, validation_fraction)`
- `evaluate_csv_holdout(path, seed, config, features, validation_fraction)`
- `evaluate_robustness(dataset, seeds, config, features, validation_fraction)`
- `class_metrics(actual, predicted)`
- `confusion_matrix(actual, predicted)`
- `train_full_frozen_model(dataset_path)`

## Validation Policy

The holdout split is deterministic and stratified by `Hogwarts House`.
Validation fraction is `0.20`. Split-train and validation row indices are
disjoint and cover every source row exactly once.

The split-train dataset fits preprocessing and trains one-vs-rest classifiers.
The validation dataset is transformed using only the split-train preprocessing
state. Prediction uses saved model state and manual one-vs-rest argmax logic.

No scikit-learn, pandas, SciPy, hidden labels, `dataset_truth.csv`, or test-data
tuning is used.

## Baseline

Baseline was recorded before any tuning attempt:

- features: `Astronomy`, `Herbology`, `Divination`, `Muggle Studies`,
  `Ancient Runes`, `History of Magic`, `Transfiguration`, `Potions`, `Charms`,
  `Flying`
- learning rate: `0.1`
- max iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`
- baseline seed: `42`
- train rows: `1280`
- validation rows: `320`
- accuracy: `0.9875`

Split counts by class:

| Class | Train | Validation |
|---|---:|---:|
| Gryffindor | `262` | `65` |
| Hufflepuff | `423` | `106` |
| Ravenclaw | `354` | `89` |
| Slytherin | `241` | `60` |

Baseline per-class validation:

| Class | Correct / Total |
|---|---:|
| Gryffindor | `64 / 65` |
| Hufflepuff | `106 / 106` |
| Ravenclaw | `87 / 89` |
| Slytherin | `59 / 60` |

Baseline confusion matrix rows are actual classes and columns are canonical
prediction classes:

| Actual | Gryffindor | Hufflepuff | Ravenclaw | Slytherin |
|---|---:|---:|---:|---:|
| Gryffindor | `64` | `0` | `1` | `0` |
| Hufflepuff | `0` | `106` | `0` | `0` |
| Ravenclaw | `0` | `1` | `87` | `1` |
| Slytherin | `0` | `1` | `0` | `59` |

Baseline binary losses:

| Class | Initial Loss | Final Loss | Iterations | Converged |
|---|---:|---:|---:|---|
| Gryffindor | `0.6931471805599453` | `0.049864227473517056` | `5000` | `False` |
| Hufflepuff | `0.6931471805599453` | `0.062392567723353796` | `5000` | `False` |
| Ravenclaw | `0.6931471805599453` | `0.0731354720581846` | `5000` | `False` |
| Slytherin | `0.6931471805599453` | `0.047845699899611425` | `5000` | `False` |

Baseline training time in the probe was `1.2230989090021467` seconds.

## Robustness

No tuning was required. The baseline decisions were evaluated on three fixed
deterministic stratified seeds:

| Seed | Accuracy |
|---:|---:|
| `42` | `0.9875` |
| `1337` | `0.98125` |
| `2026` | `0.98125` |

- mean accuracy: `0.9833333333333334`
- minimum accuracy: `0.98125`

All final validation runs are at or above the required 98% target.

Per-seed per-class results:

- seed `42`: Gryffindor `64/65`, Hufflepuff `106/106`, Ravenclaw `87/89`, Slytherin `59/60`
- seed `1337`: Gryffindor `64/65`, Hufflepuff `106/106`, Ravenclaw `88/89`, Slytherin `56/60`
- seed `2026`: Gryffindor `62/65`, Hufflepuff `105/106`, Ravenclaw `87/89`, Slytherin `60/60`

## Frozen Decisions

Final features remain the approved 10-feature contract from Milestone 7:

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

Final hyperparameters:

- learning rate: `0.1`
- max iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`

## Full Training And Prediction Smoke

Full training on `data/dataset_train.csv` with frozen decisions produced:

- full-training accuracy: `0.981875`
- 4 classifiers
- 10 features
- 11 weights per classifier

The final train/predict structural smoke writes:

- `/tmp/dslr_weights.json`
- `/tmp/houses.csv`

The generated prediction CSV has 400 rows, header `Index,Hogwarts House`, and
only canonical house labels. Hidden test accuracy was not measured.

## Tests

- validation tests: `10`
- full unittest count after this milestone: `403`

Tests cover deterministic stratified splitting, class preservation, no overlap,
complete row coverage, approximate 80/20 sizes, no preprocessing leakage, manual
accuracy, confusion counts, per-class metrics, deterministic evaluation,
malformed labels, final config reproducibility, and forbidden source audit.

## Validation Commands

- `MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v`
- `MPLBACKEND=Agg .venv/bin/python -m unittest tests.test_validation -v`
- `MPLBACKEND=Agg make check`
- `rg --files -g '*.py' -g '!.venv/**' | xargs .venv/bin/python -m py_compile`
- structured baseline and robustness validation probe
- final full train/predict smoke
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`
- `make clean`
- post-clean full unittest discovery

## Corrections

During focused validation development, validation exports were initially routed
through the wrong lazy export set in `src/dslr/__init__.py`. That was corrected
before full validation.

No tuning was performed and no valid test was weakened.

## Known Limitations

This milestone validates holdout accuracy and freezes decisions. It does not use
hidden test labels and does not claim final hidden test accuracy.

## Next Proposed Milestone

Milestone 14 can perform final packaging/defense checks if approved. No
Milestone 14 work was started.
