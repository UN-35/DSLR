# Phase 08 - Leak-Free Preprocessing Pipeline

## Objective

Milestone 8 implements the reusable preprocessing foundation that future training and prediction will share. It fits imputation and scaling parameters from labeled training data only, stores those parameters in immutable state, and transforms later datasets by stored feature name and stored feature order.

No sigmoid, loss, gradient descent, one-vs-rest classifier, model file, `weights.json`, or `houses.csv` was implemented.

## Files Created

- `src/dslr/preprocessing.py`
- `tests/test_preprocessing.py`
- `docs/phases/phase_08_preprocessing_pipeline.md`
- Preprocessing fixtures under `tests/fixtures/`

## Files Modified

- `src/dslr/errors.py`
- `src/dslr/__init__.py`
- `tests/test_errors.py`
- `docs/FEATURE_SELECTION.md`
- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

Modified existing test-file count: 1 (`tests/test_errors.py`).

## Public API

- `PREPROCESSING_SCHEMA_VERSION = 1`
- `ZERO_VARIANCE_EPSILON = 1e-12`
- `FeaturePreprocessingState`
- `PreprocessingState`
- `TransformedMatrix`
- `fit_preprocessor(dataset, features=None, add_bias=True)`
- `transform_dataset(dataset, state)`
- `fit_transform_training(dataset, features=None, add_bias=True)`
- `validate_preprocessing_state(state)`
- `preprocessing_state_to_dict(state)`
- `preprocessing_state_from_dict(payload)`

## Immutable Models

`FeaturePreprocessingState` stores one feature name, fitted mean imputation value, fitted scaling mean, and fitted scaling scale.

`PreprocessingState` stores schema version, ordered features, ordered parameters, and the bias-column decision.

`TransformedMatrix` stores the ordered feature contract, immutable transformed rows, and whether a leading bias column is included. It exposes `row_count` and `column_count`.

Nested public collections are tuples. Public state stores no `Dataset` object and no mutable dictionaries.

## Feature Contract

When `features=None`, `fit_preprocessor()` derives the approved Milestone 7 feature contract through `selected_model_features(dataset)`. For the real training dataset, the stored feature order is:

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

When explicit features are supplied, preprocessing validates that the iterable is non-empty, contains only unique non-empty strings, excludes `Index` and `Hogwarts House`, names existing numerical columns, and preserves source-column order.

## Leakage Policy

Fitting uses training rows only. It derives or receives the feature contract, fits imputation values from observed training values, imputes the training matrix, and fits population z-score scaling from that imputed training matrix.

`transform_dataset()` never calls feature selection, never inspects `Hogwarts House`, never refits means or scales, ignores extra columns, and aligns values by stored feature name. Reordered validation/test columns work because the stored state controls matrix order.

## Imputation

Missing selected values are represented by the loader as `None`. During fitting, missing cells are ignored and the imputation value is the arithmetic mean of observed finite training values. During transformation, missing cells are replaced only with the stored training imputation value.

Malformed or non-finite selected values fail; they are never converted to zero.

## Scaling

Scaling uses population z-score parameters fitted from the fully imputed training column:

```text
z = (x - scaling_mean) / scaling_scale
population_variance = sum((x - scaling_mean)^2) / training_row_count
scaling_scale = sqrt(population_variance)
```

This population scaling is separate from `describe.py`, which uses the subject-required sample standard deviation with `n - 1`.

`ZERO_VARIANCE_EPSILON = 1e-12`; any scale less than or equal to that threshold raises `ZeroVarianceFeatureError`.

## Bias Column

`add_bias=True` by default. When enabled, every transformed row begins with `1.0`. The bias column is not imputed, not scaled, and is not added to the stored model feature names. `state.add_bias` controls every later transformation.

## State Validation And JSON Schema

`validate_preprocessing_state()` rejects unsupported schema versions, empty or duplicate features, mismatched parameter order/count, malformed numerical parameters, bool parameters, non-finite values, zero/tiny scales, invalid `add_bias`, `Index`, and `Hogwarts House`.

JSON-compatible payload:

```json
{
  "schema_version": 1,
  "features": ["Astronomy"],
  "parameters": [
    {
      "feature": "Astronomy",
      "imputation_value": 39.797130890164766,
      "scaling_mean": 39.79713089016471,
      "scaling_scale": 514.9047364298931
    }
  ],
  "add_bias": true
}
```

Round-trip validation confirms:

```text
state -> dict -> json.dumps -> json.loads -> state
```

returns an equal frozen state, and the reconstructed state produces an identical transformed matrix.

## Hand-Calculated Fixture

`tests/fixtures/preprocessing_basic_train.csv` uses:

```text
Hogwarts House,Feature A,Feature B,Metadata
Gryffindor,1,10,alpha
Hufflepuff,3,20,beta
Ravenclaw,,30,gamma
Slytherin,5,40,delta
```

With explicit features `Feature A`, `Feature B`:

- `Feature A`: imputation `3`, scaling mean `3`, population scale `sqrt(2)`
- `Feature B`: imputation `25`, scaling mean `25`, population scale `sqrt(125)`
- with bias enabled, the first transformed row is `1.0`, `-sqrt(2)`, `(10 - 25) / sqrt(125)`

Validation fixtures also cover reordered columns, extra columns, missing required features, zero variance, all-missing selected features, malformed numeric values, non-finite values, and metadata-only data.

## Real Dataset Validation

Train matrix dimensions: `1600 x 11`.

Test matrix dimensions: `400 x 11`.

Every transformed train and test value is finite. Every bias value is exactly `1.0`. The empty target column in `dataset_test.csv` does not block transformation because transform uses only stored model features.

Fitted real parameters:

| Feature | Missing | Imputation | Scaling Mean | Scaling Scale |
|---|---:|---:|---:|---:|
| `Astronomy` | 32 | 39.797130890164766 | 39.79713089016471 | 514.9047364298931 |
| `Herbology` | 33 | 1.1410195296768058 | 1.141019529676806 | 5.163925073157666 |
| `Divination` | 39 | 3.1539096732863516 | 3.1539096732863516 | 4.103030881423507 |
| `Muggle Studies` | 35 | -224.5899148634645 | -224.5899148634645 | 480.842332513923 |
| `Ancient Runes` | 35 | 495.747970059158 | 495.74797005915826 | 105.08265387187238 |
| `History of Magic` | 43 | 2.9630946151165927 | 2.9630946151165927 | 4.364496027131784 |
| `Transfiguration` | 34 | 1030.0969463871313 | 1030.096946387131 | 43.63982882393577 |
| `Potions` | 30 | 5.9503729927800775 | 5.950372992780078 | 3.1172102544701388 |
| `Charms` | 0 | -243.3744090125 | -243.3744090125 | 8.780894559533115 |
| `Flying` | 0 | 21.958012499999985 | 21.958012499999985 | 97.6010874237569 |

Transformed training means are approximately zero and transformed population standard deviations are approximately one:

| Feature | Transformed Mean | Transformed Population Std |
|---|---:|---:|
| `Astronomy` | 1.1720707585942838e-16 | 0.9999999999999998 |
| `Herbology` | -2.8206493394649065e-16 | 0.9999999999999989 |
| `Divination` | 7.758814342959455e-16 | 0.9999999999999999 |
| `Muggle Studies` | 6.378723910833648e-16 | 0.9999999999999998 |
| `Ancient Runes` | -3.463659889109567e-15 | 1.0 |
| `History of Magic` | 1.8490973184050186e-16 | 1.0000000000000002 |
| `Transfiguration` | -1.3844545919545187e-14 | 0.9999999999999998 |
| `Potions` | 3.4158085075427595e-15 | 1.0 |
| `Charms` | -5.530684688438009e-16 | 1.0 |
| `Flying` | 1.391318700874611e-16 | 1.0000000000000002 |

## Tests

- preprocessing tests: `24`
- full unittest count: `333`

The tests cover explicit and default feature contracts, immutable state, hand-calculated fitting, population scaling, bias behavior, transform by stored feature order, reordered and extra columns, missing required columns, no-leakage behavior, state JSON round trips, real train/test transformation, import safety, and forbidden shortcut audits.

## Forbidden Shortcut Audit

`tests/test_preprocessing.py` parses `src/dslr/preprocessing.py` with AST checks and rejects imports from NumPy, pandas, SciPy, scikit-learn, Python `statistics`, Matplotlib, and seaborn. It also rejects ready-made scaler/imputer calls such as `StandardScaler`, `SimpleImputer`, `normalize`, `zscore`, `nanmean`, and `nanstd`.

Production preprocessing contains no real feature-name special-case branches.

## Commands Run

Validation included environment version checks, full unittest discovery, focused preprocessing tests, prior focused suites, Makefile checks, all six help commands, logistic placeholder regressions, py_compile, a structured preprocessing probe, input hashes, generated-output checks, `git diff --check`, `git status --short --untracked-files=all`, `make clean`, and post-clean test reruns.

## Initial Failures And Corrections

Before running the full suite, schema validation was tightened to reject bool schema versions explicitly because Python treats `True == 1`.

No valid test was weakened, skipped, or deleted to force a pass.

## Validation Results

Final validation passed. Source PDF and dataset hashes remain unchanged.

## Known Limitations

The preprocessing state is ready for future model serialization, but no persistent model file is written yet. Logistic regression, gradient descent, one-vs-rest training, prediction, accuracy validation, `weights.json`, and `houses.csv` remain unimplemented.

## Next Proposed Milestone

Milestone 9 should implement the logistic-regression training foundation using this preprocessing state and the frozen feature contract.
