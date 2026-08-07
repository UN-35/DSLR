# Requirements Traceability

Verified against `subject/en.subject.pdf` using `pdfminer` text extraction.

Subject:

- Title: Data Science x Logistic Regression
- Subtitle: Harry Potter and the Data Scientist
- Version: 5
- SHA-256: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`

## Requirement Matrix

| Requirement | PDF Verification | Status |
|---|---|---|
| Required program: `describe.py` | PDF says `describe.[extension]` | implemented and validated |
| Required program: `histogram.py` | PDF says `histogram.[extension]` | implemented and validated |
| Required program: `scatter_plot.py` | PDF says `scatter_plot.[extension]` | implemented and validated |
| Required program: `pair_plot.py` | PDF says `pair_plot.[extension]` | implemented and validated |
| Required program: `logreg_train.py` | PDF says `logreg_train.[extension]` | implemented and validated |
| Required program: `logreg_predict.py` | PDF says `logreg_predict.[extension]` | implemented and validated |
| `describe.py` argument | PDF shows `describe.[extension] dataset_train.csv` | implemented and validated: `DATASET` |
| Visualization script arguments | PDF names the scripts but does not explicitly show command lines; project plan preserves dataset path as the mandatory positional argument | implemented for `histogram.py`, `scatter_plot.py`, and `pair_plot.py`: `DATASET [--save PATH]` |
| `logreg_train.py` argument | PDF says it takes `dataset_train.csv` as a parameter | implemented and validated: `DATASET [--output PATH]` |
| `logreg_predict.py` arguments | PDF says it takes `dataset_test.csv` and the file containing trained weights | implemented and validated: `DATASET WEIGHTS [--output PATH]`; default output `houses.csv` |
| Describe statistic: `Count` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `Mean` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `Std` | Listed in PDF example | sample standard deviation implemented and validated in `describe.py` output |
| Describe statistic: `Min` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `25%` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `50%` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `75%` | Listed in PDF example | implemented and validated in `describe.py` output |
| Describe statistic: `Max` | Listed in PDF example | implemented and validated in `describe.py` output |
| Prohibited heavy-lifting statistics functions | PDF forbids functions doing the job, including `count`, `mean`, `std`, `min`, `max`, `percentile`, and describe-like libraries | statistics and describe AST audits implemented and validated |
| Histogram question | PDF asks which Hogwarts course has a homogeneous score distribution between all four houses | implemented and validated; answer: `Care of Magical Creatures` |
| Scatter-plot question | PDF asks what two features are similar | implemented and validated; answer: `Astronomy` and `Defense Against the Dark Arts` under manual Pearson correlation |
| Pair-plot question | PDF asks which features will be used for logistic regression from the visualization | implemented and validated; final ordered feature contract has 10 features |
| One-vs-rest requirement | PDF requires logistic regression one-vs-all / one-vs-rest | required |
| Gradient-descent requirement | PDF requires gradient descent for the mandatory training part | required |
| Model/weights output | PDF requires training to generate a file containing weights for prediction | implemented and validated as JSON `weights.json` contract |
| Exact `houses.csv` header | PDF shows `Index,Hogwarts House` | implemented and validated |
| Prediction rows | PDF shows one Index and one Hogwarts House per predicted row | implemented and validated; one row per input row |
| Minimum accuracy | PDF requires minimum accuracy score of 98% using Scikit-Learn accuracy score during evaluation | validated locally with deterministic stratified holdout; minimum observed validation accuracy `0.98125` |
| Bonus gating rule | PDF says bonus is assessed only if mandatory part is perfect and all mandatory requirements are met | required guardrail |
| Bonus option: more `describe` fields | Listed in PDF bonus section | deferred |
| Bonus option: stochastic gradient descent | Listed in PDF bonus section | deferred |
| Bonus option: other optimization algorithms | Listed in PDF bonus section, including Batch GD and mini-batch GD | deferred |

## Internal Foundation Trace

| Foundation | Status |
|---|---|
| Shared CSV reading | implemented in `src/dslr/csv_loader.py` |
| Source header order preservation | implemented and tested |
| Source row order preservation | implemented and tested |
| Missing-value normalization | implemented and tested |
| Numerical-column detection foundation | implemented and tested; excludes `Hogwarts House` by default and does not exclude `Index` |
| Malformed input handling | implemented and tested with `DatasetFormatError` |
| Missing-path handling | implemented and tested with `DatasetNotFoundError` |
| Missing required-column handling | implemented and tested with `MissingColumnError` |
| Manual count foundation | implemented and tested in `src/dslr/statistics.py` |
| Manual sum foundation | implemented and tested in `src/dslr/statistics.py` |
| Manual mean foundation | implemented and tested in `src/dslr/statistics.py` |
| Manual sample-standard-deviation foundation | implemented and tested in `src/dslr/statistics.py`; uses `n - 1` |
| Manual minimum foundation | implemented and tested in `src/dslr/statistics.py` |
| Manual 25th-percentile foundation | implemented and tested in `src/dslr/statistics.py`; uses documented linear interpolation |
| Manual median foundation | implemented and tested in `src/dslr/statistics.py`; uses documented linear interpolation |
| Manual 75th-percentile foundation | implemented and tested in `src/dslr/statistics.py`; uses documented linear interpolation |
| Manual maximum foundation | implemented and tested in `src/dslr/statistics.py` |
| Prohibited-statistics API audit | implemented and tested with AST checks for forbidden imports and calls |
| Numerical feature detection for describe | implemented in `src/dslr/describe.py`; excludes `Index` and `Hogwarts House` for describe only |
| Describe source-order preservation | implemented and tested |
| Describe missing-value handling | implemented and tested; missing cells reduce `Count` and are not converted to zero |
| Describe table rendering | implemented and tested with six-decimal values, `NaN` unavailable values, wrapped headers, and real-dataset output |
| Readable real-dataset describe output | implemented and validated for train and test datasets |
| Histogram numerical course ranking | implemented and tested in `src/dslr/histogram.py` |
| Manual two-sample ECDF maximum distance | implemented and tested without SciPy/scikit-learn |
| Average pairwise house-distance ranking | implemented and tested across all four houses |
| Shared histogram bins | implemented and tested for selected-course rendering |
| Histogram figure rendering | implemented and tested with one Axes, shared bins, independent per-house normalization, and `Score`/`Proportion` axes |
| Lazy Matplotlib loading | implemented through `src/dslr/plotting.py`; importing `dslr`, `dslr.plotting`, and histogram modules does not import `matplotlib.pyplot` |
| Production backend policy | implemented and tested; production source does not force or switch Matplotlib backends |
| Real train histogram answer | implemented and validated: `Care of Magical Creatures`, score `0.063565508949` |
| Shared house label handling | implemented in `src/dslr/houses.py`; canonical known-house order and missing-label validation tested |
| Scatter numerical candidate selection | implemented and tested; excludes `Index` and uses `Hogwarts House` only as grouping target |
| Paired missing-value handling for scatter | implemented and tested; rows missing either selected feature are skipped and never converted to zero |
| Manual Pearson correlation foundation | implemented and tested without NumPy/SciPy/pandas/statistics correlation helpers |
| Scatter feature-pair ranking | implemented and tested; ranks by descending absolute correlation while preserving signed correlation |
| Four-house scatter visualization | implemented and tested with complete axis labels, one Axes, one legend entry per house, interactive display, and optional save path |
| Deterministic real scatter result | implemented and validated: `Astronomy` / `Defense Against the Dark Arts`, signed correlation approximately `-1.0`, paired count `1537` |
| Forbidden correlation-shortcut audit | implemented and tested for `src/dslr/houses.py`, `src/dslr/scatter.py`, and root `scatter_plot.py` |
| Pair-plot/scatter-matrix visualization | implemented and tested in `src/dslr/pair_plot.py`; real matrix has `13 x 13` cells and `169` Axes |
| Pair-plot house differentiation | implemented and tested with canonical figure-level legend |
| Pair-plot diagonal distributions | implemented and tested with per-house distributions and shared feature-specific bins |
| Pair-plot lower-triangle scatter evidence | implemented and tested with paired non-missing values grouped by house |
| Pair-plot upper-triangle relationship evidence | implemented and tested with signed manual Pearson `r` and paired `n` |
| Final logistic-regression feature decision | implemented and validated in `src/dslr/feature_selection.py` |
| Source-order feature contract | implemented and validated; selected features preserve original course-column order |
| Pair-plot interactive display | implemented through lazy Matplotlib `show()` path |
| Pair-plot optional save path | implemented and tested with valid PNG output |
| Deterministic real pair-plot result | implemented and validated; 13 candidates, 78 pairs, 10 selected features, 3 exclusions |
| Forbidden pair-plot/correlation shortcut audit | implemented and tested for `src/dslr/feature_selection.py`, `src/dslr/pair_plot.py`, and root `pair_plot.py` |
| Frozen model-feature contract | implemented and validated; preprocessing stores the approved 10 features in source order |
| Training-only missing-value imputation | implemented and validated; selected missing values use fitted training means |
| Training-only feature scaling | implemented and validated; population z-score parameters are fitted from imputed training rows only |
| Test transformation from saved parameters | implemented and validated; `dataset_test.csv` transforms with training-fitted state despite empty target labels |
| Feature-name-based column alignment | implemented and validated; stored state feature order controls transformed matrix order |
| Reordered-column support | implemented and validated with fixtures |
| Extra-column tolerance | implemented and validated with fixtures |
| Missing-required-feature detection | implemented and validated with `MissingColumnError` |
| Zero-variance detection | implemented and validated with `ZeroVarianceFeatureError` |
| Bias-column consistency | implemented and validated; leading bias is exactly `1.0` when enabled |
| Finite transformed matrices | implemented and validated for train and test datasets |
| JSON-compatible preprocessing state | implemented and validated with exact state and matrix round trips |
| Stable sigmoid | implemented and validated manually in `src/dslr/logistic_regression.py` |
| Binary logistic hypothesis | implemented and validated through logit and probability prediction |
| Binary cross-entropy | implemented and validated with stable logit-based loss |
| Manual binary gradient | implemented and validated against the subject formula and finite differences |
| Batch gradient-descent update | implemented and validated with simultaneous full-batch updates |
| Deterministic binary training | implemented and validated with zero initialization and repeated-run equality |
| Bias-weight handling | implemented and validated; supplied bias column is treated as a normal matrix column |
| Convergence tracking | implemented and validated with tolerance and max-iteration behavior |
| Finite numerical behavior | implemented and validated for logits, probabilities, losses, gradients, weights, and real smoke training |
| Preprocessing integration | implemented and validated with `TransformedMatrix.rows` inputs |
| One-vs-rest target creation | implemented and validated; each canonical house is trained as `1` against all other houses as `0` |
| Canonical multiclass house order | implemented and validated: `Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin` |
| Four binary classifiers | implemented and validated as an internal foundation; one binary model per canonical house |
| One-vs-rest probability matrix | implemented and validated; one probability per class per row |
| Multiclass argmax prediction | implemented and validated with deterministic canonical-order tie-breaking |
| One-vs-rest model-state validation | implemented and validated for class order, weight dimensions, finite weights, metadata, and preprocessing state |
| JSON-compatible one-vs-rest state | implemented and validated with state and prediction round trips |
| Internal multiclass training smoke | implemented and validated on `data/dataset_train.csv`; training-set accuracy `0.981875` |
| Training CLI orchestration | implemented and validated in `logreg_train.py`; loads labeled training CSV, trains one-vs-rest model, and writes requested JSON |
| Persistent model JSON wrapper | implemented and validated in `src/dslr/model_io.py`; includes schema, model type, strategy, target/index columns, class order, features, preprocessing state, and class weights |
| Atomic model writing | implemented and validated with temporary file plus replace |
| Model file loading and validation | implemented and validated; malformed JSON, missing keys, unsupported versions, non-finite values, and inconsistent dimensions fail explicitly |
| Saved-model prediction round trip | implemented and validated; loaded model produces identical predictions to the in-memory trained state |
| Prediction CLI workflow | implemented and validated in `logreg_predict.py`; loads test CSV and saved JSON model, transforms with saved preprocessing state only, predicts one house per row, and writes requested CSV |
| Saved preprocessing used for prediction | implemented and validated; prediction does not fit preprocessing, run feature selection, or retrain |
| Prediction CSV writer | implemented and validated with standard-library `csv.writer`, exact header, row-order preservation, Index preservation/fallback, deterministic overwrite, and partial-output cleanup |
| Real test prediction smoke | implemented and validated on `data/dataset_test.csv`; `/tmp/houses.csv` has 400 rows and only canonical house labels |
| Deterministic stratified holdout validation | implemented and validated in `src/dslr/validation.py`; fixed seeds `42`, `1337`, `2026`, no row overlap, all rows covered |
| No preprocessing leakage in validation | implemented and tested; preprocessing is fitted only on split-train rows and validation is transformed with stored split-train state |
| Manual validation metrics | implemented and tested; accuracy, per-class correct/total, and confusion matrix are calculated without scikit-learn |
| Frozen final hyperparameters | implemented and documented: learning rate `0.1`, max iterations `5000`, tolerance `1e-9`, minimum iterations `1` |
| Robust >=98% validation gate | implemented and validated; seed accuracies `0.9875`, `0.98125`, `0.98125`, mean `0.9833333333333334`, minimum `0.98125` |
| Full mandatory workflow regression | implemented and validated; all six required root programs exit `0` in the clean end-to-end workflow |
| Prohibited API full-source audit | implemented and validated in `tools/forbidden_api_audit.py`; scans 26 production Python files with AST |
| End-to-end generated artifact validation | implemented and validated for three PNGs, saved model JSON, deterministic `houses.csv`, exact header, 400 rows, preserved Index order, and valid house labels |
| README mandatory usage documentation | implemented and validated; documents installation, six root commands, model format, prediction format, validation results, limitations, and forbidden-library policy |
| Defense notes | implemented and validated in `docs/DEFENSE_NOTES.md`; covers logistic-regression concepts, preprocessing leakage, feature exclusions, validation credibility, serialization, and train/predict workflow |

The CSV loader, statistics module, `describe.py`, `histogram.py`, `scatter_plot.py`, `pair_plot.py`, final feature-selection contract, preprocessing foundation, binary logistic-regression foundation, reusable one-vs-rest multiclass foundation, `logreg_train.py`, persistent JSON model generation, `logreg_predict.py`, `houses.csv` generation, deterministic holdout accuracy validation, full mandatory workflow regression, and prohibited-API audit are implemented. Hidden test accuracy cannot be measured locally because `dataset_truth.csv` is not used.

## Dataset Header Trace

Actual train/test headers:

```text
Index
Hogwarts House
First Name
Last Name
Birthday
Best Hand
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

The data headers match the expected DSLR course-feature set. The test dataset includes the target column but all target cells are empty.
