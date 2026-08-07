# Phase 16 - Peer Evaluation Rehearsal

## Objective

Milestone 16 simulates a strict peer evaluation from a fresh repository state.
It follows the README setup and command flow, exercises unexpected inputs, checks
the mandatory answers, rehearses technical defense questions, and records the
source locations an evaluator is likely to ask for.

No algorithms, frozen model features, hyperparameters, bonus work, hidden labels,
or commits were introduced.

## Fresh-Start Simulation

README setup was followed against the existing local environment:

```text
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The dependency install was already satisfied:

- NumPy `2.5.1`
- Matplotlib `3.11.1`

The six README command forms were exercised after activating the virtual
environment:

```text
python3 describe.py data/dataset_train.csv
python3 histogram.py data/dataset_train.csv
python3 scatter_plot.py data/dataset_train.csv
python3 pair_plot.py data/dataset_train.csv
python3 logreg_train.py data/dataset_train.csv
python3 logreg_predict.py data/dataset_test.csv weights.json
```

All six exited `0`. In this headless environment, interactive plot commands used
Matplotlib's non-interactive backend and emitted the expected warning that the
figure cannot be shown; the commands still completed and printed the correct
reports.

The default training command created `weights.json` and the default prediction
command created `houses.csv`. They were verified, then removed so repository
tests that enforce no generated outputs could run cleanly.

## Saved Workflow Rehearsal

The saved-output workflow was also run entirely outside the repository:

```text
MPLBACKEND=Agg .venv/bin/python histogram.py data/dataset_train.csv --save /tmp/dslr_m16_hist.png
MPLBACKEND=Agg .venv/bin/python scatter_plot.py data/dataset_train.csv --save /tmp/dslr_m16_scatter.png
MPLBACKEND=Agg .venv/bin/python pair_plot.py data/dataset_train.csv --save /tmp/dslr_m16_pair.png
.venv/bin/python logreg_train.py data/dataset_train.csv --output /tmp/dslr_m16_weights.json
.venv/bin/python logreg_predict.py data/dataset_test.csv /tmp/dslr_m16_weights.json --output /tmp/dslr_m16_houses.csv
```

Artifacts:

| Artifact | Size | Validation |
|---|---:|---|
| `/tmp/dslr_m16_hist.png` | `44790` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m16_scatter.png` | `72408` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m16_pair.png` | `2237741` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m16_weights.json` | `6019` bytes | JSON model |
| `/tmp/dslr_m16_houses.csv` | `5734` bytes | CSV predictions |

Prediction CSV checks:

- header: `Index,Hogwarts House`
- prediction rows: `400`
- source Index order preserved: yes, `0` through `399`
- valid classes only: yes
- class distribution: Gryffindor `79`, Hufflepuff `144`, Ravenclaw `114`,
  Slytherin `63`

## Unexpected-Input Checks

The rehearsal exercised expected user errors and alternate valid inputs:

| Scenario | Exit | Traceback | Result |
|---|---:|---|---|
| different valid training path with `describe.py` | `0` | no | accepted |
| tiny custom describe CSV | `0` | no | accepted |
| malformed CSV with `describe.py` | `1` | no | concise stderr |
| missing CSV path with `describe.py` | `1` | no | concise stderr |
| fresh train to temporary model | `0` | no | accepted |
| fresh predict to temporary houses CSV | `0` | no | accepted |
| deterministic second prediction | `0` | no | byte-identical CSV |
| corrupted model JSON | `1` | no | concise stderr |
| missing required model feature | `1` | no | concise stderr |
| invalid training output path | `1` | no | no partial model |
| invalid prediction output path | `1` | no | no partial CSV |

Existing unit tests also cover reordered columns, extra columns, absent target
labels during prediction, malformed selected values, invalid Index values, and
partial-output cleanup.

## Mandatory Result Checks

- describe fixture mean: `2.5`
- describe fixture sample standard deviation: `1.2909944487358056`
- histogram answer: `Care of Magical Creatures`
- histogram score: `0.06356550894919492`
- scatter answer: `Astronomy` / `Defense Against the Dark Arts`
- scatter signed correlation: `-0.9999999999999987`
- final feature count: `10`
- final feature contract: `Astronomy`, `Herbology`, `Divination`,
  `Muggle Studies`, `Ancient Runes`, `History of Magic`, `Transfiguration`,
  `Potions`, `Charms`, `Flying`
- validation seed `42`: `0.9875`
- validation seed `1337`: `0.98125`
- validation seed `2026`: `0.98125`
- validation minimum: `0.98125`
- validation mean: `0.9833333333333334`

## Evaluator Q&A

**Q: How is the mean calculated?**
A: Missing values are ignored, finite values are converted to floats, a manual
total and manual count are accumulated, and mean is `total / count`.

**Q: How is standard deviation calculated for `describe.py`?**
A: It is sample standard deviation. The squared deviations from the manual mean
are accumulated and divided by `n - 1`.

**Q: How are quartiles calculated?**
A: Values are sorted and a linear-interpolation position is calculated for the
requested probability. No percentile helper is used.

**Q: What metric chooses the histogram answer?**
A: For each course, the code calculates the manual two-sample ECDF maximum
distance for every house pair and ranks by the average pairwise distance. Lower
means more homogeneous between houses.

**Q: What metric chooses the scatter answer?**
A: Every unordered course pair is ranked by absolute manual Pearson
correlation. The signed correlation is preserved in the report.

**Q: Why were three features excluded?**
A: `Care of Magical Creatures` and `Arithmancy` were below the `0.10`
house-discrimination threshold. `Defense Against the Dark Arts` was redundant
with `Astronomy` at the `0.999999` absolute-correlation threshold, and
`Astronomy` appears earlier.

**Q: How are missing model inputs handled?**
A: Missing selected feature values are replaced with the training-only mean
stored in the preprocessing state.

**Q: Why use population z-score scaling?**
A: Preprocessing fits a deterministic transform over the complete imputed
training matrix, so the scale uses denominator `n`, separate from describe's
sample standard deviation.

**Q: What is the sigmoid doing?**
A: It maps each linear logit `theta^T x` to a value between `0` and `1`, which
is interpreted as the binary class probability.

**Q: What is binary cross-entropy?**
A: It is the average logistic loss between binary labels and model logits,
computed with a stable logit expression to avoid `log(0)`.

**Q: What is one gradient update?**
A: The gradient is computed over the complete batch, then every weight is
updated simultaneously with `weight - learning_rate * gradient`.

**Q: Why batch gradient descent?**
A: It directly matches the required gradient-descent foundation and is fully
deterministic because every update uses all rows.

**Q: What does the learning rate control?**
A: It controls update step size. The frozen value is `0.1`.

**Q: How does one-vs-rest work?**
A: Four independent binary classifiers are trained, one per canonical house
against all other houses.

**Q: Why do the four OvR scores not sum to one?**
A: They are independent binary classifier probabilities, not a softmax.

**Q: How is the final class selected?**
A: The prediction with the highest class probability wins; exact ties use saved
canonical class order.

**Q: What is in the JSON model?**
A: Schema metadata, model type, strategy, target/index columns, class order,
feature order, preprocessing parameters, training configuration, metadata, and
one weight vector per class.

**Q: How is leakage prevented?**
A: Training fits feature selection and preprocessing on labeled training rows
only. Prediction loads saved state, transforms by stored feature names, and does
not refit, reselect features, or retrain.

**Q: Why is the >=98% validation result credible?**
A: Three deterministic stratified holdouts were evaluated with no test labels
or hidden truth. The minimum observed accuracy is `0.98125`.

**Q: What forbidden APIs are avoided?**
A: The code avoids pandas, scikit-learn, SciPy ML/optimizers, seaborn shortcuts,
Python statistics helpers for mandatory stats, ready-made scalers/imputers,
ready-made logistic regression, ready-made one-vs-rest, and autodiff.

## Source Inspection Map

- Quartiles: `src/dslr/statistics.py`, `manual_quantile()`
- Gradient: `src/dslr/logistic_regression.py`, `compute_binary_gradient()`
- One-vs-rest training: `src/dslr/one_vs_rest.py`, `train_one_vs_rest_classifier()`
- Preprocessing fit: `src/dslr/preprocessing.py`, `fit_preprocessor()`
- Prediction transform without refit: `src/dslr/preprocessing.py`,
  `transform_dataset()` called through `src/dslr/one_vs_rest.py`,
  `predict_house_probabilities()`
- Prediction workflow: `src/dslr/prediction.py`, `predict_file()` and
  `predict_and_write()`
- `houses.csv` writing: `src/dslr/prediction.py`, `write_predictions()`
- Training CLI orchestration: `src/dslr/training.py`, `train_and_save_model()`
- Model JSON validation: `src/dslr/model_io.py`, `model_state_from_dict()` and
  `load_model()`

## Validation Commands

- README setup commands
- README six mandatory commands
- saved `/tmp` mandatory workflow
- unexpected-input subprocess probe
- structured mandatory-result probe
- `MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v`
- `MPLBACKEND=Agg make check`
- `.venv/bin/python tools/forbidden_api_audit.py`
- `rg --files -g '*.py' -g '!.venv/**' -g '!__pycache__/**' -g '!tests/__pycache__/**' | xargs .venv/bin/python -m py_compile`
- frozen three-seed accuracy validation
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`

## Results

- full unittest count: `411`
- `make check`: passed
- forbidden API audit: passed; `26` production Python files scanned
- `py_compile`: passed
- `git diff --check`: passed
- no generated `weights.json`, `houses.csv`, or plot images remain inside the
  repository after cleanup

## Corrections

No mandatory code defects were found. Two ad hoc structured probes were corrected
because they initially used the wrong import path and then the wrong histogram
attribute name. No production code or tests were changed for those probe issues.

## Known Limitations

Interactive plots in headless environments may emit Matplotlib's non-interactive
backend warning. The saved `--save` workflow is the reliable headless path.

Hidden test accuracy remains unknown because no hidden labels or
`dataset_truth.csv` are used.
