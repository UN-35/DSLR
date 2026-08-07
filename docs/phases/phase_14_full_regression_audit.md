# Phase 14 - Full Regression And Prohibited API Audit

## Objective

Milestone 14 treats the mandatory DSLR project as one complete system. It
validates every required root program from the shared repository state, verifies
generated artifacts structurally, reruns the frozen validation accuracy gate, and
adds a standalone AST-based prohibited-API audit.

No features or hyperparameters were changed. No tuning, bonuses, commits, hidden
truth access, or Milestone 15 work occurred.

## Files Created

- `tools/forbidden_api_audit.py`
- `tests/test_integration.py`
- `docs/phases/phase_14_full_regression_audit.md`

## Files Modified

- `docs/PROJECT_STATUS.md`
- `docs/REQUIREMENTS_TRACEABILITY.md`

## Mandatory Workflow Results

Commands run:

```text
.venv/bin/python describe.py data/dataset_train.csv
MPLBACKEND=Agg .venv/bin/python histogram.py data/dataset_train.csv --save /tmp/dslr_m14_hist.png
MPLBACKEND=Agg .venv/bin/python scatter_plot.py data/dataset_train.csv --save /tmp/dslr_m14_scatter.png
MPLBACKEND=Agg .venv/bin/python pair_plot.py data/dataset_train.csv --save /tmp/dslr_m14_pair.png
.venv/bin/python logreg_train.py data/dataset_train.csv --output /tmp/dslr_m14_weights.json
.venv/bin/python logreg_predict.py data/dataset_test.csv /tmp/dslr_m14_weights.json --output /tmp/dslr_m14_houses.csv
```

All six commands exited `0` and produced no stderr.

Artifacts:

| Artifact | Size | Validation |
|---|---:|---|
| `/tmp/dslr_m14_hist.png` | `44790` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m14_scatter.png` | `72408` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m14_pair.png` | `2237741` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/dslr_m14_weights.json` | `6019` bytes | model reload succeeds |
| `/tmp/dslr_m14_houses.csv` | `5734` bytes | exact header and 400 predictions |

`houses.csv` checks:

- header: `Index,Hogwarts House`
- prediction rows: `400`
- Index order preserved: yes, `0` through `399`
- all houses non-empty: yes
- valid classes only: yes
- deterministic rerun: identical bytes

Class distribution:

- Gryffindor: `79`
- Hufflepuff: `144`
- Ravenclaw: `114`
- Slytherin: `63`

Prediction uses the saved preprocessing/model state. Integration and prediction
tests assert that prediction does not fit preprocessing, run feature selection,
or retrain.

## Frozen Accuracy Gate

Frozen features and hyperparameters from Milestone 13 were rerun without tuning.

Validation seeds:

| Seed | Accuracy |
|---:|---:|
| `42` | `0.9875` |
| `1337` | `0.98125` |
| `2026` | `0.98125` |

- mean accuracy: `0.9833333333333334`
- minimum accuracy: `0.98125`

The minimum remains above `0.98`.

## Forbidden API Audit

`tools/forbidden_api_audit.py` parses production Python source with AST.

It rejects forbidden imports and shortcuts including pandas, scikit-learn, SciPy
ML/optimizers, seaborn shortcuts, Python `statistics`, ready-made logistic
regression, ready-made one-vs-rest, external scalers/imputers, external
optimizers/autodiff, ready-made correlation/regression helpers, pairplot and
scatter-matrix helpers, production backend forcing, `dataset_truth.csv`, absolute
local paths, and unexpected production debug prints.

NumPy matrix and elementwise arithmetic remains allowed in
`src/dslr/logistic_regression.py`.

Result:

```text
FORBIDDEN API AUDIT PASSED: scanned 26 production Python files
```

## Integration Tests

New integration tests: `8`.

Covered:

- full train -> model -> predict flow
- model reload
- corrupted model error
- missing required test feature error
- reordered/extra test columns
- invalid output paths
- exact prediction CSV structure
- deterministic rerun
- all six `--help` commands
- normal user errors produce no traceback
- no generated output inside the repository

Full unittest count after this milestone: `411`.

## Validation Commands

- full unittest suite
- focused integration tests
- `tools/forbidden_api_audit.py`
- `make check`
- `py_compile` over production and test files
- six mandatory workflow commands
- frozen 3-seed validation
- input SHA-256 checks
- generated-output checks
- `git diff --check`
- `make clean`
- post-clean full unittest suite

## Input Integrity

Verified hashes remain unchanged:

- subject: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- train: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- test: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Corrections

The first combined shell command successfully ran all six mandatory workflows but
had a syntax error in the follow-up verification heredoc. The structural
verification was rerun separately without repeating unnecessary work.

No valid tests were weakened and no production behavior was tuned.

## Known Limitations

Hidden test accuracy remains unknown because no hidden labels or
`dataset_truth.csv` are used. This is intentional.

## Next Proposed Milestone

Milestone 15 can perform README/defense packaging only if approved. No Milestone
15 work was started.
