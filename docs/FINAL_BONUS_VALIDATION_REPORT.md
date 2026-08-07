# Final Bonus Validation Report

Last validated: 2026-08-07

## Branch and Commits

- Branch: `bonus`
- Mandatory frozen commit: `29b2be7e94edd68fd23bf9373bf28547c992c3ce`
- Bonus 1 commit: `122c2e3 Add extended describe statistics`
- Bonus 2 commit: `aaa569c Add stochastic gradient descent bonus`
- Bonus 3 commit: `515c396 Add mini-batch gradient descent bonus`
- Bonus 4 commit: `01ef6489045d5ce812c2a449ace84bb5b90f236a Add training diagnostics bonus`

## Test and Audit Results

- Full unittest suite: 450 tests passed.
- `MPLBACKEND=Agg make check`: passed.
- `py_compile` for current production, tests, and tools: passed.
- Forbidden API audit: passed; 27 production Python files scanned.
- `git diff --check`: passed.

## Mandatory CLI Regression

All six mandatory commands were run with default behavior and exited 0:

- `.venv/bin/python describe.py data/dataset_train.csv`
- `MPLBACKEND=Agg .venv/bin/python histogram.py data/dataset_train.csv --save /tmp/final_bonus_hist.png`
- `MPLBACKEND=Agg .venv/bin/python scatter_plot.py data/dataset_train.csv --save /tmp/final_bonus_scatter.png`
- `MPLBACKEND=Agg .venv/bin/python pair_plot.py data/dataset_train.csv --save /tmp/final_bonus_pair.png`
- `.venv/bin/python logreg_train.py data/dataset_train.csv --output /tmp/final_bonus_weights.json`
- `.venv/bin/python logreg_predict.py data/dataset_test.csv /tmp/final_bonus_weights.json --output /tmp/final_bonus_houses.csv`

Prediction CSV validation:

- Header: `Index,Hogwarts House`
- Prediction rows: 400
- Output path: `/tmp/final_bonus_houses.csv`
- No generated weights, houses, or PNG outputs exist inside the repository.

## Frozen Mandatory Validation

Frozen batch-gradient validation accuracies remain unchanged:

- Seed 42: 0.98750
- Seed 1337: 0.98125
- Seed 2026: 0.98125
- Minimum: 0.98125

The default training optimizer remains `batch`.
No hidden labels, `dataset_truth.csv`, or `dataset_test.csv` labels were used
for validation, tuning, training, or bonus checks.

## Bonus Status

Bonus 1 extended describe statistics are present:

- `Variance`
- `Range`
- `IQR`
- `Missing`
- `Skewness`

Bonus 2 SGD validation:

- `--optimizer sgd` works.
- Same seed gives deterministic model reports.
- Smoke training accuracy with seed 42 and 5 epochs: 0.981875.

Bonus 3 mini-batch validation:

- `--optimizer mini-batch` works.
- `--batch-size` is supported.
- Smoke training accuracy with seed 42, 5 epochs, and batch size 32: 0.981875.

Bonus 4 diagnostics validation:

- `/tmp/final_bonus_diagnostics/loss_curves.png`: 35300 bytes
- `/tmp/final_bonus_diagnostics/convergence.png`: 25237 bytes
- `/tmp/final_bonus_diagnostics/validation_accuracy.png`: 22916 bytes
- `/tmp/final_bonus_diagnostics/weight_comparison.png`: 38667 bytes

All four diagnostics files are non-empty PNG files with signature
`89504e470d0a1a0a`.

## Input Integrity

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

No input file was modified.
