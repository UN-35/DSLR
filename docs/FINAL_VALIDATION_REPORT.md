# Final Validation Report

This report records the final pre-freeze state for the mandatory DSLR project.

## Environment

- Python: `3.12.3`
- NumPy: `2.5.1`
- Matplotlib: `3.11.1`

## Test And Audit Result

- full unittest suite: `411` tests, passed
- `MPLBACKEND=Agg make check`: passed
- py_compile over current Python files: passed
- prohibited API audit: passed, `26` production Python files scanned
- `git diff --check`: passed

## Mandatory Program Results

All mandatory programs exited `0` in the final saved workflow:

| Program | Result |
|---|---|
| `describe.py data/dataset_train.csv` | printed required describe table |
| `histogram.py data/dataset_train.csv --save /tmp/final_hist.png` | selected `Care of Magical Creatures` |
| `scatter_plot.py data/dataset_train.csv --save /tmp/final_scatter.png` | selected `Astronomy` / `Defense Against the Dark Arts` |
| `pair_plot.py data/dataset_train.csv --save /tmp/final_pair.png` | confirmed 13 candidates, 78 pairs, 10 selected features |
| `logreg_train.py data/dataset_train.csv --output /tmp/final_weights.json` | wrote model JSON |
| `logreg_predict.py data/dataset_test.csv /tmp/final_weights.json --output /tmp/final_houses.csv` | wrote prediction CSV |

Artifacts:

| Artifact | Size |
|---|---:|
| `/tmp/final_hist.png` | `44790` bytes |
| `/tmp/final_scatter.png` | `72408` bytes |
| `/tmp/final_pair.png` | `2237741` bytes |
| `/tmp/final_weights.json` | `6019` bytes |
| `/tmp/final_houses.csv` | `5734` bytes |

All PNG signatures are `89504e470d0a1a0a`.

`/tmp/final_houses.csv`:

- exact header: `Index,Hogwarts House`
- prediction rows: `400`
- source Index order preserved: yes
- valid class labels only: yes
- class distribution: Gryffindor `79`, Hufflepuff `144`, Ravenclaw `114`,
  Slytherin `63`

The model reloads successfully and has:

- class order: Gryffindor, Hufflepuff, Ravenclaw, Slytherin
- feature count: `10`
- weight dimensions: `11`, `11`, `11`, `11`

## Frozen Features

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

## Frozen Hyperparameters

- learning rate: `0.1`
- max iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`

## Frozen Validation Accuracies

| Seed | Accuracy |
|---:|---:|
| `42` | `0.9875` |
| `1337` | `0.98125` |
| `2026` | `0.98125` |

- minimum: `0.98125`
- mean: `0.9833333333333334`
- full-training accuracy: `0.981875`

No hidden labels, test labels, `dataset_truth.csv`, or tuning were used.

## Input Hashes

- `subject/en.subject.pdf`: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- `data/dataset_train.csv`: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- `data/dataset_test.csv`: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Cleanup Status

Generated/local files are ignored and removed from the repository tree:

- `.venv/`
- `__pycache__/`
- `*.pyc`
- `weights.json`
- `houses.csv`
- generated `*.png`
- temporary model or prediction files
- editor/OS junk

The final submission should contain source, tests, fixtures, documentation,
datasets, subject PDF, root scripts, Makefile, requirements, README, and
`.gitignore`.
