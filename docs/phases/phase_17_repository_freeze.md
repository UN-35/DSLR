# Phase 17 - Repository Cleanup And Mandatory Freeze

## Objective

Milestone 17 prepares the repository for 42 submission review without committing
or pushing. It audits the final file tree, updates ignore rules for generated
artifacts, reruns the complete mandatory workflow, verifies frozen validation
accuracy, and records the files that should be included in the final commit.

No algorithms, features, hyperparameters, hidden labels, tuning, bonuses, or
commits were introduced.

## Files Created

- `docs/phases/phase_17_repository_freeze.md`
- `docs/FINAL_VALIDATION_REPORT.md`

## Files Modified

- `.gitignore`
- `docs/PROJECT_STATUS.md`
- `docs/phases/phase_00_repository_audit.md`

## Cleanup Actions

`.gitignore` now covers generated and local files:

- `.venv/`
- `__pycache__/`
- `*.py[cod]`
- `weights.json`
- `houses.csv`
- `*.png`
- `*.tmp`
- `*.model.json`
- `*.predictions.csv`
- editor and OS junk

The final cleanup removes Python caches and the local `.venv/` from the
submission tree after validation. Required source, tests, docs, datasets, subject
PDF, root scripts, Makefile, requirements, and fixtures are preserved.

## Source Scan

The repository was scanned for absolute personal paths, debug output,
mandatory-behavior placeholder notes, stale current milestone claims,
internal coordination text in public README/source, hidden truth access,
hardcoded predictions, secrets, and generated artifacts.

Corrections:

- Replaced absolute local repository paths in `docs/phases/phase_00_repository_audit.md`
  with repository-relative paths.
- Replaced the current status review-process wording with `Next approved
  milestone: none`.

Historical phase notes still mention earlier placeholder states and
`dataset_truth.csv` only as historical or negative evidence. The production
source contains no hidden truth access, hardcoded predictions, or debug prints.

## Environment

- Python: `3.12.3`
- NumPy: `2.5.1`
- Matplotlib: `3.11.1`

## Final Mandatory Commands

All six mandatory commands exited `0`:

```text
.venv/bin/python describe.py data/dataset_train.csv
MPLBACKEND=Agg .venv/bin/python histogram.py data/dataset_train.csv --save /tmp/final_hist.png
MPLBACKEND=Agg .venv/bin/python scatter_plot.py data/dataset_train.csv --save /tmp/final_scatter.png
MPLBACKEND=Agg .venv/bin/python pair_plot.py data/dataset_train.csv --save /tmp/final_pair.png
.venv/bin/python logreg_train.py data/dataset_train.csv --output /tmp/final_weights.json
.venv/bin/python logreg_predict.py data/dataset_test.csv /tmp/final_weights.json --output /tmp/final_houses.csv
```

Final artifact checks:

| Artifact | Size | Validation |
|---|---:|---|
| `/tmp/final_hist.png` | `44790` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/final_scatter.png` | `72408` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/final_pair.png` | `2237741` bytes | PNG signature `89504e470d0a1a0a` |
| `/tmp/final_weights.json` | `6019` bytes | model reload succeeds |
| `/tmp/final_houses.csv` | `5734` bytes | exact header and 400 predictions |

Prediction CSV:

- header: `Index,Hogwarts House`
- rows: `400`
- indices preserved: yes
- valid classes only: yes
- distribution: Gryffindor `79`, Hufflepuff `144`, Ravenclaw `114`,
  Slytherin `63`

Model dimensions:

- classes: Gryffindor, Hufflepuff, Ravenclaw, Slytherin
- feature count: `10`
- weight dimensions: `11`, `11`, `11`, `11`

## Frozen Model Decisions

Frozen features:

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

Frozen training configuration:

- learning rate: `0.1`
- max iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`

## Frozen Accuracy Gate

The frozen deterministic validation seeds still produce:

| Seed | Accuracy |
|---:|---:|
| `42` | `0.9875` |
| `1337` | `0.98125` |
| `2026` | `0.98125` |

- minimum: `0.98125`
- mean: `0.9833333333333334`

No hidden labels, `dataset_truth.csv`, or test-label tuning were used.

## Final Validation Commands

- `.venv/bin/python -m unittest discover -s tests -v`
- `MPLBACKEND=Agg make check`
- `.venv/bin/python tools/forbidden_api_audit.py`
- py_compile over every current production and test Python file
- all six mandatory commands listed above
- frozen three-seed validation probe
- `sha256sum subject/en.subject.pdf data/dataset_train.csv data/dataset_test.csv`
- `git diff --check`
- `git status --short --untracked-files=all`
- `git ls-files`
- `git check-ignore -v` on generated/local and required paths

Results:

- full unittest count: `411`
- `make check`: passed
- forbidden API audit: `FORBIDDEN API AUDIT PASSED: scanned 26 production Python files`
- py_compile: passed
- `git diff --check`: passed

## Input Integrity

- subject: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- train: `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`
- test: `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`

## Git Audit

Before final staging, only `README.md` is tracked by Git. The completed project
files are largely untracked and should be reviewed before a final commit.

Files intentionally ignored:

- `.venv/`
- `__pycache__/`
- `*.py[cod]`
- `weights.json`
- `houses.csv`
- `*.png`
- `*.tmp`
- `*.model.json`
- `*.predictions.csv`
- editor and OS junk

Required files are not ignored:

- root scripts
- `README.md`
- `requirements.txt`
- `Makefile`
- `.gitignore`
- `src/`
- `tests/`
- `docs/`
- `data/`
- `subject/`

## Proposed Commit Contents

The final 42 submission commit should include all non-ignored mandatory project
files: root entrypoints, source modules, tests, fixtures, documentation, verified
datasets, subject PDF, requirements, Makefile, and `.gitignore`.

`DSLR_42_MASTER_BUILD_PLAN.md` remains preserved in the workspace but is not
proposed for the 42 submission commit because it is an internal coordination
plan, not a mandatory project artifact.

Do not include `.venv/`, Python caches, `weights.json`, `houses.csv`, generated
PNG files, temporary model files, or local editor/OS files.

## Known Limitations

Hidden test accuracy is not measurable locally because no hidden labels are
available or used.

The full historical milestone documentation intentionally preserves earlier
phase states such as placeholder CLIs before later milestones implemented them.
