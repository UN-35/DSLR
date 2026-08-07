# Phase 00 Repository Audit

## Repository Snapshot

- Repository root: project repository root
- Current Git branch: `main`
- Latest commit: `da7df03 Initial commit`
- Tracked files before this work: `README.md`
- Current repository state: audited starter repository with documentation, official subject PDF, and validated dataset copies

## Tree Summary

```text
.
+-- .agents
+-- .codex
+-- .git
+-- DSLR_42_MASTER_BUILD_PLAN.md
+-- README.md
+-- data
+   +-- dataset_test.csv
+   +-- dataset_train.csv
+-- docs
+   +-- DATASET_AUDIT.md
+   +-- PROJECT_STATUS.md
+   +-- REQUIREMENTS_TRACEABILITY.md
+   +-- phases
+       +-- phase_00_repository_audit.md
+-- subject
    +-- en.subject.pdf
```

No source files, tests, model files, generated prediction files, plots, dependency files, package directories, or project configuration files exist.

## Existing File Inventory

| Path | Category | Notes |
|---|---|---|
| `README.md` | documentation | Minimal tracked README. |
| `DSLR_42_MASTER_BUILD_PLAN.md` | documentation / roadmap | Untracked; preserved. |
| `subject/en.subject.pdf` | official subject | Version 5 DSLR subject, copied from local Windows Downloads. |
| `data/dataset_train.csv` | dataset | Byte-identical to selected validated Source A copy. |
| `data/dataset_test.csv` | dataset | Byte-identical to selected validated Source A copy. |
| `docs/PROJECT_STATUS.md` | documentation | Updated for Milestone 0 status. |
| `docs/DATASET_AUDIT.md` | documentation | Full dataset audit. |
| `docs/phases/phase_00_repository_audit.md` | documentation | This phase audit. |
| `docs/REQUIREMENTS_TRACEABILITY.md` | documentation | Verified against the Version 5 PDF. |

## Environment

| Check | Result |
|---|---|
| `python3 --version` | Python 3.12.3 |
| `python --version` | command not found |
| Python executable | `/usr/bin/python3` |
| Active virtual environment | none; `VIRTUAL_ENV` and `CONDA_PREFIX` are unset |
| NumPy | installed, version 2.4.3 |
| Matplotlib | not installed |
| PDF extraction | `pdfminer` and `pdfplumber` available |
| Dependency manifests | none found |

No dependencies were installed.

## Subject Verification

`subject/en.subject.pdf`:

- Title: Data Science x Logistic Regression
- Subtitle: Harry Potter and the Data Scientist
- Version: 5
- Size: 1,464,315 bytes
- SHA-256: `25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037`
- PDF signature: valid

The requirement matrix was verified against extracted PDF text using `pdfminer`.

## Dataset Verification

Three independent public mirrors were downloaded as raw CSV files only. All three train copies share SHA-256 `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f`. All three test copies share SHA-256 `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88`.

Source A was selected and copied byte-for-byte:

- `data/dataset_train.csv`: 396,455 bytes, 1600 rows, 19 columns
- `data/dataset_test.csv`: 93,731 bytes, 400 rows, 19 columns

Full schema and data-quality findings are recorded in `docs/DATASET_AUDIT.md`.

## Architecture Recommendation

Adopt the master-plan structure unchanged for Milestone 1.

Likely root entry-point locations:

- `describe.py`
- `histogram.py`
- `scatter_plot.py`
- `pair_plot.py`
- `logreg_train.py`
- `logreg_predict.py`

Proposed internal package path:

- `src/dslr/`

Selected dependency minimum:

- Python standard library, NumPy, and Matplotlib only.
- Proposed conservative minimums for later planning: Python `>=3.10`, NumPy `>=1.20`, Matplotlib `>=3.5`.

Model-file default name:

- `weights.json`

Expected course feature headers match actual data:

- Yes. The actual data contains the expected course columns: `Arithmancy`, `Astronomy`, `Herbology`, `Defense Against the Dark Arts`, `Divination`, `Muggle Studies`, `Ancient Runes`, `History of Magic`, `Transfiguration`, `Potions`, `Care of Magical Creatures`, `Charms`, and `Flying`.

## Unresolved Questions Before Milestone 1

- Should `requirements.txt` pin minimums only or exact versions?
- Should Milestone 1 add Matplotlib installation instructions only, or also local environment setup guidance?
- Should `Hogwarts House` be accepted in test only when empty, or should prediction tolerate the column being absent?

## Milestone 0 Completion State

Pass. Repository, subject, environment, and datasets have been audited; all uncertainty relevant to Milestone 1 is documented; no algorithm/source files were created.
