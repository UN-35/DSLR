# Dataset Audit

## Audit Scope

This is documentation-only audit tooling. The inspection used Python standard-library modules (`csv`, `hashlib`, `json`, `math`, `pathlib`, `collections`) and explicit loops. It is separate from future mandatory project code.

No student source code, model files, predictions, notebooks, tests, plots, README implementation details, or generated `houses.csv` files were inspected or copied.

## Dataset Retrieval

Downloaded only the authorized raw CSV data files into `/tmp/dslr_dataset_verification/`.

| Source | Train URL | Test URL |
|---|---|---|
| A | `https://raw.githubusercontent.com/shameleon/dslr-42/main/datasets/dataset_train.csv` | `https://raw.githubusercontent.com/shameleon/dslr-42/main/datasets/dataset_test.csv` |
| B | `https://raw.githubusercontent.com/Gleonett/DSLR/master/data/dataset_train.csv` | `https://raw.githubusercontent.com/Gleonett/DSLR/master/data/dataset_test.csv` |
| C | `https://raw.githubusercontent.com/framdani/Hogwarts-House-Prediction/main/datasets/dataset_train.csv` | `https://raw.githubusercontent.com/framdani/Hogwarts-House-Prediction/main/datasets/dataset_test.csv` |

## Source Consistency

| File group | Sources obtained | Byte-identical | Semantically identical | Accepted |
|---|---:|---|---|---|
| Train | 3 | yes | yes | yes |
| Test | 3 | yes | yes | yes |

Raw source hashes and sizes:

| File | Size | SHA-256 | Lines | Rows |
|---|---:|---|---:|---:|
| `source_a_train.csv` | 396,455 | `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f` | 1601 | 1600 |
| `source_b_train.csv` | 396,455 | `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f` | 1601 | 1600 |
| `source_c_train.csv` | 396,455 | `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f` | 1601 | 1600 |
| `source_a_test.csv` | 93,731 | `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88` | 401 | 400 |
| `source_b_test.csv` | 93,731 | `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88` | 401 | 400 |
| `source_c_test.csv` | 93,731 | `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88` | 401 | 400 |

All files use LF line endings, have no UTF-8 BOM, have final newlines, parse successfully with the standard-library CSV parser, and have consistent 19-field rows.

## Installed Dataset Copies

Selected source: Source A.

The selected files were copied byte-for-byte without normalization, rewriting, sorting, or cleaning.

| Repository file | Selected source | Size | SHA-256 | Source/destination match |
|---|---|---:|---|---|
| `data/dataset_train.csv` | `/tmp/dslr_dataset_verification/source_a_train.csv` | 396,455 | `4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f` | yes |
| `data/dataset_test.csv` | `/tmp/dslr_dataset_verification/source_a_test.csv` | 93,731 | `eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88` | yes |

`dataset_truth.csv` was not downloaded.

## Headers And Dimensions

Train and test have identical headers in this order:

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

| Dataset | Rows | Columns | Row lengths | Duplicate headers | Malformed CSV rows |
|---|---:|---:|---|---:|---:|
| Train | 1600 | 19 | consistent, all 19 fields | 0 | 0 |
| Test | 400 | 19 | consistent, all 19 fields | 0 | 0 |

Schema comparison:

- Shared columns: all 19 columns listed above.
- Columns only in train: none.
- Columns only in test: none.
- Test schema is compatible with train excluding target: yes.
- Test includes `Hogwarts House`, but all 400 values are missing/empty.

## Target

- Target column: `Hogwarts House`
- Train target populated rows: 1600
- Test target populated rows: 0
- Labels: `Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin`

Train class distribution:

| House | Rows |
|---|---:|
| Gryffindor | 327 |
| Hufflepuff | 529 |
| Ravenclaw | 443 |
| Slytherin | 301 |

## Column Types

Numeric columns:

```text
Index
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

Non-numeric columns:

```text
Hogwarts House
First Name
Last Name
Birthday
Best Hand
```

`Index` is numeric but is an identifier, not a model feature.

## Missing Values

| Column | Train missing | Test missing |
|---|---:|---:|
| Index | 0 | 0 |
| Hogwarts House | 0 | 400 |
| First Name | 1 | 0 |
| Last Name | 0 | 1 |
| Birthday | 0 | 0 |
| Best Hand | 0 | 0 |
| Arithmancy | 34 | 13 |
| Astronomy | 32 | 13 |
| Herbology | 33 | 11 |
| Defense Against the Dark Arts | 31 | 8 |
| Divination | 39 | 6 |
| Muggle Studies | 35 | 10 |
| Ancient Runes | 35 | 8 |
| History of Magic | 43 | 11 |
| Transfiguration | 34 | 11 |
| Potions | 30 | 10 |
| Care of Magical Creatures | 40 | 8 |
| Charms | 0 | 0 |
| Flying | 0 | 0 |

## Malformed And Duplicate Findings

- Malformed CSV rows: none in train or test.
- Malformed non-empty values in numeric feature columns: none.
- Non-numeric metadata columns contain expected text/date/hand values and are not numeric candidates.
- Duplicate full rows: 0 in train, 0 in test.
- Duplicate headers: 0 in train, 0 in test.

## Index Behavior

| Dataset | Index exists | Present | Unique | Duplicates | Min | Max | Sequential zero-based | Suitable for `houses.csv` |
|---|---|---:|---|---:|---:|---:|---|---|
| Train | yes | 1600 | yes | 0 | 0 | 1599 | yes | yes |
| Test | yes | 400 | yes | 0 | 0 | 399 | yes | yes |

## Numerical Feature Ranges

| Feature | Train count | Train min | Train max | Train range | Test count | Test min | Test max | Test range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Index | 1600 | 0.000000 | 1599.000000 | 1599.000000 | 400 | 0.000000 | 399.000000 | 399.000000 |
| Arithmancy | 1566 | -24370.000000 | 104956.000000 | 129326.000000 | 387 | 4536.000000 | 99744.000000 | 95208.000000 |
| Astronomy | 1568 | -966.740546 | 1016.211940 | 1982.952486 | 387 | -802.725180 | 870.063498 | 1672.788678 |
| Herbology | 1567 | -10.295663 | 11.612895 | 21.908558 | 389 | -9.687662 | 9.678462 | 19.366124 |
| Defense Against the Dark Arts | 1569 | -10.162119 | 9.667405 | 19.829525 | 392 | -8.700635 | 8.027252 | 16.727887 |
| Divination | 1561 | -8.727000 | 10.032000 | 18.759000 | 394 | -8.183000 | 8.604000 | 16.787000 |
| Muggle Studies | 1565 | -1086.496835 | 1092.388611 | 2178.885445 | 390 | -1041.323658 | 939.317135 | 1980.640793 |
| Ancient Runes | 1565 | 283.869609 | 745.396220 | 461.526611 | 392 | 319.360250 | 667.674165 | 348.313915 |
| History of Magic | 1557 | -8.858993 | 11.889713 | 20.748706 | 389 | -7.189090 | 10.366995 | 17.556085 |
| Transfiguration | 1566 | 906.627320 | 1098.958201 | 192.330881 | 389 | 906.932050 | 1099.966073 | 193.034022 |
| Potions | 1570 | -4.697484 | 13.536762 | 18.234246 | 390 | -1.162060 | 13.390013 | 14.552073 |
| Care of Magical Creatures | 1560 | -3.313676 | 3.056546 | 6.370222 | 392 | -2.871119 | 3.205525 | 6.076644 |
| Charms | 1600 | -261.048920 | -225.428140 | 35.620780 | 400 | -259.866780 | -226.003820 | 33.862960 |
| Flying | 1600 | -181.470000 | 279.070000 | 460.540000 | 400 | -143.520000 | 282.430000 | 425.950000 |

Constant or near-constant numeric features: none.

## Obvious Risks For Later Milestones

- Missing numeric course scores require training-only imputation.
- Test has the target column present but completely empty; prediction must ignore it.
- `Index` is numeric but must be treated as an identifier, not a feature.
- Feature ranges differ by orders of magnitude, so gradient descent will need scaling.
- Class distribution is imbalanced, especially Hufflepuff versus Slytherin/Gryffindor.
- `Astronomy` and `Defense Against the Dark Arts` are perfectly negatively correlated in the train audit and must be investigated during visualization.
- Other high-correlation pairs worth investigating later include `History of Magic`/`Flying`, `Transfiguration`/`Flying`, `History of Magic`/`Transfiguration`, and `Muggle Studies`/`Charms`.
- No final model features were selected in Milestone 0.
