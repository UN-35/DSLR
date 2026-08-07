# Model Decisions

This document freezes the mandatory model decisions after Milestone 13.

## Feature Contract

The final model uses exactly these 10 features in source-column order:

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

This is unchanged from the Milestone 7 feature-selection decision.

## Hyperparameters

Final frozen one-vs-rest binary training configuration:

- learning rate: `0.1`
- maximum iterations: `5000`
- tolerance: `1e-9`
- minimum iterations: `1`

No tuning was required because the baseline configuration reached at least 98%
accuracy on every deterministic stratified validation seed.

## Validation Method

Milestone 13 uses deterministic stratified holdout validation:

- stratification column: `Hogwarts House`
- validation fraction: `0.20`
- seeds: `42`, `1337`, `2026`
- split-train preprocessing fit only on split-train rows
- validation transformed only with split-train preprocessing state
- one-vs-rest classifiers trained only on split-train rows
- validation metrics calculated manually
- no `dataset_test.csv`, `dataset_truth.csv`, or hidden labels used

## Results

Baseline seed `42`:

- accuracy: `0.9875`
- split rows: `1280` train, `320` validation
- per-class: Gryffindor `64/65`, Hufflepuff `106/106`, Ravenclaw `87/89`, Slytherin `59/60`

Three-seed robustness:

| Seed | Accuracy |
|---:|---:|
| `42` | `0.9875` |
| `1337` | `0.98125` |
| `2026` | `0.98125` |

- mean accuracy: `0.9833333333333334`
- minimum accuracy: `0.98125`

The minimum observed deterministic validation accuracy is above the mandatory
98% threshold.

## Final Full-Training Smoke

Training on the full labeled training set with the frozen decisions produced:

- full-training accuracy: `0.981875`
- model dimensions: 4 classifiers, 10 features, 11 weights per classifier

The final smoke generated `/tmp/dslr_weights.json` and `/tmp/houses.csv` from
`data/dataset_test.csv` structurally only. Hidden test accuracy was not measured
or claimed.

## Prediction Contract

Prediction must use the feature names and preprocessing parameters serialized in
the model file. Prediction must not derive feature selection from test data,
refit preprocessing on test data, retrain classifiers, or inspect test labels.
