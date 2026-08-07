# Feature Selection Notes

This document records the visualization evidence and the final feature contract frozen after Milestone 7.

## Evidence

Describe output confirmed the numerical course-score columns and their missing-value profiles. It did not by itself select model features.

Histogram analysis found `Care of Magical Creatures` as the most homogeneous course between houses under the approved average pairwise ECDF-distance metric. The two lowest scores are below the project threshold:

- `Care of Magical Creatures`: `0.06356550894919492`
- `Arithmancy`: `0.06946663894999101`

Scatter analysis found `Astronomy` and `Defense Against the Dark Arts` are perfectly inversely related under manual Pearson correlation:

- signed correlation: `-0.9999999999999987`
- absolute correlation: `0.9999999999999987`
- paired observations: `1537`

Pair-plot analysis rendered all 13 course candidates, showed per-house diagonal distributions, lower-triangle scatter plots, and upper-triangle signed correlation evidence.

## Approved Thresholds

- Homogeneity exclusion threshold: `0.10`
- Redundancy absolute-correlation threshold: `0.999999`

Low-discrimination exclusions are applied before redundancy exclusions.

## Final Selected Features

The final logistic-regression feature contract is frozen as these 10 features in source-column order:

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

## Exclusions

- `Care of Magical Creatures`: low house discrimination, evidence `0.06356550894919492`
- `Arithmancy`: low house discrimination, evidence `0.06946663894999101`
- `Defense Against the Dark Arts`: redundant with `Astronomy`, absolute correlation `0.9999999999999987`

`Astronomy` is retained over `Defense Against the Dark Arts` because it appears earlier in source-column order.

## Contract

Feature selection is derived only from `data/dataset_train.csv`, which contains the labels. Do not use `data/dataset_test.csv`, test labels, or `dataset_truth.csv` to choose features.

The training milestone must serialize the selected feature names into the model file. Prediction must use the feature list stored by training rather than deriving a new list from test data.

## Preprocessing Contract

Milestone 8 implements preprocessing around this frozen contract:

- feature selection is fitted only from labeled training data
- the selected 10 feature names are stored in preprocessing/model state
- prediction uses the stored names and stored order
- prediction never derives features from test labels
- extra columns are ignored during transformation
- missing required model columns fail explicitly
- validation/test column order does not control model order

Status: final feature contract approved after Milestone 7 and preserved through
Milestone 15. Deterministic holdout validation with the frozen classifier
reached a minimum accuracy of `0.98125` and a mean accuracy of
`0.9833333333333334`. Hidden test accuracy is not measured or claimed.
