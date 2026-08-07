# Defense Notes

These notes are short answers for explaining the mandatory DSLR implementation.

## Why Logistic Regression Is Classification

Logistic regression models the probability of a binary class. The output is a
number between `0` and `1`, and a threshold or argmax rule converts that
probability into a class label.

## Sigmoid

The sigmoid function maps any real logit to a probability-like value:

```text
sigmoid(z) = 1 / (1 + exp(-z))
```

The implementation uses a stable branch form so very large positive or negative
inputs do not overflow.

## Binary Cross-Entropy

Binary cross-entropy measures how well predicted probabilities match `0` or `1`
labels. Correct confident predictions have low loss; incorrect confident
predictions have high loss.

The code computes the loss from logits with a stable expression to avoid
`log(0)`.

## Gradient Concept

The gradient tells how each weight should change to reduce loss. For logistic
regression, it is the average of `(prediction - label) * feature_value` over the
training rows.

## One Gradient Update

One full-batch update computes the gradient on every training row, then updates
all weights at the same time:

```text
new_weight = old_weight - learning_rate * gradient
```

## Learning Rate

The learning rate controls step size. If it is too small, training is slow. If
it is too large, loss may oscillate or become unstable. The frozen project value
is `0.1`.

## Why Scaling Matters

Course scores can have different numeric ranges. Population z-score scaling
keeps features on comparable scales, which makes gradient descent more stable
and makes one learning rate usable across all weights.

## Missing-Value Strategy

Missing selected feature values are replaced with the training-only mean for
that feature. Missing values are not converted to zero before fitting and rows
are not dropped.

## Why Preprocessing Fits Train Only

Validation and test data must simulate unseen data. Fitting means, scales, or
features on validation or test rows would leak information and inflate results.
The prediction path uses only parameters stored in the trained model.

## One-Vs-Rest

The project trains four binary classifiers, one per house. For each classifier,
the target house is `1` and all other houses are `0`.

## Why OvR Probabilities Need Not Sum To 1

Each one-vs-rest classifier is trained independently. Their outputs are four
separate binary probabilities, not one normalized softmax distribution.

## Final Class Selection

Prediction computes the four class probabilities and chooses the class with the
highest score. Exact ties are resolved by canonical house order:
`Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin`.

## Why Three Features Were Excluded

`Care of Magical Creatures` and `Arithmancy` had low house-discrimination scores
under the approved histogram ECDF metric. `Defense Against the Dark Arts` was
nearly perfectly redundant with `Astronomy`, so the earlier source-column
feature, `Astronomy`, was retained.

## Manual Quartiles

Quartiles use sorted finite values and linear interpolation at probabilities
`0.25`, `0.50`, and `0.75`. Missing values are ignored. No statistics library
percentile helper is used.

## Sample Vs Population Standard Deviation

`describe.py` uses sample standard deviation with denominator `n - 1` because it
matches the subject's descriptive-statistics requirement.

Preprocessing uses population standard deviation with denominator `n` because it
fits a deterministic scaling transform over the complete imputed training
matrix.

## Why The 98% Validation Result Is Credible

Validation uses deterministic stratified holdout splits with seeds `42`, `1337`,
and `2026`. Preprocessing is fitted only on split-train rows, validation rows are
transformed with stored split-train parameters, and metrics are calculated
manually.

Measured validation accuracies:

- seed `42`: `98.75%`
- seed `1337`: `98.125%`
- seed `2026`: `98.125%`
- minimum: `98.125%`
- mean: `98.3333%`

Hidden test accuracy is not measured or claimed.

## Forbidden Functions And Libraries Avoided

The project avoids pandas, scikit-learn, SciPy models and optimizers, seaborn
shortcuts, Python `statistics`, ready-made scalers or imputers, ready-made
logistic regression, ready-made one-vs-rest classifiers, and automatic
differentiation.

## Model Serialization

The trained model is stored as deterministic JSON in `weights.json`. It includes
schema metadata, class order, feature order, preprocessing parameters, training
configuration, training metadata, and one weight vector per house.

Prediction can load this file and run without the training dataset.

## Train Vs Predict Workflow

Training reads the labeled training CSV, fits preprocessing, trains four
one-vs-rest classifiers, validates the model state, and writes `weights.json`.

Prediction reads the test CSV and saved model, applies only the saved
preprocessing state, predicts one house per row, and writes `houses.csv` with the
exact header `Index,Hogwarts House`.
