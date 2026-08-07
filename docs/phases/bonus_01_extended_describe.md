# Bonus 1 - Extended Describe Statistics

## Objective

Bonus 1 extends `describe.py` with additional descriptive statistics while
preserving the mandatory subject output contract. The original rows remain first
and unchanged:

1. Count
2. Mean
3. Std
4. Min
5. 25%
6. 50%
7. 75%
8. Max

The bonus rows are appended after the mandatory rows:

1. Variance
2. Range
3. IQR
4. Missing
5. Skewness

## Files Changed

- `src/dslr/statistics.py`
- `src/dslr/describe.py`
- `src/dslr/__init__.py`
- `tests/test_statistics.py`
- `tests/test_describe.py`
- `README.md`
- `docs/phases/bonus_01_extended_describe.md`

## Manual Formulas

Variance is sample variance, matching the mandatory sample standard deviation:

```text
sample_variance = sum((x_i - mean)^2) / (n - 1)
```

It is unavailable for fewer than two observed values. The standard deviation
continues to be `sqrt(sample_variance)`, so variance equals `Std^2` within
floating-point tolerance.

Range is:

```text
Range = Max - Min
```

It is unavailable when no numeric value is observed.

IQR is:

```text
IQR = Q3 - Q1
```

Both quartiles reuse the existing manual linear-interpolation quantile policy.

Missing count is computed at the describe layer as:

```text
Missing = dataset row count - observed numeric Count
```

This reflects source CSV rows rather than only the compact observed-value
sequence returned by `Dataset.numeric_values()`.

Skewness uses the population central-moment coefficient:

```text
m2 = sum((x_i - mean)^2) / n
m3 = sum((x_i - mean)^3) / n
skewness = m3 / m2^(3/2)
```

Skewness is unavailable for fewer than three observed values or for constant
data where the second central moment is zero. Unavailable values render as
`NaN`.

## Scope

This bonus changes only manual descriptive statistics and the describe table.
It does not change preprocessing, feature selection, logistic regression,
one-vs-rest classification, model serialization, prediction, validation,
frozen features, or frozen hyperparameters.

## Tests

Focused coverage was added for:

- known sample variance
- variance matching `Std^2`
- range
- IQR
- missing count
- positive skewness
- negative skewness
- symmetric near-zero skewness
- constant-data skewness behavior
- too-few-value behavior
- missing values
- negative and decimal values
- mandatory first-eight-row preservation
- deterministic describe output
- updated golden describe output

Final validation:

- focused statistics/describe tests: 119 passing
- full unittest suite: 426 passing
- forbidden API audit: passing
- `make check`: passing
- frozen validation seeds: `0.9875`, `0.98125`, `0.98125`

## Forbidden API Audit

The implementation does not use pandas, Python `statistics`, SciPy, scikit-learn,
NumPy statistical shortcuts, ready-made quantile/percentile helpers, or
ready-made skewness helpers. The existing AST audit remains the enforcement
mechanism for production code.
