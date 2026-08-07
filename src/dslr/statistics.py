"""Manual descriptive statistics for the DSLR project."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from dslr.errors import StatisticsError


@dataclass(frozen=True)
class DescriptiveStatistics:
    """Eight required describe fields for one numerical series."""

    count: int
    mean: float | None
    std: float | None
    minimum: float | None
    q1: float | None
    median: float | None
    q3: float | None
    maximum: float | None


def manual_count(values: Iterable[int | float | None]) -> int:
    """Count non-missing finite numerical values with an explicit loop."""
    count = 0
    for position, value in enumerate(values):
        if value is None:
            continue
        _validate_number(value, position)
        count += 1
    return count


def manual_sum(values: Iterable[int | float | None]) -> float:
    """Sum non-missing finite numerical values with an explicit accumulator."""
    total = 0.0
    for position, value in enumerate(values):
        if value is None:
            continue
        total += _validate_number(value, position)
    return total


def manual_mean(values: Iterable[int | float | None]) -> float | None:
    """Return the arithmetic mean, or None when no values are present."""
    total = 0.0
    count = 0
    for position, value in enumerate(values):
        if value is None:
            continue
        total += _validate_number(value, position)
        count += 1
    if count == 0:
        return None
    return total / count


def manual_std(values: Iterable[int | float | None]) -> float | None:
    """Return sample standard deviation using n - 1 in the denominator."""
    cleaned = _validated_values(values)
    return _std_validated(cleaned)


def manual_min(values: Iterable[int | float | None]) -> float | None:
    """Return the minimum non-missing value with an explicit loop."""
    current = None
    seen_value = False
    for position, value in enumerate(values):
        if value is None:
            continue
        parsed = _validate_number(value, position)
        if not seen_value or parsed < current:
            current = parsed
            seen_value = True
    return current


def manual_max(values: Iterable[int | float | None]) -> float | None:
    """Return the maximum non-missing value with an explicit loop."""
    current = None
    seen_value = False
    for position, value in enumerate(values):
        if value is None:
            continue
        parsed = _validate_number(value, position)
        if not seen_value or parsed > current:
            current = parsed
            seen_value = True
    return current


def manual_quantile(
    values: Iterable[int | float | None],
    probability: int | float,
) -> float | None:
    """Return a linearly interpolated quantile for probability 0.0 through 1.0."""
    parsed_probability = _validate_probability(probability)
    cleaned = _validated_values(values)
    return _quantile_validated(cleaned, parsed_probability)


def summarize(values: Iterable[int | float | None]) -> DescriptiveStatistics:
    """Return all eight mandatory descriptive-statistics fields."""
    cleaned = _validated_values(values)
    count = _count_validated(cleaned)
    return DescriptiveStatistics(
        count=count,
        mean=_mean_validated(cleaned, count),
        std=_std_validated(cleaned),
        minimum=_min_validated(cleaned),
        q1=_quantile_validated(cleaned, 0.25),
        median=_quantile_validated(cleaned, 0.50),
        q3=_quantile_validated(cleaned, 0.75),
        maximum=_max_validated(cleaned),
    )


def _validated_values(values: Iterable[int | float | None]) -> list[float]:
    cleaned: list[float] = []
    for position, value in enumerate(values):
        if value is None:
            continue
        cleaned.append(_validate_number(value, position))
    return cleaned


def _validate_number(value: int | float, position: int) -> float:
    if isinstance(value, bool):
        raise StatisticsError(
            f"invalid numerical value at position {position}: "
            f"{value!r} has unsupported type bool"
        )
    if not isinstance(value, (int, float)):
        raise StatisticsError(
            f"invalid numerical value at position {position}: "
            f"{value!r} has unsupported type {type(value).__name__}"
        )
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StatisticsError(
            f"invalid numerical value at position {position}: {value!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise StatisticsError(
            f"invalid numerical value at position {position}: "
            f"{value!r} is not finite"
        )
    return parsed


def _validate_probability(probability: int | float) -> float:
    if isinstance(probability, bool):
        raise StatisticsError(
            f"invalid quantile probability {probability!r}: "
            "unsupported type bool"
        )
    if not isinstance(probability, (int, float)):
        raise StatisticsError(
            f"invalid quantile probability {probability!r}: "
            f"unsupported type {type(probability).__name__}"
        )
    try:
        parsed = float(probability)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StatisticsError(
            f"invalid quantile probability {probability!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise StatisticsError(
            f"invalid quantile probability {probability!r}: not finite"
        )
    if parsed < 0.0 or parsed > 1.0:
        raise StatisticsError(
            f"invalid quantile probability {probability!r}: expected 0.0 to 1.0"
        )
    return parsed


def _count_validated(values: Iterable[float]) -> int:
    count = 0
    for _ in values:
        count += 1
    return count


def _mean_validated(values: Iterable[float], count: int | None = None) -> float | None:
    total = 0.0
    local_count = 0
    for value in values:
        total += value
        local_count += 1
    effective_count = local_count if count is None else count
    if effective_count == 0:
        return None
    return total / effective_count


def _std_validated(values: Iterable[float]) -> float | None:
    count = _count_validated(values)
    if count < 2:
        return None
    mean = _mean_validated(values, count)
    squared_total = 0.0
    for value in values:
        difference = value - mean
        squared_total += difference * difference
    return math.sqrt(squared_total / (count - 1))


def _min_validated(values: Iterable[float]) -> float | None:
    current = None
    seen_value = False
    for value in values:
        if not seen_value or value < current:
            current = value
            seen_value = True
    return current


def _max_validated(values: Iterable[float]) -> float | None:
    current = None
    seen_value = False
    for value in values:
        if not seen_value or value > current:
            current = value
            seen_value = True
    return current


def _quantile_validated(values: Iterable[float], probability: float) -> float | None:
    ordered = sorted(values)
    count = _count_validated(ordered)
    if count == 0:
        return None
    if count == 1:
        return ordered[0]

    position = (count - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    if lower_index == upper_index:
        return lower_value
    fraction = position - lower_index
    return lower_value + fraction * (upper_value - lower_value)
