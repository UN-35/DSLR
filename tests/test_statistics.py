"""Tests for the manual descriptive-statistics foundation."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import math
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    DescriptiveStatistics,
    StatisticsError,
    load_csv,
    manual_count,
    manual_iqr,
    manual_max,
    manual_mean,
    manual_min,
    manual_quantile,
    manual_sample_variance,
    manual_skewness,
    manual_std,
    manual_sum,
    manual_value_range,
    summarize,
)


INPUT_HASHES = {
    REPO_ROOT / "subject" / "en.subject.pdf": (
        "25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037"
    ),
    REPO_ROOT / "data" / "dataset_train.csv": (
        "4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f"
    ),
    REPO_ROOT / "data" / "dataset_test.csv": (
        "eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestHandCalculatedStatistics(unittest.TestCase):
    def assert_summary(
        self,
        values,
        count,
        total,
        mean,
        std,
        minimum,
        q1,
        median,
        q3,
        maximum,
    ):
        self.assertEqual(manual_count(values), count)
        self.assertAlmostEqual(manual_sum(values), total)
        self.assertAlmostEqual(manual_mean(values), mean)
        self.assertAlmostEqual(manual_std(values), std)
        self.assertAlmostEqual(manual_min(values), minimum)
        self.assertAlmostEqual(manual_quantile(values, 0.25), q1)
        self.assertAlmostEqual(manual_quantile(values, 0.50), median)
        self.assertAlmostEqual(manual_quantile(values, 0.75), q3)
        self.assertAlmostEqual(manual_max(values), maximum)
        summary = summarize(values)
        self.assertEqual(summary.count, count)
        self.assertAlmostEqual(summary.mean, mean)
        self.assertAlmostEqual(summary.std, std)
        self.assertAlmostEqual(summary.sample_variance, std * std)
        self.assertAlmostEqual(summary.minimum, minimum)
        self.assertAlmostEqual(summary.q1, q1)
        self.assertAlmostEqual(summary.median, median)
        self.assertAlmostEqual(summary.q3, q3)
        self.assertAlmostEqual(summary.maximum, maximum)
        self.assertAlmostEqual(summary.value_range, maximum - minimum)
        self.assertAlmostEqual(summary.iqr, q3 - q1)

    def test_positive_odd_sized_input(self):
        self.assert_summary(
            [1, 2, 3, 4, 5],
            5,
            15.0,
            3.0,
            math.sqrt(2.5),
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        )

    def test_positive_even_sized_input(self):
        self.assert_summary(
            [1, 2, 3, 4],
            4,
            10.0,
            2.5,
            math.sqrt(5.0 / 3.0),
            1.0,
            1.75,
            2.5,
            3.25,
            4.0,
        )

    def test_negative_unsorted_input(self):
        self.assert_summary(
            [-1, -5, -3],
            3,
            -9.0,
            -3.0,
            2.0,
            -5.0,
            -4.0,
            -3.0,
            -2.0,
            -1.0,
        )

    def test_missing_values_are_ignored(self):
        self.assert_summary(
            [1, None, 3, None],
            2,
            4.0,
            2.0,
            math.sqrt(2.0),
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
        )

    def test_duplicate_values(self):
        self.assertEqual(summarize([2, 2, 4, 4]).median, 3.0)
        self.assertEqual(manual_count([2, 2, 4, 4]), 4)

    def test_repeated_constant_values(self):
        summary = summarize([7, 7, 7, 7])
        self.assertEqual(summary.std, 0.0)
        self.assertEqual(summary.minimum, 7.0)
        self.assertEqual(summary.maximum, 7.0)

    def test_decimal_values(self):
        summary = summarize([1.5, 2.5, 4.0])
        self.assertEqual(summary.count, 3)
        self.assertAlmostEqual(summary.mean, 8.0 / 3.0)

    def test_mixed_int_and_float_values(self):
        self.assertEqual(manual_sum([1, 2.5, 3]), 6.5)

    def test_unsorted_input_does_not_affect_quantiles(self):
        self.assertEqual(manual_quantile([10, 0, 5], 0.5), 5.0)


class TestBonusStatistics(unittest.TestCase):
    def test_known_sample_variance(self):
        self.assertAlmostEqual(manual_sample_variance([1, 2, 3, 4]), 5.0 / 3.0)
        self.assertAlmostEqual(summarize([1, 2, 3, 4]).sample_variance, 5.0 / 3.0)

    def test_variance_matches_standard_deviation_squared(self):
        values = [-2.5, 0.5, 4.5, 9.5]
        summary = summarize(values)
        self.assertAlmostEqual(summary.sample_variance, summary.std * summary.std)

    def test_value_range(self):
        self.assertEqual(manual_value_range([-3, 4.5, 10]), 13.0)
        self.assertEqual(summarize([-3, 4.5, 10]).value_range, 13.0)

    def test_iqr_reuses_quantile_policy(self):
        values = [1, 2, 3, 4]
        self.assertEqual(manual_iqr(values), 1.5)
        self.assertEqual(summarize(values).iqr, 1.5)

    def test_missing_count_tracks_none_values(self):
        self.assertEqual(summarize([1, None, 3, None]).missing_count, 2)

    def test_positive_skewness(self):
        self.assertGreater(manual_skewness([1, 1, 1, 10]), 0.0)

    def test_negative_skewness(self):
        self.assertLess(manual_skewness([-10, -1, -1, -1]), 0.0)

    def test_symmetric_data_has_zero_skewness(self):
        self.assertAlmostEqual(manual_skewness([-2, -1, 0, 1, 2]), 0.0)

    def test_constant_data_has_undefined_skewness(self):
        summary = summarize([7, 7, 7, 7])
        self.assertEqual(summary.sample_variance, 0.0)
        self.assertIsNone(summary.skewness)

    def test_too_few_values_have_undefined_variance_and_skewness(self):
        summary = summarize([42])
        self.assertIsNone(summary.sample_variance)
        self.assertIsNone(summary.std)
        self.assertIsNone(summary.skewness)

    def test_bonus_statistics_handle_missing_negative_and_decimal_values(self):
        summary = summarize([-1.5, None, 0.5, 2.5])
        self.assertEqual(summary.missing_count, 1)
        self.assertAlmostEqual(summary.value_range, 4.0)
        self.assertAlmostEqual(summary.iqr, 2.0)
        self.assertAlmostEqual(summary.sample_variance, 4.0)


class TestInputShapesAndPolicies(unittest.TestCase):
    def test_tuple_input(self):
        self.assertEqual(manual_mean((2, 4, 6)), 4.0)

    def test_generator_input(self):
        values = (value for value in [1, 2, 3])
        self.assertEqual(summarize(values).maximum, 3.0)

    def test_empty_input(self):
        self.assertEqual(manual_count([]), 0)
        self.assertEqual(manual_sum([]), 0.0)
        self.assertIsNone(manual_mean([]))
        self.assertIsNone(manual_std([]))
        self.assertIsNone(manual_min([]))
        self.assertIsNone(manual_max([]))
        self.assertIsNone(manual_quantile([], 0.5))
        self.assertEqual(
            summarize([]),
            DescriptiveStatistics(0, None, None, None, None, None, None, None),
        )

    def test_only_none_input(self):
        self.assertEqual(manual_count([None, None]), 0)
        self.assertEqual(manual_sum([None, None]), 0.0)
        self.assertIsNone(summarize([None, None]).mean)

    def test_single_value_input(self):
        summary = summarize([42])
        self.assertEqual(summary.count, 1)
        self.assertEqual(summary.mean, 42.0)
        self.assertIsNone(summary.std)
        self.assertEqual(summary.minimum, 42.0)
        self.assertEqual(summary.q1, 42.0)
        self.assertEqual(summary.median, 42.0)
        self.assertEqual(summary.q3, 42.0)
        self.assertEqual(summary.maximum, 42.0)

    def test_two_value_input(self):
        summary = summarize([1, 5])
        self.assertEqual(summary.std, math.sqrt(8.0))
        self.assertEqual(summary.q1, 2.0)
        self.assertEqual(summary.median, 3.0)
        self.assertEqual(summary.q3, 4.0)

    def test_quantile_endpoint_probabilities(self):
        values = [4, 1, 9, 16]
        self.assertEqual(manual_quantile(values, 0.0), manual_min(values))
        self.assertEqual(manual_quantile(values, 1.0), manual_max(values))

    def test_quartile_probabilities(self):
        values = [1, 2, 3, 4]
        self.assertEqual(manual_quantile(values, 0.25), 1.75)
        self.assertEqual(manual_quantile(values, 0.50), 2.5)
        self.assertEqual(manual_quantile(values, 0.75), 3.25)

    def test_input_list_is_not_mutated(self):
        values = [3, 1, None, 2]
        original = list(values)
        summarize(values)
        manual_quantile(values, 0.5)
        self.assertEqual(values, original)

    def test_summary_dataclass_is_frozen(self):
        summary = summarize([1, 2, 3])
        with self.assertRaises(FrozenInstanceError):
            summary.count = 10

    def test_repeated_calls_are_deterministic(self):
        values = [5, None, 1, 5, 3]
        self.assertEqual(summarize(values), summarize(values))


class TestInvalidValues(unittest.TestCase):
    def assert_statistics_error_for_value(self, value):
        for func in [
            manual_count,
            manual_sum,
            manual_mean,
            manual_std,
            manual_min,
            manual_max,
            manual_sample_variance,
            manual_value_range,
            manual_iqr,
            manual_skewness,
            summarize,
        ]:
            with self.subTest(func=func.__name__, value=repr(value)):
                with self.assertRaises(StatisticsError) as cm:
                    func([1, value, 3])
                message = str(cm.exception)
                self.assertIn("position", message)
                self.assertIn(repr(value), message)

        with self.subTest(func="manual_quantile", value=repr(value)):
            with self.assertRaises(StatisticsError) as cm:
                manual_quantile([1, value, 3], 0.5)
            self.assertIn(repr(value), str(cm.exception))

    def test_true_is_rejected(self):
        self.assert_statistics_error_for_value(True)

    def test_false_is_rejected(self):
        self.assert_statistics_error_for_value(False)

    def test_numeric_string_is_rejected(self):
        self.assert_statistics_error_for_value("42")

    def test_text_string_is_rejected(self):
        self.assert_statistics_error_for_value("not-a-number")

    def test_nan_is_rejected(self):
        self.assert_statistics_error_for_value(float("nan"))

    def test_positive_infinity_is_rejected(self):
        self.assert_statistics_error_for_value(float("inf"))

    def test_negative_infinity_is_rejected(self):
        self.assert_statistics_error_for_value(float("-inf"))

    def test_arbitrary_object_is_rejected(self):
        self.assert_statistics_error_for_value(object())

    def assert_invalid_probability(self, probability):
        with self.assertRaises(StatisticsError) as cm:
            manual_quantile([1, 2, 3], probability)
        message = str(cm.exception)
        self.assertIn("probability", message)
        self.assertIn(repr(probability), message)

    def test_probability_below_zero_is_rejected(self):
        self.assert_invalid_probability(-0.01)

    def test_probability_above_one_is_rejected(self):
        self.assert_invalid_probability(1.01)

    def test_probability_bool_is_rejected(self):
        self.assert_invalid_probability(True)

    def test_probability_string_is_rejected(self):
        self.assert_invalid_probability("0.5")

    def test_probability_nan_is_rejected(self):
        self.assert_invalid_probability(float("nan"))

    def test_probability_positive_infinity_is_rejected(self):
        self.assert_invalid_probability(float("inf"))

    def test_probability_negative_infinity_is_rejected(self):
        self.assert_invalid_probability(float("-inf"))


class TestImportSafety(unittest.TestCase):
    def test_importing_statistics_requires_no_numpy_or_matplotlib(self):
        forbidden_before = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        import dslr.statistics as statistics_module

        self.assertTrue(hasattr(statistics_module, "summarize"))
        forbidden_after = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        self.assertEqual(forbidden_before, forbidden_after)

    def test_importing_dslr_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            importlib.import_module("dslr")
            self.assertFalse(marker.exists())

    def test_importing_statistics_file_performs_no_io(self):
        before = set((REPO_ROOT / "tests" / "fixtures").iterdir())
        spec = importlib.util.spec_from_file_location(
            "statistics_import_safety",
            SRC_ROOT / "dslr" / "statistics.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        sys.modules["statistics_import_safety"] = module
        spec.loader.exec_module(module)
        sys.modules.pop("statistics_import_safety", None)
        self.assertEqual(before, set((REPO_ROOT / "tests" / "fixtures").iterdir()))


class TestRealDslrSmoke(unittest.TestCase):
    def test_real_train_index_summary_read_only(self):
        path = REPO_ROOT / "data" / "dataset_train.csv"
        before = sha256(path)
        dataset = load_csv(path)
        summary = summarize(dataset.numeric_values("Index"))
        after = sha256(path)
        self.assertEqual(before, after)
        self.assertEqual(after, INPUT_HASHES[path])
        self.assertEqual(summary.count, 1600)
        self.assertEqual(summary.mean, 799.5)
        self.assertAlmostEqual(summary.std, 462.0245303732981)
        self.assertEqual(summary.minimum, 0.0)
        self.assertEqual(summary.q1, 399.75)
        self.assertEqual(summary.median, 799.5)
        self.assertEqual(summary.q3, 1199.25)
        self.assertEqual(summary.maximum, 1599.0)

    def test_real_test_index_summary_read_only(self):
        path = REPO_ROOT / "data" / "dataset_test.csv"
        before = sha256(path)
        dataset = load_csv(path)
        summary = summarize(dataset.numeric_values("Index"))
        after = sha256(path)
        self.assertEqual(before, after)
        self.assertEqual(after, INPUT_HASHES[path])
        self.assertEqual(summary.count, 400)
        self.assertEqual(summary.mean, 199.5)
        self.assertAlmostEqual(summary.std, 115.61430130683084)
        self.assertEqual(summary.minimum, 0.0)
        self.assertEqual(summary.q1, 99.75)
        self.assertEqual(summary.median, 199.5)
        self.assertEqual(summary.q3, 299.25)
        self.assertEqual(summary.maximum, 399.0)

    def test_course_column_with_missing_source_cells_can_be_summarized(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        raw_values = dataset.get_column("Arithmancy")
        self.assertIn(None, raw_values)
        summary = summarize(dataset.numeric_values("Arithmancy"))
        self.assertEqual(summary.count, 1566)
        self.assertIsInstance(summary.mean, float)

    def test_input_hashes_remain_unchanged(self):
        for path, expected in INPUT_HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(sha256(path), expected)


class TestForbiddenCallAudit(unittest.TestCase):
    def test_statistics_module_avoids_forbidden_imports_and_calls(self):
        forbidden_imports = {
            "numpy",
            "pandas",
            "statistics",
            "scipy",
            "sklearn",
            "matplotlib",
            "seaborn",
        }
        forbidden_names = {"len", "sum", "min", "max"}
        forbidden_attributes = {
            "count",
            "mean",
            "average",
            "std",
            "stdev",
            "pstdev",
            "variance",
            "pvariance",
            "median",
            "percentile",
            "quantile",
            "describe",
            "fsum",
            "nanmean",
            "nanstd",
            "nanmin",
            "nanmax",
        }
        tree = ast.parse((SRC_ROOT / "dslr" / "statistics.py").read_text())
        imported = set()
        called_names = set()
        called_attributes = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called_attributes.add(node.func.attr)
        self.assertTrue(forbidden_imports.isdisjoint(imported))
        self.assertTrue(forbidden_names.isdisjoint(called_names))
        self.assertTrue(forbidden_attributes.isdisjoint(called_attributes))
