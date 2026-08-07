"""Tests for leak-free preprocessing state and transformations."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    PREPROCESSING_SCHEMA_VERSION,
    ZERO_VARIANCE_EPSILON,
    DatasetFormatError,
    FeaturePreprocessingState,
    MissingColumnError,
    PreprocessingError,
    PreprocessingState,
    PreprocessingStateError,
    TransformedMatrix,
    ZeroVarianceFeatureError,
    fit_preprocessor,
    fit_transform_training,
    load_csv,
    preprocessing_state_from_dict,
    preprocessing_state_to_dict,
    transform_dataset,
    validate_preprocessing_state,
)


REAL_FEATURES = (
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
)

REAL_MISSING_COUNTS = {
    "Astronomy": 32,
    "Herbology": 33,
    "Divination": 39,
    "Muggle Studies": 35,
    "Ancient Runes": 35,
    "History of Magic": 43,
    "Transfiguration": 34,
    "Potions": 30,
    "Charms": 0,
    "Flying": 0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def column_mean(rows: tuple[tuple[float, ...], ...], column: int) -> float:
    return sum(row[column] for row in rows) / len(rows)


def column_population_std(rows: tuple[tuple[float, ...], ...], column: int) -> float:
    mean = column_mean(rows, column)
    return math.sqrt(sum((row[column] - mean) ** 2 for row in rows) / len(rows))


class TestFeatureContract(unittest.TestCase):
    def test_default_fit_uses_frozen_training_selection(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        state = fit_preprocessor(dataset)
        self.assertEqual(state.schema_version, PREPROCESSING_SCHEMA_VERSION)
        self.assertEqual(state.features, REAL_FEATURES)
        self.assertEqual(len(state.parameters), len(REAL_FEATURES))
        self.assertTrue(state.add_bias)

    def test_explicit_tuple_and_generator_features_work(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        tuple_state = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
        generator_state = fit_preprocessor(
            dataset,
            features=(name for name in ("Feature A", "Feature B")),
        )
        self.assertEqual(tuple_state.features, ("Feature A", "Feature B"))
        self.assertEqual(generator_state.features, ("Feature A", "Feature B"))

    def test_explicit_feature_contract_failures(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        cases = [
            (),
            ("Feature A", "Feature A"),
            ("",),
            (123,),
            ("Feature B", "Feature A"),
            ("Index",),
            ("Hogwarts House",),
            ("Metadata",),
        ]
        for features in cases:
            with self.subTest(features=features):
                with self.assertRaises(PreprocessingError):
                    fit_preprocessor(dataset, features=features)

    def test_missing_explicit_feature_raises_missing_column(self):
        dataset = load_csv(FIXTURES / "preprocessing_missing_feature.csv")
        with self.assertRaises(MissingColumnError):
            fit_preprocessor(dataset, features=("Feature A", "Feature B"))

    def test_caller_feature_collection_is_not_mutated(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        features = ["Feature A", "Feature B"]
        fit_preprocessor(dataset, features=features)
        self.assertEqual(features, ["Feature A", "Feature B"])


class TestImmutableModels(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        self.state, self.matrix = fit_transform_training(
            self.dataset,
            features=("Feature A", "Feature B"),
        )

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            self.state.add_bias = False
        with self.assertRaises(FrozenInstanceError):
            self.state.parameters[0].feature = "Changed"
        with self.assertRaises(FrozenInstanceError):
            self.matrix.includes_bias = False

    def test_nested_structures_are_tuples_and_counts_are_correct(self):
        self.assertIsInstance(self.state.features, tuple)
        self.assertIsInstance(self.state.parameters, tuple)
        self.assertIsInstance(self.matrix.rows, tuple)
        self.assertIsInstance(self.matrix.rows[0], tuple)
        self.assertEqual(self.matrix.row_count, 4)
        self.assertEqual(self.matrix.column_count, 3)
        self.assertEqual(self.matrix, transform_dataset(self.dataset, self.state))


class TestFitting(unittest.TestCase):
    def test_hand_calculated_fit_parameters(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
        first, second = state.parameters
        self.assertEqual(first.feature, "Feature A")
        self.assertAlmostEqual(first.imputation_value, 3.0)
        self.assertAlmostEqual(first.scaling_mean, 3.0)
        self.assertAlmostEqual(first.scaling_scale, math.sqrt(2.0))
        self.assertEqual(second.feature, "Feature B")
        self.assertAlmostEqual(second.imputation_value, 25.0)
        self.assertAlmostEqual(second.scaling_mean, 25.0)
        self.assertAlmostEqual(second.scaling_scale, math.sqrt(125.0))

    def test_basic_transformed_training_matrix_matches_hand_calculation(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        _, matrix = fit_transform_training(dataset, features=("Feature A", "Feature B"))
        expected = (
            (1.0, -math.sqrt(2.0), (10.0 - 25.0) / math.sqrt(125.0)),
            (1.0, 0.0, (20.0 - 25.0) / math.sqrt(125.0)),
            (1.0, 0.0, (30.0 - 25.0) / math.sqrt(125.0)),
            (1.0, math.sqrt(2.0), (40.0 - 25.0) / math.sqrt(125.0)),
        )
        for actual_row, expected_row in zip(matrix.rows, expected):
            for actual, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected_value)

    def test_add_bias_false_removes_bias_column(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        _, matrix = fit_transform_training(
            dataset,
            features=("Feature A", "Feature B"),
            add_bias=False,
        )
        self.assertFalse(matrix.includes_bias)
        self.assertEqual(matrix.column_count, 2)
        self.assertNotEqual(matrix.rows[0][0], 1.0)

    def test_fitting_failures(self):
        cases = [
            ("preprocessing_zero_variance.csv", ZeroVarianceFeatureError),
            ("preprocessing_all_missing.csv", PreprocessingError),
            ("header_only.csv", PreprocessingError),
            ("preprocessing_nonfinite.csv", PreprocessingError),
            ("preprocessing_malformed_numeric.csv", PreprocessingError),
        ]
        for fixture, error_type in cases:
            with self.subTest(fixture=fixture):
                dataset = load_csv(FIXTURES / fixture)
                with self.assertRaises(error_type):
                    fit_preprocessor(dataset, features=("Feature A",))

    def test_near_zero_variance_threshold(self):
        good_state = PreprocessingState(
            PREPROCESSING_SCHEMA_VERSION,
            ("Feature A",),
            (
                FeaturePreprocessingState(
                    "Feature A",
                    1.0,
                    1.0,
                    ZERO_VARIANCE_EPSILON * 2.0,
                ),
            ),
            True,
        )
        validate_preprocessing_state(good_state)
        bad_state = PreprocessingState(
            PREPROCESSING_SCHEMA_VERSION,
            ("Feature A",),
            (
                FeaturePreprocessingState(
                    "Feature A",
                    1.0,
                    1.0,
                    ZERO_VARIANCE_EPSILON,
                ),
            ),
            True,
        )
        with self.assertRaises(PreprocessingStateError):
            validate_preprocessing_state(bad_state)

    def test_repeated_fitting_and_dataset_are_stable(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        before_headers = list(dataset.headers)
        before_rows = [dict(row) for row in dataset.rows]
        first = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
        second = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
        self.assertEqual(first, second)
        self.assertEqual(dataset.headers, before_headers)
        self.assertEqual(dataset.rows, before_rows)


class TestTransformation(unittest.TestCase):
    def setUp(self):
        self.train = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        self.state = fit_preprocessor(self.train, features=("Feature A", "Feature B"))

    def test_reordered_and_extra_columns_transform_identically(self):
        reordered = load_csv(FIXTURES / "preprocessing_reordered_columns.csv")
        extra = load_csv(FIXTURES / "preprocessing_extra_columns.csv")
        self.assertEqual(
            transform_dataset(reordered, self.state),
            transform_dataset(extra, self.state),
        )

    def test_missing_required_and_malformed_values_fail(self):
        missing = load_csv(FIXTURES / "preprocessing_missing_feature.csv")
        with self.assertRaises(MissingColumnError):
            transform_dataset(missing, self.state)
        malformed = load_csv(FIXTURES / "preprocessing_malformed_numeric.csv")
        with self.assertRaises(DatasetFormatError):
            transform_dataset(malformed, self.state)
        nonfinite = load_csv(FIXTURES / "preprocessing_nonfinite.csv")
        with self.assertRaises(DatasetFormatError):
            transform_dataset(nonfinite, self.state)

    def test_validation_distribution_does_not_refit_or_clamp(self):
        validation = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        before = self.state
        matrix = transform_dataset(validation, self.state)
        self.assertEqual(self.state, before)
        self.assertEqual(matrix.row_count, 2)
        self.assertTrue(matrix.rows[0][1] > math.sqrt(2.0))
        self.assertAlmostEqual(matrix.rows[1][2], 0.0)
        self.assertTrue(all(math.isfinite(value) for row in matrix.rows for value in row))

    def test_transform_does_not_run_feature_selection_or_require_target(self):
        validation = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        with mock.patch(
            "dslr.preprocessing.selected_model_features",
            side_effect=AssertionError("selection leak"),
        ):
            matrix = transform_dataset(validation, self.state)
        self.assertEqual(matrix.row_count, 2)

    def test_transform_is_deterministic_and_does_not_mutate_inputs(self):
        validation = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        before_rows = [dict(row) for row in validation.rows]
        first = transform_dataset(validation, self.state)
        second = transform_dataset(validation, self.state)
        self.assertEqual(first, second)
        self.assertEqual(validation.rows, before_rows)


class TestStateSerialization(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        self.state = fit_preprocessor(
            self.dataset,
            features=("Feature A", "Feature B"),
        )

    def test_json_round_trip_preserves_state_and_transform(self):
        payload = preprocessing_state_to_dict(self.state)
        self.assertEqual(
            set(payload),
            {"schema_version", "features", "parameters", "add_bias"},
        )
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        restored = preprocessing_state_from_dict(decoded)
        self.assertEqual(restored, self.state)
        self.assertEqual(
            transform_dataset(self.dataset, restored),
            transform_dataset(self.dataset, self.state),
        )

    def test_payload_is_isolated_from_state(self):
        payload = preprocessing_state_to_dict(self.state)
        payload["features"][0] = "Changed"
        self.assertEqual(self.state.features[0], "Feature A")

    def test_malformed_payloads_fail(self):
        good = preprocessing_state_to_dict(self.state)
        cases = [
            None,
            {**good, "schema_version": 2},
            {key: value for key, value in good.items() if key != "features"},
            {**good, "unexpected": True},
            {**good, "features": "Feature A"},
            {**good, "parameters": "bad"},
            {**good, "add_bias": "yes"},
            {**good, "features": ["Feature A", "Feature A"]},
            {**good, "features": ["Feature B", "Feature A"]},
            {**good, "parameters": [good["parameters"][0]]},
            {
                **good,
                "parameters": [
                    {**good["parameters"][0], "scaling_scale": 0.0},
                    good["parameters"][1],
                ],
            },
            {
                **good,
                "parameters": [
                    {**good["parameters"][0], "imputation_value": True},
                    good["parameters"][1],
                ],
            },
            {
                **good,
                "parameters": [
                    {**good["parameters"][0], "scaling_mean": float("inf")},
                    good["parameters"][1],
                ],
            },
            {
                **good,
                "parameters": [
                    {key: value for key, value in good["parameters"][0].items() if key != "feature"},
                    good["parameters"][1],
                ],
            },
            {
                **good,
                "parameters": [
                    {**good["parameters"][0], "extra": "bad"},
                    good["parameters"][1],
                ],
            },
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(PreprocessingStateError):
                    preprocessing_state_from_dict(payload)


class TestRealDslrPreprocessing(unittest.TestCase):
    def test_real_train_and_test_transform_without_leakage(self):
        train_path = REPO_ROOT / "data" / "dataset_train.csv"
        test_path = REPO_ROOT / "data" / "dataset_test.csv"
        before_train = sha256(train_path)
        before_test = sha256(test_path)
        train = load_csv(train_path)
        test = load_csv(test_path)
        state, train_matrix = fit_transform_training(train)
        state_before_test = state

        self.assertEqual(state.features, REAL_FEATURES)
        self.assertEqual(len(state.parameters), 10)
        self.assertTrue(state.add_bias)

        for feature in REAL_FEATURES:
            self.assertEqual(train.get_column(feature).count(None), REAL_MISSING_COUNTS[feature])

        self.assertEqual(train_matrix.row_count, 1600)
        self.assertEqual(train_matrix.column_count, 11)
        for row in train_matrix.rows:
            self.assertEqual(row[0], 1.0)
            self.assertTrue(all(math.isfinite(value) for value in row))

        for index, feature in enumerate(REAL_FEATURES, start=1):
            self.assertAlmostEqual(column_mean(train_matrix.rows, index), 0.0, places=12)
            self.assertAlmostEqual(
                column_population_std(train_matrix.rows, index),
                1.0,
                places=12,
            )
            if REAL_MISSING_COUNTS[feature]:
                missing_row_index = train.get_column(feature).index(None)
                self.assertAlmostEqual(train_matrix.rows[missing_row_index][index], 0.0)

        with mock.patch(
            "dslr.preprocessing.selected_model_features",
            side_effect=AssertionError("test selection leak"),
        ):
            test_matrix = transform_dataset(test, state)
        self.assertEqual(state, state_before_test)
        self.assertEqual(test_matrix.row_count, 400)
        self.assertEqual(test_matrix.column_count, 11)
        for row in test_matrix.rows:
            self.assertEqual(row[0], 1.0)
            self.assertTrue(all(math.isfinite(value) for value in row))
        self.assertEqual(before_train, sha256(train_path))
        self.assertEqual(before_test, sha256(test_path))


class TestForbiddenShortcutAudit(unittest.TestCase):
    def test_preprocessing_uses_no_external_scaler_or_imputer(self):
        source = (SRC_ROOT / "dslr" / "preprocessing.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_import_roots = {
            "numpy",
            "pandas",
            "scipy",
            "sklearn",
            "statistics",
            "matplotlib",
            "seaborn",
        }
        forbidden_calls = {
            "StandardScaler",
            "MinMaxScaler",
            "RobustScaler",
            "SimpleImputer",
            "KNNImputer",
            "IterativeImputer",
            "normalize",
            "scale",
            "zscore",
            "nanmean",
            "nanstd",
            "mean",
            "std",
            "average",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_import_roots)
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                self.assertNotIn(root, forbidden_import_roots)
            elif isinstance(node, ast.Call):
                function = node.func
                if isinstance(function, ast.Name):
                    self.assertNotIn(function.id, forbidden_calls)
                elif isinstance(function, ast.Attribute):
                    self.assertNotIn(function.attr, forbidden_calls)

    def test_importing_preprocessing_is_safe(self):
        before_files = set(REPO_ROOT.iterdir())
        before_numpy = "numpy" in sys.modules
        before_pyplot = "matplotlib.pyplot" in sys.modules
        sys.modules.pop("dslr.preprocessing", None)
        module = importlib.import_module("dslr.preprocessing")
        after_files = set(REPO_ROOT.iterdir())
        self.assertTrue(hasattr(module, "fit_preprocessor"))
        self.assertEqual(before_files, after_files)
        self.assertEqual(before_numpy, "numpy" in sys.modules)
        self.assertEqual(before_pyplot, "matplotlib.pyplot" in sys.modules)


if __name__ == "__main__":
    unittest.main()
