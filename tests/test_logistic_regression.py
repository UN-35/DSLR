"""Tests for binary logistic-regression math and batch gradient descent."""

from __future__ import annotations

import ast
import hashlib
import importlib
import math
import sys
import unittest
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    BinaryLogisticRegressionResult,
    BinaryTrainingConfig,
    LogisticRegressionError,
    MiniBatchTrainingConfig,
    OptimizationError,
    StochasticTrainingConfig,
    TrainingConfigurationError,
    binary_cross_entropy_from_logits,
    compute_binary_gradient,
    fit_preprocessor,
    load_csv,
    predict_binary_labels,
    predict_binary_logits,
    predict_binary_probabilities,
    stable_sigmoid,
    train_binary_logistic_regression,
    train_binary_logistic_regression_minibatch,
    train_binary_logistic_regression_sgd,
    transform_dataset,
    validate_binary_labels,
    validate_binary_training_config,
    validate_design_matrix,
    validate_minibatch_training_config,
    validate_stochastic_training_config,
    validate_weights,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestConfigurationValidation(unittest.TestCase):
    def test_defaults_validate_and_dataclass_is_frozen(self):
        config = validate_binary_training_config(None)
        self.assertEqual(config, BinaryTrainingConfig())
        self.assertEqual(config.learning_rate, 0.1)
        self.assertEqual(config.max_iterations, 5000)
        self.assertEqual(config.tolerance, 1e-9)
        self.assertEqual(config.minimum_iterations, 1)
        with self.assertRaises(FrozenInstanceError):
            config.learning_rate = 1.0

    def test_valid_custom_configuration(self):
        config = validate_binary_training_config(
            BinaryTrainingConfig(
                learning_rate=0.5,
                max_iterations=10,
                tolerance=0.0,
                minimum_iterations=0,
            )
        )
        self.assertEqual(config.learning_rate, 0.5)
        self.assertEqual(config.tolerance, 0.0)

    def test_invalid_configuration_values_fail(self):
        cases = [
            BinaryTrainingConfig(learning_rate=0.0),
            BinaryTrainingConfig(learning_rate=-1.0),
            BinaryTrainingConfig(learning_rate=float("nan")),
            BinaryTrainingConfig(learning_rate=float("inf")),
            BinaryTrainingConfig(learning_rate=True),
            BinaryTrainingConfig(max_iterations=0),
            BinaryTrainingConfig(max_iterations=-1),
            BinaryTrainingConfig(max_iterations=True),
            BinaryTrainingConfig(max_iterations=1.5),
            BinaryTrainingConfig(tolerance=-1.0),
            BinaryTrainingConfig(tolerance=float("nan")),
            BinaryTrainingConfig(tolerance=float("inf")),
            BinaryTrainingConfig(tolerance=True),
            BinaryTrainingConfig(minimum_iterations=-1),
            BinaryTrainingConfig(minimum_iterations=True),
            BinaryTrainingConfig(minimum_iterations=1.5),
            BinaryTrainingConfig(max_iterations=2, minimum_iterations=3),
        ]
        for config in cases:
            with self.subTest(config=config):
                with self.assertRaises(TrainingConfigurationError):
                    validate_binary_training_config(config)

    def test_sgd_configuration_validation(self):
        config = validate_stochastic_training_config(None)
        self.assertEqual(config, StochasticTrainingConfig())
        self.assertEqual(config.learning_rate, 0.01)
        self.assertEqual(config.epochs, 50)
        self.assertEqual(config.seed, 42)
        with self.assertRaises(FrozenInstanceError):
            config.epochs = 10

        valid = validate_stochastic_training_config(
            StochasticTrainingConfig(learning_rate=0.2, epochs=3, seed=-7)
        )
        self.assertEqual(valid.seed, -7)

        invalid = [
            StochasticTrainingConfig(learning_rate=0.0),
            StochasticTrainingConfig(learning_rate=-1.0),
            StochasticTrainingConfig(learning_rate=float("nan")),
            StochasticTrainingConfig(learning_rate=True),
            StochasticTrainingConfig(epochs=0),
            StochasticTrainingConfig(epochs=-1),
            StochasticTrainingConfig(epochs=True),
            StochasticTrainingConfig(epochs=1.5),
            StochasticTrainingConfig(seed=True),
            StochasticTrainingConfig(seed=1.5),
        ]
        for case in invalid:
            with self.subTest(case=case):
                with self.assertRaises(TrainingConfigurationError):
                    validate_stochastic_training_config(case)

    def test_minibatch_configuration_validation(self):
        config = validate_minibatch_training_config(None)
        self.assertEqual(config, MiniBatchTrainingConfig())
        self.assertEqual(config.learning_rate, 0.01)
        self.assertEqual(config.epochs, 50)
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.batch_size, 32)
        with self.assertRaises(FrozenInstanceError):
            config.batch_size = 16

        valid = validate_minibatch_training_config(
            MiniBatchTrainingConfig(
                learning_rate=0.2,
                epochs=3,
                seed=-7,
                batch_size=2,
            )
        )
        self.assertEqual(valid.seed, -7)
        self.assertEqual(valid.batch_size, 2)

        invalid = [
            MiniBatchTrainingConfig(learning_rate=0.0),
            MiniBatchTrainingConfig(learning_rate=-1.0),
            MiniBatchTrainingConfig(learning_rate=float("nan")),
            MiniBatchTrainingConfig(learning_rate=True),
            MiniBatchTrainingConfig(epochs=0),
            MiniBatchTrainingConfig(epochs=-1),
            MiniBatchTrainingConfig(epochs=True),
            MiniBatchTrainingConfig(epochs=1.5),
            MiniBatchTrainingConfig(seed=True),
            MiniBatchTrainingConfig(seed=1.5),
            MiniBatchTrainingConfig(batch_size=0),
            MiniBatchTrainingConfig(batch_size=-1),
            MiniBatchTrainingConfig(batch_size=True),
            MiniBatchTrainingConfig(batch_size=1.5),
        ]
        for case in invalid:
            with self.subTest(case=case):
                with self.assertRaises(TrainingConfigurationError):
                    validate_minibatch_training_config(case)


class TestInputValidation(unittest.TestCase):
    def test_valid_matrix_shapes(self):
        expected = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(validate_design_matrix(((1, 2), (3, 4))), expected)
        np.testing.assert_allclose(validate_design_matrix([[1, 2], [3, 4]]), expected)
        np.testing.assert_allclose(validate_design_matrix(expected), expected)
        np.testing.assert_allclose(
            validate_design_matrix((row for row in ((1, 2), (3, 4)))),
            expected,
        )

    def test_invalid_matrices_fail_without_mutating_source(self):
        source = [[1.0, 2.0], [3.0, 4.0]]
        before = [list(row) for row in source]
        validate_design_matrix(source)
        self.assertEqual(source, before)
        cases = [
            (),
            ((),),
            ((1.0,), (1.0, 2.0)),
            ((True, 1.0),),
            (("1", 2.0),),
            ((float("nan"), 2.0),),
            ((float("inf"), 2.0),),
            np.array([1.0, 2.0]),
        ]
        for matrix in cases:
            with self.subTest(matrix=matrix):
                with self.assertRaises(LogisticRegressionError):
                    validate_design_matrix(matrix)

    def test_label_validation(self):
        np.testing.assert_allclose(validate_binary_labels((0, 1)), np.array([0.0, 1.0]))
        np.testing.assert_allclose(validate_binary_labels((0.0, 1.0)), np.array([0.0, 1.0]))
        np.testing.assert_allclose(
            validate_binary_labels((value for value in (0, 1))),
            np.array([0.0, 1.0]),
        )
        validate_binary_labels((0, 1), expected_rows=2, require_both_classes=True)
        invalid = [
            (),
            (True, 1),
            ("0", 1),
            (-1, 1),
            (2, 1),
            (float("nan"), 1),
            (float("inf"), 1),
        ]
        for labels in invalid:
            with self.subTest(labels=labels):
                with self.assertRaises(LogisticRegressionError):
                    validate_binary_labels(labels)
        with self.assertRaises(LogisticRegressionError):
            validate_binary_labels((0, 1), expected_rows=3)
        with self.assertRaises(LogisticRegressionError):
            validate_binary_labels((0, 0), require_both_classes=True)
        with self.assertRaises(LogisticRegressionError):
            validate_binary_labels((1, 1), require_both_classes=True)

    def test_weight_validation(self):
        source = [0.1, -0.2]
        before = list(source)
        np.testing.assert_allclose(validate_weights(source, 2), np.array(source))
        self.assertEqual(source, before)
        invalid = [
            ([0.1], 2),
            ([True, 0.0], 2),
            (["0.1", 0.0], 2),
            ([float("nan"), 0.0], 2),
            ([float("inf"), 0.0], 2),
            ([0.0], True),
        ]
        for weights, expected_columns in invalid:
            with self.subTest(weights=weights):
                with self.assertRaises(LogisticRegressionError):
                    validate_weights(weights, expected_columns)


class TestMathematics(unittest.TestCase):
    def test_stable_sigmoid(self):
        self.assertEqual(stable_sigmoid(0.0), 0.5)
        self.assertGreater(stable_sigmoid(1.0), 0.5)
        self.assertLess(stable_sigmoid(-1.0), 0.5)
        self.assertLess(stable_sigmoid(-2.0), stable_sigmoid(-1.0))
        self.assertAlmostEqual(stable_sigmoid(-3.0), 1.0 - stable_sigmoid(3.0))
        self.assertAlmostEqual(stable_sigmoid(1000.0), 1.0)
        self.assertAlmostEqual(stable_sigmoid(-1000.0), 0.0)
        for value in (True, "0", float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(LogisticRegressionError):
                    stable_sigmoid(value)

    def test_logits_and_probabilities(self):
        matrix = ((1.0, 2.0), (1.0, -2.0))
        weights = (0.5, 0.25)
        self.assertEqual(predict_binary_logits(matrix, weights), (1.0, 0.0))
        probabilities = predict_binary_probabilities(matrix, weights)
        self.assertAlmostEqual(probabilities[0], stable_sigmoid(1.0))
        self.assertAlmostEqual(probabilities[1], 0.5)
        self.assertIsInstance(probabilities, tuple)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))

    def test_cross_entropy_loss(self):
        self.assertAlmostEqual(
            binary_cross_entropy_from_logits((0, 1), (0.0, 0.0)),
            math.log(2.0),
        )
        hand_loss = (
            math.log1p(math.exp(1.0))
            + (1.0 + math.log1p(math.exp(-1.0)))
        ) / 2.0
        self.assertAlmostEqual(
            binary_cross_entropy_from_logits((0, 1), (1.0, -1.0)),
            hand_loss,
        )
        self.assertLess(
            binary_cross_entropy_from_logits((0, 1), (-2.0, 2.0)),
            binary_cross_entropy_from_logits((0, 1), (0.0, 0.0)),
        )
        self.assertTrue(math.isfinite(binary_cross_entropy_from_logits((1,), (-1000.0,))))
        for labels, logits in [
            ((0, 1), (0.0,)),
            ((), ()),
            ((True,), (0.0,)),
            ((0,), ("bad",)),
        ]:
            with self.subTest(labels=labels, logits=logits):
                with self.assertRaises(LogisticRegressionError):
                    binary_cross_entropy_from_logits(labels, logits)

    def test_hand_calculated_gradient_and_one_step(self):
        matrix = ((1.0, 0.0), (1.0, 1.0))
        labels = (0.0, 1.0)
        weights = (0.0, 0.0)
        gradient = compute_binary_gradient(matrix, labels, weights)
        self.assertEqual(gradient, (0.0, -0.25))
        self.assertAlmostEqual(
            binary_cross_entropy_from_logits(labels, predict_binary_logits(matrix, weights)),
            math.log(2.0),
        )
        new_weights = tuple(weight - grad for weight, grad in zip(weights, gradient))
        self.assertEqual(new_weights, (0.0, 0.25))

    def test_analytical_gradient_matches_finite_difference(self):
        matrix = (
            (1.0, -1.5, 0.2),
            (1.0, 0.0, -0.3),
            (1.0, 1.2, 0.5),
            (1.0, 2.0, 1.5),
        )
        labels = (0.0, 0.0, 1.0, 1.0)
        weights = (0.1, -0.2, 0.3)
        analytical = compute_binary_gradient(matrix, labels, weights)
        epsilon = 1e-6
        numerical = []
        for index in range(len(weights)):
            plus = list(weights)
            minus = list(weights)
            plus[index] += epsilon
            minus[index] -= epsilon
            plus_loss = binary_cross_entropy_from_logits(
                labels,
                predict_binary_logits(matrix, plus),
            )
            minus_loss = binary_cross_entropy_from_logits(
                labels,
                predict_binary_logits(matrix, minus),
            )
            numerical.append((plus_loss - minus_loss) / (2.0 * epsilon))
        for actual, expected in zip(analytical, numerical):
            self.assertAlmostEqual(actual, expected, places=7)

    def test_threshold_predictions(self):
        matrix = ((1.0, 0.0), (1.0, 1.0))
        weights = (0.0, 1.0)
        self.assertEqual(predict_binary_labels(matrix, weights), (1, 1))
        self.assertEqual(predict_binary_labels(matrix, weights, threshold=0.6), (0, 1))
        self.assertEqual(predict_binary_labels(matrix, weights, threshold=0.0), (1, 1))
        self.assertEqual(predict_binary_labels(matrix, weights, threshold=1.0), (0, 0))
        for threshold in (True, "0.5", -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold):
                with self.assertRaises(LogisticRegressionError):
                    predict_binary_labels(matrix, weights, threshold=threshold)


class TestTrainingBehavior(unittest.TestCase):
    def test_simple_separable_fixture_learns(self):
        matrix = ((1.0, -2.0), (1.0, -1.0), (1.0, 1.0), (1.0, 2.0))
        labels = (0, 0, 1, 1)
        config = BinaryTrainingConfig(learning_rate=0.5, max_iterations=500, tolerance=1e-10, minimum_iterations=10)
        result = train_binary_logistic_regression(matrix, labels, config)
        self.assertLess(result.losses[-1], result.losses[0])
        self.assertTrue(any(abs(weight) > 0.0 for weight in result.weights))
        probabilities = predict_binary_probabilities(matrix, result.weights)
        self.assertLess(probabilities[0], probabilities[2])
        self.assertEqual(predict_binary_labels(matrix, result.weights), labels)
        self.assertEqual(result, train_binary_logistic_regression(matrix, labels, config))

    def test_nonzero_bias_fixture_and_explicit_initial_weights(self):
        matrix = ((1.0, 0.0), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0))
        labels = (0, 0, 0, 1)
        initial = (0.25, -0.1)
        config = BinaryTrainingConfig(learning_rate=0.2, max_iterations=300, tolerance=0.0)
        result = train_binary_logistic_regression(matrix, labels, config, initial_weights=initial)
        self.assertNotEqual(result.weights[0], initial[0])
        self.assertAlmostEqual(
            result.losses[0],
            binary_cross_entropy_from_logits(labels, predict_binary_logits(matrix, initial)),
        )
        self.assertLess(result.losses[-1], result.losses[0])
        self.assertEqual(initial, (0.25, -0.1))

    def test_overlapping_fixture_stays_finite(self):
        matrix = ((1.0, -1.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0))
        labels = (0, 1, 0, 1)
        result = train_binary_logistic_regression(
            matrix,
            labels,
            BinaryTrainingConfig(learning_rate=0.1, max_iterations=50, tolerance=0.0),
        )
        self.assertTrue(all(math.isfinite(value) for value in result.weights))
        self.assertTrue(all(math.isfinite(value) for value in result.losses))
        probabilities = predict_binary_probabilities(matrix, result.weights)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))

    def test_convergence_and_max_iteration_contracts(self):
        matrix = ((1.0, -1.0), (1.0, 1.0))
        labels = (0, 1)
        converged = train_binary_logistic_regression(
            matrix,
            labels,
            BinaryTrainingConfig(learning_rate=0.1, max_iterations=10, tolerance=1.0, minimum_iterations=1),
        )
        self.assertTrue(converged.converged)
        fixed = train_binary_logistic_regression(
            matrix,
            labels,
            BinaryTrainingConfig(learning_rate=0.1, max_iterations=7, tolerance=0.0, minimum_iterations=0),
        )
        self.assertFalse(fixed.converged)
        self.assertEqual(fixed.iterations_run, 7)
        self.assertEqual(len(fixed.losses), fixed.iterations_run + 1)

    def test_training_rejects_single_class_and_nonfinite_updates(self):
        with self.assertRaises(LogisticRegressionError):
            train_binary_logistic_regression(((1.0,), (2.0,)), (1, 1))
        with self.assertRaises(OptimizationError):
            train_binary_logistic_regression(
                ((1e308, 1e308), (1e308, -1e308)),
                (0, 1),
                BinaryTrainingConfig(learning_rate=1e308, max_iterations=2, tolerance=0.0),
            )

    def test_sgd_single_epoch_weight_update_is_hand_calculated(self):
        result = train_binary_logistic_regression_sgd(
            ((1.0, 0.0), (1.0, 1.0)),
            (0, 1),
            StochasticTrainingConfig(learning_rate=1.0, epochs=1, seed=0),
        )
        expected_second_probability = 1.0 / (1.0 + math.exp(0.5))
        expected_error = expected_second_probability - 1.0
        self.assertAlmostEqual(result.weights[0], -0.5 - expected_error)
        self.assertAlmostEqual(result.weights[1], -expected_error)
        self.assertEqual(result.iterations_run, 1)
        self.assertEqual(len(result.losses), 2)

    def test_sgd_is_deterministic_by_seed_and_seed_changes_weights(self):
        matrix = ((1.0, -2.0), (1.0, -1.0), (1.0, 1.0), (1.0, 2.0))
        labels = (0, 0, 1, 1)
        config = StochasticTrainingConfig(learning_rate=0.1, epochs=20, seed=42)
        first = train_binary_logistic_regression_sgd(matrix, labels, config)
        second = train_binary_logistic_regression_sgd(matrix, labels, config)
        different_seed = train_binary_logistic_regression_sgd(
            matrix,
            labels,
            StochasticTrainingConfig(learning_rate=0.1, epochs=20, seed=1337),
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first.weights, different_seed.weights)
        self.assertTrue(all(math.isfinite(value) for value in first.weights))
        self.assertTrue(all(math.isfinite(value) for value in first.losses))

    def test_sgd_improves_synthetic_separable_loss_without_mutating_inputs(self):
        matrix = [[1.0, -2.0], [1.0, -1.0], [1.0, 1.0], [1.0, 2.0]]
        labels = [0, 0, 1, 1]
        matrix_before = [list(row) for row in matrix]
        labels_before = list(labels)
        result = train_binary_logistic_regression_sgd(
            matrix,
            labels,
            StochasticTrainingConfig(learning_rate=0.1, epochs=40, seed=42),
        )
        self.assertLess(result.losses[-1], result.losses[0])
        self.assertEqual(matrix, matrix_before)
        self.assertEqual(labels, labels_before)
        self.assertEqual(predict_binary_labels(matrix, result.weights), (0, 0, 1, 1))

    def test_minibatch_full_batch_matches_hand_calculated_batch_update(self):
        result = train_binary_logistic_regression_minibatch(
            ((1.0, 0.0), (1.0, 1.0)),
            (0, 1),
            MiniBatchTrainingConfig(
                learning_rate=1.0,
                epochs=1,
                seed=0,
                batch_size=10,
            ),
        )
        self.assertAlmostEqual(result.weights[0], 0.0)
        self.assertAlmostEqual(result.weights[1], 0.25)
        self.assertEqual(result.iterations_run, 1)
        self.assertEqual(len(result.losses), 2)

    def test_minibatch_size_one_matches_sgd_for_same_seed(self):
        matrix = ((1.0, -2.0), (1.0, -1.0), (1.0, 1.0), (1.0, 2.0))
        labels = (0, 0, 1, 1)
        minibatch = train_binary_logistic_regression_minibatch(
            matrix,
            labels,
            MiniBatchTrainingConfig(
                learning_rate=0.1,
                epochs=8,
                seed=42,
                batch_size=1,
            ),
        )
        sgd = train_binary_logistic_regression_sgd(
            matrix,
            labels,
            StochasticTrainingConfig(learning_rate=0.1, epochs=8, seed=42),
        )
        self.assertEqual(minibatch, sgd)

    def test_minibatch_handles_partial_batch_improves_and_is_deterministic(self):
        matrix = [
            [1.0, -2.0],
            [1.0, -1.0],
            [1.0, 0.2],
            [1.0, 1.0],
            [1.0, 2.0],
        ]
        labels = [0, 0, 1, 1, 1]
        before_matrix = [list(row) for row in matrix]
        before_labels = list(labels)
        config = MiniBatchTrainingConfig(
            learning_rate=0.1,
            epochs=25,
            seed=42,
            batch_size=2,
        )
        first = train_binary_logistic_regression_minibatch(matrix, labels, config)
        second = train_binary_logistic_regression_minibatch(matrix, labels, config)
        different_seed = train_binary_logistic_regression_minibatch(
            matrix,
            labels,
            MiniBatchTrainingConfig(
                learning_rate=0.1,
                epochs=25,
                seed=1337,
                batch_size=2,
            ),
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first.weights, different_seed.weights)
        self.assertLess(first.losses[-1], first.losses[0])
        self.assertTrue(all(math.isfinite(value) for value in first.weights))
        self.assertTrue(all(math.isfinite(value) for value in first.losses))
        self.assertEqual(matrix, before_matrix)
        self.assertEqual(labels, before_labels)

    def test_result_is_immutable_and_detached(self):
        matrix = ((1.0, -1.0), (1.0, 1.0))
        labels = [0, 1]
        before_matrix = tuple(tuple(row) for row in matrix)
        before_labels = list(labels)
        result = train_binary_logistic_regression(matrix, labels, BinaryTrainingConfig(max_iterations=3, tolerance=0.0))
        self.assertIsInstance(result, BinaryLogisticRegressionResult)
        self.assertIsInstance(result.weights, tuple)
        self.assertIsInstance(result.losses, tuple)
        self.assertIsInstance(result.converged, bool)
        self.assertTrue(all(math.isfinite(value) for value in result.weights))
        with self.assertRaises(FrozenInstanceError):
            result.weights = ()
        self.assertEqual(matrix, before_matrix)
        self.assertEqual(labels, before_labels)
        self.assertNotIn("dataset", {field.name for field in fields(result)})
        self.assertNotIn("preprocessing", {field.name for field in fields(result)})


class TestPreprocessingIntegration(unittest.TestCase):
    def test_transformed_matrix_rows_are_accepted(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
        matrix = transform_dataset(dataset, state)
        labels = (0, 0, 1, 1)
        result = train_binary_logistic_regression(
            matrix.rows,
            labels,
            BinaryTrainingConfig(learning_rate=0.1, max_iterations=20, tolerance=0.0),
        )
        self.assertEqual(len(result.weights), matrix.column_count)
        self.assertEqual(matrix.features, ("Feature A", "Feature B"))
        self.assertEqual(matrix, transform_dataset(dataset, state))

    def test_add_bias_false_matrix_also_works(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fit_preprocessor(dataset, features=("Feature A", "Feature B"), add_bias=False)
        matrix = transform_dataset(dataset, state)
        result = train_binary_logistic_regression(
            matrix.rows,
            (0, 0, 1, 1),
            BinaryTrainingConfig(max_iterations=5, tolerance=0.0),
        )
        self.assertEqual(len(result.weights), 2)


class TestRealDslrBinarySmoke(unittest.TestCase):
    def test_slytherin_vs_rest_smoke_improves_majority_baseline(self):
        train_path = REPO_ROOT / "data" / "dataset_train.csv"
        before = sha256(train_path)
        dataset = load_csv(train_path)
        state = fit_preprocessor(dataset)
        matrix = transform_dataset(dataset, state)
        labels = tuple(1 if value == "Slytherin" else 0 for value in dataset.get_column("Hogwarts House"))
        self.assertEqual(matrix.row_count, 1600)
        self.assertEqual(matrix.column_count, 11)
        self.assertEqual(sum(labels), 301)
        self.assertEqual(len(labels) - sum(labels), 1299)
        config = BinaryTrainingConfig(
            learning_rate=0.1,
            max_iterations=5000,
            tolerance=1e-9,
            minimum_iterations=10,
        )
        result = train_binary_logistic_regression(matrix.rows, labels, config)
        repeated = train_binary_logistic_regression(matrix.rows, labels, config)
        self.assertEqual(result, repeated)
        self.assertLess(result.losses[-1], result.losses[0])
        probabilities = predict_binary_probabilities(matrix.rows, result.weights)
        self.assertTrue(all(math.isfinite(value) for value in probabilities))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))
        predictions = predict_binary_labels(matrix.rows, result.weights)
        self.assertEqual(len(predictions), 1600)
        correct = 0
        for predicted, actual in zip(predictions, labels):
            if predicted == actual:
                correct += 1
        accuracy = correct / len(labels)
        majority_baseline = (len(labels) - sum(labels)) / len(labels)
        self.assertGreater(accuracy, majority_baseline)
        self.assertEqual(before, sha256(train_path))
        self.assertFalse((REPO_ROOT / "weights.json").exists())
        self.assertFalse((REPO_ROOT / "houses.csv").exists())


class TestForbiddenShortcutAudit(unittest.TestCase):
    def test_logistic_module_avoids_external_models_optimizers_and_house_cases(self):
        source = (SRC_ROOT / "dslr" / "logistic_regression.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_import_roots = {
            "sklearn",
            "scipy",
            "statsmodels",
            "pandas",
            "tensorflow",
            "torch",
            "jax",
            "xgboost",
            "lightgbm",
        }
        forbidden_call_names = {
            "LogisticRegression",
            "SGDClassifier",
            "expit",
            "minimize",
            "fmin",
            "least_squares",
            "curve_fit",
            "Logit",
            "Sequential",
            "GradientTape",
            "autograd",
            "backward",
            "fit",
            "fit_predict",
            "binary_crossentropy",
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
                    self.assertNotIn(function.id, forbidden_call_names)
                elif isinstance(function, ast.Attribute):
                    self.assertNotIn(function.attr, forbidden_call_names)
        constants = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        for house in ("Slytherin", "Gryffindor", "Hufflepuff", "Ravenclaw"):
            self.assertNotIn(house, constants)

    def test_import_safety(self):
        before_files = set(REPO_ROOT.iterdir())
        before_pyplot = "matplotlib.pyplot" in sys.modules
        module = importlib.import_module("dslr.logistic_regression")
        after_files = set(REPO_ROOT.iterdir())
        self.assertTrue(hasattr(module, "train_binary_logistic_regression"))
        self.assertEqual(before_files, after_files)
        self.assertEqual(before_pyplot, "matplotlib.pyplot" in sys.modules)


if __name__ == "__main__":
    unittest.main()
