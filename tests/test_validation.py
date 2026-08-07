"""Tests for deterministic holdout accuracy validation."""

from __future__ import annotations

import math
import ast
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
    CANONICAL_CLASS_ORDER,
    FROZEN_MODEL_FEATURES,
    FROZEN_TRAINING_CONFIG,
    VALIDATION_FRACTION,
    VALIDATION_TARGET_ACCURACY,
    BinaryTrainingConfig,
    ClassValidationMetric,
    MiniBatchTrainingConfig,
    StochasticTrainingConfig,
    ValidationError,
    class_metrics,
    confusion_matrix,
    evaluate_holdout,
    evaluate_robustness,
    load_csv,
    stratified_holdout_split,
    subset_dataset,
)


def small_dataset():
    return load_csv(FIXTURES / "pair_plot_known_selection.csv")


def small_config():
    return BinaryTrainingConfig(
        learning_rate=0.2,
        max_iterations=10,
        tolerance=0.0,
        minimum_iterations=0,
    )


class TestStratifiedSplit(unittest.TestCase):
    def test_split_is_deterministic_stratified_and_complete(self):
        dataset = small_dataset()
        first = stratified_holdout_split(dataset, seed=7, validation_fraction=0.5)
        second = stratified_holdout_split(dataset, seed=7, validation_fraction=0.5)
        self.assertEqual(first, second)
        self.assertEqual(first.seed, 7)
        self.assertEqual(first.validation_fraction, 0.5)
        self.assertEqual(len(first.train_indices), 4)
        self.assertEqual(len(first.validation_indices), 4)
        self.assertFalse(set(first.train_indices) & set(first.validation_indices))
        self.assertEqual(
            set(first.train_indices) | set(first.validation_indices),
            set(range(dataset.row_count)),
        )
        self.assertEqual(
            tuple(count.class_label for count in first.class_counts),
            CANONICAL_CLASS_ORDER,
        )
        for count in first.class_counts:
            self.assertEqual(count.train_count, 1)
            self.assertEqual(count.validation_count, 1)

    def test_split_validation_errors(self):
        dataset = small_dataset()
        with self.assertRaises(ValidationError):
            stratified_holdout_split(dataset, seed=True)
        with self.assertRaises(ValidationError):
            stratified_holdout_split(dataset, validation_fraction=0.0)
        with self.assertRaises(Exception):
            stratified_holdout_split(load_csv(FIXTURES / "scatter_one_house.csv"))

    def test_subset_does_not_mutate_source(self):
        dataset = small_dataset()
        subset = subset_dataset(dataset, (0, 2, 4))
        self.assertEqual(subset.row_count, 3)
        subset.rows[0]["Useful A"] = "999"
        self.assertNotEqual(dataset.rows[0]["Useful A"], "999")


class TestMetrics(unittest.TestCase):
    def test_manual_accuracy_metrics_and_confusion(self):
        actual = ("Gryffindor", "Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin")
        predicted = ("Gryffindor", "Slytherin", "Hufflepuff", "Ravenclaw", "Gryffindor")
        metrics = class_metrics(actual, predicted)
        self.assertEqual(
            metrics[0],
            ClassValidationMetric("Gryffindor", correct=1, total=2, accuracy=0.5),
        )
        self.assertEqual(metrics[1].accuracy, 1.0)
        self.assertEqual(metrics[2].accuracy, 1.0)
        self.assertEqual(metrics[3].accuracy, 0.0)
        matrix = confusion_matrix(actual, predicted)
        self.assertEqual(matrix[0].predicted_counts, (1, 0, 0, 1))
        self.assertEqual(matrix[3].predicted_counts, (1, 0, 0, 0))

    def test_metric_errors(self):
        with self.assertRaises(ValidationError):
            class_metrics(("Gryffindor",), ())
        with self.assertRaises(ValidationError):
            confusion_matrix(("Durmstrang",), ("Gryffindor",))


class TestHoldoutEvaluation(unittest.TestCase):
    def test_small_holdout_evaluation_is_deterministic_and_frozen(self):
        dataset = small_dataset()
        report = evaluate_holdout(
            dataset,
            seed=7,
            config=small_config(),
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        repeated = evaluate_holdout(
            dataset,
            seed=7,
            config=small_config(),
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        self.assertEqual(report.accuracy, repeated.accuracy)
        self.assertEqual(report.train_row_count, 4)
        self.assertEqual(report.validation_row_count, 4)
        self.assertEqual(report.features, ("Useful A", "Useful B"))
        self.assertEqual(len(report.classifier_summaries), 4)
        with self.assertRaises(FrozenInstanceError):
            report.accuracy = 0.0

    def test_no_preprocessing_leakage_or_feature_selection_during_holdout(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        split = stratified_holdout_split(dataset, seed=42)
        with mock.patch("dslr.one_vs_rest.fit_preprocessor", wraps=__import__("dslr.one_vs_rest", fromlist=["fit_preprocessor"]).fit_preprocessor) as fit:
            with mock.patch("dslr.feature_selection.selected_model_features") as selected:
                report = evaluate_holdout(dataset, seed=42, config=FROZEN_TRAINING_CONFIG)
        self.assertEqual(report.train_row_count, len(split.train_indices))
        self.assertEqual(report.validation_row_count, len(split.validation_indices))
        fit.assert_called_once()
        fit_dataset = fit.call_args.args[0]
        self.assertEqual(fit_dataset.row_count, len(split.train_indices))
        selected.assert_not_called()

    def test_real_seed_reaches_target_and_uses_frozen_config(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        report = evaluate_holdout(dataset, seed=42, config=FROZEN_TRAINING_CONFIG)
        self.assertEqual(report.features, FROZEN_MODEL_FEATURES)
        self.assertEqual(report.training_config, FROZEN_TRAINING_CONFIG)
        self.assertGreaterEqual(report.accuracy, VALIDATION_TARGET_ACCURACY)
        self.assertEqual(report.validation_fraction, VALIDATION_FRACTION)
        self.assertEqual(report.train_row_count + report.validation_row_count, dataset.row_count)
        for summary in report.classifier_summaries:
            self.assertTrue(math.isfinite(summary.initial_loss))
            self.assertTrue(math.isfinite(summary.final_loss))

    def test_robustness_report_is_deterministic(self):
        dataset = small_dataset()
        first = evaluate_robustness(
            dataset,
            seeds=(1, 2),
            config=small_config(),
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        second = evaluate_robustness(
            dataset,
            seeds=(1, 2),
            config=small_config(),
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        self.assertEqual(
            tuple(report.accuracy for report in first.reports),
            tuple(report.accuracy for report in second.reports),
        )
        self.assertEqual(first.mean_accuracy, second.mean_accuracy)
        with self.assertRaises(ValidationError):
            evaluate_robustness(dataset, seeds=())

    def test_sgd_holdout_evaluation_is_deterministic(self):
        dataset = small_dataset()
        config = StochasticTrainingConfig(learning_rate=0.05, epochs=4, seed=42)
        first = evaluate_holdout(
            dataset,
            seed=7,
            optimizer="sgd",
            sgd_config=config,
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        second = evaluate_holdout(
            dataset,
            seed=7,
            optimizer="sgd",
            sgd_config=config,
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        self.assertEqual(first.accuracy, second.accuracy)
        self.assertEqual(first.model_state.metadata.optimizer, "sgd")
        self.assertEqual(first.training_config, config)

    def test_minibatch_holdout_evaluation_is_deterministic(self):
        dataset = small_dataset()
        config = MiniBatchTrainingConfig(
            learning_rate=0.05,
            epochs=4,
            seed=42,
            batch_size=2,
        )
        first = evaluate_holdout(
            dataset,
            seed=7,
            optimizer="mini-batch",
            minibatch_config=config,
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        second = evaluate_holdout(
            dataset,
            seed=7,
            optimizer="mini-batch",
            minibatch_config=config,
            features=("Useful A", "Useful B"),
            validation_fraction=0.5,
        )
        self.assertEqual(first.accuracy, second.accuracy)
        self.assertEqual(first.model_state.metadata.optimizer, "mini-batch")
        self.assertEqual(first.training_config, config)


class TestValidationSourcePolicy(unittest.TestCase):
    def test_validation_source_uses_no_external_ml_or_hidden_truth(self):
        tree = ast.parse((SRC_ROOT / "dslr" / "validation.py").read_text(encoding="utf-8"))
        forbidden_imports = {"sklearn", "pandas", "scipy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn("dataset_truth", node.value)
                self.assertNotIn("dataset_test", node.value)


if __name__ == "__main__":
    unittest.main()
