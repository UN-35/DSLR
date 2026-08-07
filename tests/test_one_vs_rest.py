"""Tests for one-vs-rest multiclass classifier foundations."""

from __future__ import annotations

import ast
import json
import math
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    BinaryClassifierState,
    BinaryTrainingConfig,
    CANONICAL_CLASS_ORDER,
    DSLRError,
    MiniBatchTrainingConfig,
    ONE_VS_REST_SCHEMA_VERSION,
    OneVsRestError,
    OneVsRestModelState,
    OneVsRestStateError,
    OneVsRestTrainingMetadata,
    StochasticTrainingConfig,
    extract_training_labels,
    fit_preprocessor,
    load_csv,
    make_one_vs_rest_targets,
    multiclass_accuracy,
    one_vs_rest_state_from_dict,
    one_vs_rest_state_to_dict,
    predict_class_probabilities,
    predict_house_labels,
    train_one_vs_rest_classifier,
    validate_one_vs_rest_state,
)

EXPECTED_FEATURES = (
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


def fixture_dataset():
    return load_csv(FIXTURES / "preprocessing_basic_train.csv")


def small_config() -> BinaryTrainingConfig:
    return BinaryTrainingConfig(
        learning_rate=0.2,
        max_iterations=50,
        tolerance=0.0,
        minimum_iterations=0,
    )


def tie_state() -> OneVsRestModelState:
    dataset = fixture_dataset()
    preprocessing = fit_preprocessor(dataset, features=("Feature A", "Feature B"))
    config = small_config()
    classifiers = tuple(
        BinaryClassifierState(
            class_label=label,
            weights=(0.0, 0.0, 0.0),
            iterations_run=0,
            initial_loss=math.log(2.0),
            final_loss=math.log(2.0),
            converged=False,
            final_gradient_max_abs=0.0,
        )
        for label in CANONICAL_CLASS_ORDER
    )
    metadata = OneVsRestTrainingMetadata(
        row_count=dataset.row_count,
        feature_count=2,
        matrix_column_count=3,
        class_order=CANONICAL_CLASS_ORDER,
        training_config=config,
    )
    return OneVsRestModelState(
        schema_version=ONE_VS_REST_SCHEMA_VERSION,
        class_order=CANONICAL_CLASS_ORDER,
        preprocessing_state=preprocessing,
        classifiers=classifiers,
        training_config=config,
        metadata=metadata,
    )


class TestOneVsRestTargets(unittest.TestCase):
    def test_target_creation_and_training_labels(self):
        dataset = fixture_dataset()
        labels = extract_training_labels(dataset)
        self.assertEqual(
            labels,
            ("Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"),
        )
        self.assertEqual(
            make_one_vs_rest_targets(labels, "Ravenclaw"),
            (0, 0, 1, 0),
        )
        with self.assertRaises(OneVsRestError):
            make_one_vs_rest_targets(labels, "Durmstrang")
        with self.assertRaises(OneVsRestError):
            make_one_vs_rest_targets(("Gryffindor",), "Gryffindor")

    def test_missing_or_noncanonical_labels_fail(self):
        with self.assertRaises(DSLRError):
            extract_training_labels(load_csv(FIXTURES / "scatter_one_house.csv"))
        with self.assertRaises(DSLRError):
            extract_training_labels(load_csv(FIXTURES / "scatter_unknown_houses.csv"))


class TestOneVsRestTrainingAndPrediction(unittest.TestCase):
    def test_trains_exactly_four_classifiers_in_canonical_order(self):
        dataset = fixture_dataset()
        state = train_one_vs_rest_classifier(
            dataset,
            config=small_config(),
            features=("Feature A", "Feature B"),
        )
        self.assertEqual(state.schema_version, ONE_VS_REST_SCHEMA_VERSION)
        self.assertEqual(state.class_order, CANONICAL_CLASS_ORDER)
        self.assertEqual(tuple(c.class_label for c in state.classifiers), CANONICAL_CLASS_ORDER)
        self.assertEqual(len(state.classifiers), 4)
        self.assertEqual(state.preprocessing_state.features, ("Feature A", "Feature B"))
        self.assertEqual(state.metadata.matrix_column_count, 3)
        for classifier in state.classifiers:
            self.assertEqual(len(classifier.weights), 3)
            self.assertEqual(classifier.iterations_run, 50)
            self.assertTrue(math.isfinite(classifier.initial_loss))
            self.assertTrue(math.isfinite(classifier.final_loss))

    def test_probabilities_predictions_ties_and_accuracy(self):
        dataset = fixture_dataset()
        state = tie_state()
        validate_one_vs_rest_state(state)
        probabilities = predict_class_probabilities(dataset, state)
        self.assertEqual(len(probabilities), dataset.row_count)
        for row in probabilities:
            self.assertEqual(row, (0.5, 0.5, 0.5, 0.5))
        predictions = predict_house_labels(dataset, state)
        self.assertEqual(predictions, ("Gryffindor",) * dataset.row_count)
        self.assertEqual(multiclass_accuracy(predictions, predictions), 1.0)
        with self.assertRaises(OneVsRestError):
            multiclass_accuracy(("Gryffindor",), ("Gryffindor", "Slytherin"))

    def test_deterministic_training_and_no_input_mutation(self):
        dataset = fixture_dataset()
        headers_before = tuple(dataset.headers)
        rows_before = tuple(tuple(row.items()) for row in dataset.rows)
        first = train_one_vs_rest_classifier(
            dataset,
            config=small_config(),
            features=("Feature A", "Feature B"),
        )
        second = train_one_vs_rest_classifier(
            dataset,
            config=small_config(),
            features=("Feature A", "Feature B"),
        )
        self.assertEqual(first, second)
        self.assertEqual(tuple(dataset.headers), headers_before)
        self.assertEqual(tuple(tuple(row.items()) for row in dataset.rows), rows_before)

    def test_sgd_trains_all_four_classifiers_and_is_deterministic(self):
        dataset = fixture_dataset()
        config = StochasticTrainingConfig(learning_rate=0.05, epochs=8, seed=42)
        first = train_one_vs_rest_classifier(
            dataset,
            optimizer="sgd",
            sgd_config=config,
            features=("Feature A", "Feature B"),
        )
        second = train_one_vs_rest_classifier(
            dataset,
            optimizer="sgd",
            sgd_config=config,
            features=("Feature A", "Feature B"),
        )
        self.assertEqual(first, second)
        self.assertEqual(first.metadata.optimizer, "sgd")
        self.assertEqual(first.training_config, config)
        self.assertEqual(tuple(c.class_label for c in first.classifiers), CANONICAL_CLASS_ORDER)
        self.assertEqual(len(first.classifiers), 4)
        for classifier in first.classifiers:
            self.assertEqual(classifier.iterations_run, 8)
            self.assertTrue(math.isfinite(classifier.final_loss))

    def test_minibatch_trains_all_four_classifiers_and_is_deterministic(self):
        dataset = fixture_dataset()
        config = MiniBatchTrainingConfig(
            learning_rate=0.05,
            epochs=8,
            seed=42,
            batch_size=2,
        )
        first = train_one_vs_rest_classifier(
            dataset,
            optimizer="mini-batch",
            minibatch_config=config,
            features=("Feature A", "Feature B"),
        )
        second = train_one_vs_rest_classifier(
            dataset,
            optimizer="mini-batch",
            minibatch_config=config,
            features=("Feature A", "Feature B"),
        )
        self.assertEqual(first, second)
        self.assertEqual(first.metadata.optimizer, "mini-batch")
        self.assertEqual(first.training_config, config)
        self.assertEqual(tuple(c.class_label for c in first.classifiers), CANONICAL_CLASS_ORDER)
        self.assertEqual(len(first.classifiers), 4)
        for classifier in first.classifiers:
            self.assertEqual(classifier.iterations_run, 8)
            self.assertTrue(math.isfinite(classifier.final_loss))


class TestOneVsRestStateAndSerialization(unittest.TestCase):
    def test_state_is_immutable_and_validated(self):
        state = tie_state()
        with self.assertRaises(FrozenInstanceError):
            state.schema_version = 2
        with self.assertRaises(FrozenInstanceError):
            state.classifiers[0].weights = (1.0,)
        validate_one_vs_rest_state(state)

    def test_malformed_states_fail(self):
        state = tie_state()
        cases = [
            OneVsRestModelState(
                999,
                state.class_order,
                state.preprocessing_state,
                state.classifiers,
                state.training_config,
                state.metadata,
            ),
            OneVsRestModelState(
                state.schema_version,
                ("Hufflepuff", "Gryffindor", "Ravenclaw", "Slytherin"),
                state.preprocessing_state,
                state.classifiers,
                state.training_config,
                state.metadata,
            ),
            OneVsRestModelState(
                state.schema_version,
                state.class_order,
                state.preprocessing_state,
                state.classifiers[:-1],
                state.training_config,
                state.metadata,
            ),
            OneVsRestModelState(
                state.schema_version,
                state.class_order,
                state.preprocessing_state,
                (
                    BinaryClassifierState(
                        state.classifiers[0].class_label,
                        (float("nan"), 0.0, 0.0),
                        0,
                        math.log(2.0),
                        math.log(2.0),
                        False,
                        0.0,
                    ),
                )
                + state.classifiers[1:],
                state.training_config,
                state.metadata,
            ),
            OneVsRestModelState(
                state.schema_version,
                state.class_order,
                state.preprocessing_state,
                state.classifiers,
                state.training_config,
                OneVsRestTrainingMetadata(
                    state.metadata.row_count,
                    state.metadata.feature_count,
                    999,
                    state.metadata.class_order,
                    state.metadata.training_config,
                ),
            ),
        ]
        for broken in cases:
            with self.subTest(broken=broken):
                with self.assertRaises(DSLRError):
                    validate_one_vs_rest_state(broken)

    def test_json_round_trip_preserves_predictions(self):
        dataset = fixture_dataset()
        state = train_one_vs_rest_classifier(
            dataset,
            config=small_config(),
            features=("Feature A", "Feature B"),
        )
        predictions = predict_house_labels(dataset, state)
        payload = one_vs_rest_state_to_dict(state)
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        reconstructed = one_vs_rest_state_from_dict(decoded)
        self.assertEqual(reconstructed, state)
        self.assertEqual(predict_house_labels(dataset, reconstructed), predictions)
        payload["classifiers"][0]["weights"][0] = 999.0
        self.assertNotEqual(payload["classifiers"][0]["weights"][0], state.classifiers[0].weights[0])

    def test_malformed_payloads_fail(self):
        state = tie_state()
        payload = one_vs_rest_state_to_dict(state)
        bad_payloads = [
            [],
            {key: value for key, value in payload.items() if key != "classifiers"},
            payload | {"unexpected": True},
            payload | {"class_order": ["Gryffindor"]},
            payload | {"training_config": {"learning_rate": 0.1}},
            payload | {"classifiers": []},
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(OneVsRestStateError):
                    one_vs_rest_state_from_dict(bad)


class TestRealDslrOneVsRest(unittest.TestCase):
    def test_real_training_smoke(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        config = BinaryTrainingConfig(
            learning_rate=0.1,
            max_iterations=5000,
            tolerance=1e-9,
            minimum_iterations=10,
        )
        state = train_one_vs_rest_classifier(dataset, config=config)
        repeat = train_one_vs_rest_classifier(dataset, config=config)
        predictions = predict_house_labels(dataset, state)
        labels = extract_training_labels(dataset)
        self.assertEqual(state, repeat)
        self.assertEqual(state.preprocessing_state.features, EXPECTED_FEATURES)
        self.assertEqual(state.metadata.row_count, 1600)
        self.assertEqual(state.metadata.feature_count, 10)
        self.assertEqual(state.metadata.matrix_column_count, 11)
        self.assertEqual(tuple(c.class_label for c in state.classifiers), CANONICAL_CLASS_ORDER)
        self.assertEqual(len(predictions), 1600)
        accuracy = multiclass_accuracy(labels, predictions)
        self.assertGreaterEqual(accuracy, 0.98)
        self.assertEqual(predict_house_labels(dataset, repeat), predictions)
        probabilities = predict_class_probabilities(dataset, state)
        self.assertEqual(len(probabilities), 1600)
        for row in probabilities:
            self.assertEqual(len(row), 4)
            self.assertTrue(all(math.isfinite(value) for value in row))
        for classifier in state.classifiers:
            self.assertEqual(len(classifier.weights), 11)
            self.assertTrue(all(math.isfinite(value) for value in classifier.weights))
            self.assertLess(classifier.final_loss, classifier.initial_loss)

    def test_dataset_test_is_transformable_but_not_trainable(self):
        train = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        test = load_csv(REPO_ROOT / "data" / "dataset_test.csv")
        state = train_one_vs_rest_classifier(train, config=small_config())
        predictions = predict_house_labels(test, state)
        self.assertEqual(len(predictions), 400)
        with self.assertRaises(DSLRError):
            train_one_vs_rest_classifier(test, config=small_config())


class TestOneVsRestSourceAudit(unittest.TestCase):
    def test_no_external_multiclass_or_duplicated_math(self):
        source = SRC_ROOT / "dslr" / "one_vs_rest.py"
        tree = ast.parse(source.read_text())
        forbidden_imports = {
            "sklearn",
            "scipy",
            "pandas",
            "statsmodels",
            "tensorflow",
            "torch",
            "jax",
            "xgboost",
            "lightgbm",
        }
        forbidden_calls = {
            "OneVsRestClassifier",
            "LogisticRegression",
            "SGDClassifier",
            "fit",
            "fit_predict",
            "predict_proba",
            "stable_sigmoid",
            "binary_cross_entropy_from_logits",
            "compute_binary_gradient",
            "gradient_descent",
        }
        forbidden_defs = {
            "stable_sigmoid",
            "binary_cross_entropy_from_logits",
            "compute_binary_gradient",
            "train_binary_logistic_regression",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_imports)
                    self.assertNotEqual(alias.name, "numpy")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                self.assertNotIn(module.split(".")[0], forbidden_imports)
                self.assertNotEqual(module, "numpy")
            elif isinstance(node, ast.FunctionDef):
                self.assertNotIn(node.name, forbidden_defs)
            elif isinstance(node, ast.Call):
                name = None
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                if name in forbidden_calls:
                    self.fail(f"forbidden one-vs-rest shortcut call: {name}")


if __name__ == "__main__":
    unittest.main()
