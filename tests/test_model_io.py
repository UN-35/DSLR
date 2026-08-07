"""Tests for persistent DSLR model JSON serialization."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    CANONICAL_CLASS_ORDER,
    DatasetNotFoundError,
    MODEL_SCHEMA_VERSION,
    MODEL_TYPE,
    MULTICLASS_STRATEGY,
    BinaryTrainingConfig,
    MiniBatchTrainingConfig,
    ModelFormatError,
    ModelIOError,
    StochasticTrainingConfig,
    load_csv,
    load_model,
    model_state_from_dict,
    model_state_to_dict,
    predict_house_labels,
    save_model,
    train_one_vs_rest_classifier,
)


def fixture_state():
    dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
    config = BinaryTrainingConfig(
        learning_rate=0.2,
        max_iterations=20,
        tolerance=0.0,
        minimum_iterations=0,
    )
    return train_one_vs_rest_classifier(
        dataset,
        config=config,
        features=("Feature A", "Feature B"),
    )


def fixture_sgd_state():
    dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
    return train_one_vs_rest_classifier(
        dataset,
        optimizer="sgd",
        sgd_config=StochasticTrainingConfig(learning_rate=0.05, epochs=5, seed=42),
        features=("Feature A", "Feature B"),
    )


def fixture_minibatch_state():
    dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
    return train_one_vs_rest_classifier(
        dataset,
        optimizer="mini-batch",
        minibatch_config=MiniBatchTrainingConfig(
            learning_rate=0.05,
            epochs=5,
            seed=42,
            batch_size=2,
        ),
        features=("Feature A", "Feature B"),
    )


class TestModelPayload(unittest.TestCase):
    def test_state_to_dict_contract_and_json_round_trip(self):
        state = fixture_state()
        payload = model_state_to_dict(state)
        self.assertEqual(payload["schema_version"], MODEL_SCHEMA_VERSION)
        self.assertEqual(payload["model_type"], MODEL_TYPE)
        self.assertEqual(payload["multiclass_strategy"], MULTICLASS_STRATEGY)
        self.assertEqual(payload["target_column"], "Hogwarts House")
        self.assertEqual(payload["index_column"], "Index")
        self.assertEqual(tuple(payload["class_order"]), CANONICAL_CLASS_ORDER)
        self.assertEqual(tuple(payload["features"]), ("Feature A", "Feature B"))
        reconstructed = model_state_from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(reconstructed, state)

    def test_predictions_match_after_payload_round_trip(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fixture_state()
        reconstructed = model_state_from_dict(json.loads(json.dumps(model_state_to_dict(state))))
        self.assertEqual(
            predict_house_labels(dataset, reconstructed),
            predict_house_labels(dataset, state),
        )

    def test_sgd_model_payload_round_trip_preserves_predictions(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fixture_sgd_state()
        payload = model_state_to_dict(state)
        self.assertEqual(payload["one_vs_rest_state"]["metadata"]["optimizer"], "sgd")
        reconstructed = model_state_from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(reconstructed, state)
        self.assertEqual(
            predict_house_labels(dataset, reconstructed),
            predict_house_labels(dataset, state),
        )

    def test_minibatch_model_payload_round_trip_preserves_predictions(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fixture_minibatch_state()
        payload = model_state_to_dict(state)
        self.assertEqual(
            payload["one_vs_rest_state"]["metadata"]["optimizer"],
            "mini-batch",
        )
        self.assertEqual(
            payload["one_vs_rest_state"]["metadata"]["training_config"]["batch_size"],
            2,
        )
        reconstructed = model_state_from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(reconstructed, state)
        self.assertEqual(
            predict_house_labels(dataset, reconstructed),
            predict_house_labels(dataset, state),
        )

    def test_malformed_payloads_fail(self):
        payload = model_state_to_dict(fixture_state())
        bad_payloads = [
            [],
            {key: value for key, value in payload.items() if key != "model_type"},
            payload | {"unexpected": True},
            payload | {"schema_version": 999},
            payload | {"model_type": "other"},
            payload | {"multiclass_strategy": "native_multiclass"},
            payload | {"target_column": "House"},
            payload | {"index_column": "Student"},
            payload | {"class_order": ["Gryffindor"]},
            payload | {"class_order": ["Gryffindor", "Gryffindor"]},
            payload | {"features": ["Feature A", "Feature A"]},
            payload | {"features": ["Feature B", "Feature A"]},
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(ModelFormatError):
                    model_state_from_dict(bad)

    def test_embedded_state_malformed_values_fail(self):
        payload = model_state_to_dict(fixture_state())
        embedded = json.loads(json.dumps(payload))
        embedded["one_vs_rest_state"]["classifiers"][0]["weights"][0] = float("nan")
        with self.assertRaises(Exception):
            model_state_from_dict(embedded)

        embedded = json.loads(json.dumps(payload))
        embedded["one_vs_rest_state"]["classifiers"][0]["weights"].pop()
        with self.assertRaises(Exception):
            model_state_from_dict(embedded)


class TestModelFiles(unittest.TestCase):
    def test_save_and_load_are_equal_and_deterministic(self):
        state = fixture_state()
        with tempfile.TemporaryDirectory() as tmp_name:
            output = Path(tmp_name) / "weights.json"
            saved = save_model(state, output)
            first_text = output.read_text()
            loaded = load_model(saved)
            self.assertEqual(loaded, state)
            save_model(state, output)
            self.assertEqual(output.read_text(), first_text)

    def test_loaded_predictions_match_original(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_train.csv")
        state = fixture_state()
        with tempfile.TemporaryDirectory() as tmp_name:
            output = Path(tmp_name) / "weights.json"
            save_model(state, output)
            loaded = load_model(output)
            self.assertEqual(
                predict_house_labels(dataset, loaded),
                predict_house_labels(dataset, state),
            )

    def test_read_failures(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            with self.assertRaises(DatasetNotFoundError):
                load_model(tmp / "missing.json")
            with self.assertRaises(ModelIOError):
                load_model(tmp)
            corrupt = tmp / "corrupt.json"
            corrupt.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ModelFormatError):
                load_model(corrupt)

    def test_write_failures(self):
        state = fixture_state()
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            with self.assertRaises(ModelIOError):
                save_model(state, tmp / "missing" / "weights.json")
            with self.assertRaises(ModelIOError):
                save_model(state, tmp)
            self.assertFalse((REPO_ROOT / "weights.json").exists())


if __name__ == "__main__":
    unittest.main()
