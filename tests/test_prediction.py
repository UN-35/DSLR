"""Tests for logreg_predict.py and mandatory houses.csv generation."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    CANONICAL_CLASS_ORDER,
    BinaryTrainingConfig,
    DatasetNotFoundError,
    MissingColumnError,
    ModelFormatError,
    ModelIOError,
    PREDICTION_HEADER,
    PredictionError,
    load_csv,
    load_model,
    predict_and_write,
    predict_dataset,
    predict_file,
    predict_house_labels,
    save_model,
    train_one_vs_rest_classifier,
    write_predictions,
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


def run_root(script: str, *args: str):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *args],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


class TestPredictionRows(unittest.TestCase):
    def test_header_row_count_order_classes_and_index_preservation(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        state = fixture_state()
        result = predict_dataset(dataset, state)
        self.assertEqual(result.header, PREDICTION_HEADER)
        self.assertEqual(result.row_count, 2)
        self.assertEqual([row[0] for row in result.rows], ["0", "1"])
        self.assertEqual(result.class_order, CANONICAL_CLASS_ORDER)
        for _, house in result.rows:
            self.assertIn(house, CANONICAL_CLASS_ORDER)

    def test_no_index_uses_sequential_fallback(self):
        dataset = load_csv(FIXTURES / "prediction_no_index.csv")
        result = predict_dataset(dataset, fixture_state())
        self.assertEqual([row[0] for row in result.rows], ["0", "1"])

    def test_reordered_extra_columns_and_empty_target_are_tolerated(self):
        reordered = load_csv(FIXTURES / "prediction_reordered_extra.csv")
        baseline = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        state = fixture_state()
        self.assertEqual(
            [row[1] for row in predict_dataset(reordered, state).rows],
            [row[1] for row in predict_dataset(baseline, state).rows],
        )
        self.assertEqual([row[0] for row in predict_dataset(reordered, state).rows], ["10", "11"])

    def test_missing_feature_nonfinite_feature_and_invalid_index_fail(self):
        state = fixture_state()
        with self.assertRaises(MissingColumnError):
            predict_dataset(load_csv(FIXTURES / "prediction_missing_feature.csv"), state)
        with self.assertRaises(Exception):
            predict_dataset(load_csv(FIXTURES / "prediction_nonfinite_feature.csv"), state)
        with self.assertRaises(PredictionError):
            predict_dataset(load_csv(FIXTURES / "prediction_invalid_index.csv"), state)

    def test_prediction_does_not_train_fit_or_select_features(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        state = fixture_state()
        with mock.patch("dslr.one_vs_rest.train_one_vs_rest_classifier") as train:
            with mock.patch("dslr.preprocessing.fit_preprocessor") as fit:
                with mock.patch("dslr.feature_selection.selected_model_features") as select:
                    result = predict_dataset(dataset, state)
        self.assertEqual(result.row_count, 2)
        train.assert_not_called()
        fit.assert_not_called()
        select.assert_not_called()


class TestPredictionFiles(unittest.TestCase):
    def test_write_predictions_exact_csv_and_overwrite_is_deterministic(self):
        result = predict_dataset(load_csv(FIXTURES / "preprocessing_basic_validation.csv"), fixture_state())
        with tempfile.TemporaryDirectory() as tmp_name:
            output = Path(tmp_name) / "houses.csv"
            output.write_text("old\n", encoding="utf-8")
            saved = write_predictions(result, output)
            first = output.read_text(encoding="utf-8")
            self.assertEqual(saved, output)
            self.assertEqual(read_csv(output)[0], ["Index", "Hogwarts House"])
            self.assertEqual(len(read_csv(output)) - 1, result.row_count)
            write_predictions(result, output)
            self.assertEqual(output.read_text(encoding="utf-8"), first)

    def test_predict_file_save_load_and_reload_predictions_are_identical(self):
        dataset = load_csv(FIXTURES / "preprocessing_basic_validation.csv")
        state = fixture_state()
        with tempfile.TemporaryDirectory() as tmp_name:
            model = Path(tmp_name) / "weights.json"
            save_model(state, model)
            loaded = load_model(model)
            self.assertEqual(
                predict_house_labels(dataset, loaded),
                predict_house_labels(dataset, state),
            )
            self.assertEqual(
                predict_file(FIXTURES / "preprocessing_basic_validation.csv", model),
                predict_dataset(dataset, state),
            )

    def test_corrupt_model_missing_path_and_bad_output_fail_without_partial_output(self):
        state = fixture_state()
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            with self.assertRaises(DatasetNotFoundError):
                predict_file(FIXTURES / "preprocessing_basic_validation.csv", tmp / "missing.json")

            corrupt = tmp / "corrupt.json"
            corrupt.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ModelFormatError):
                predict_file(FIXTURES / "preprocessing_basic_validation.csv", corrupt)

            output = tmp / "missing" / "houses.csv"
            with self.assertRaises(ModelIOError):
                predict_and_write(
                    FIXTURES / "preprocessing_basic_validation.csv",
                    _save_temp_model(tmp, state),
                    output,
                )
            self.assertFalse(output.exists())

            with self.assertRaises(ModelIOError):
                write_predictions(
                    predict_dataset(load_csv(FIXTURES / "preprocessing_basic_validation.csv"), state),
                    tmp,
                )


class TestPredictionCli(unittest.TestCase):
    def test_help_missing_argument_and_import_safety(self):
        help_result = run_root("logreg_predict.py", "--help")
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("usage:", help_result.stdout)
        self.assertIn("DATASET", help_result.stdout)
        self.assertIn("WEIGHTS", help_result.stdout)
        self.assertIn("--output", help_result.stdout)
        self.assertNotIn("Traceback", help_result.stderr)

        missing = run_root("logreg_predict.py")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)

        spec = importlib.util.spec_from_file_location(
            "logreg_predict_import_test",
            REPO_ROOT / "logreg_predict.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        before = (REPO_ROOT / "houses.csv").exists()
        spec.loader.exec_module(module)
        self.assertEqual(before, (REPO_ROOT / "houses.csv").exists())
        self.assertFalse((REPO_ROOT / "houses.csv").exists())

    def test_cli_success_errors_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            model = _save_temp_model(tmp, fixture_state())
            output = tmp / "houses.csv"
            result = run_root(
                "logreg_predict.py",
                str(FIXTURES / "preprocessing_basic_validation.csv"),
                str(model),
                "--output",
                str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertIn("Prediction rows: 2", result.stdout)
            self.assertTrue(output.is_file())
            first = output.read_text(encoding="utf-8")
            self.assertEqual(read_csv(output)[0], ["Index", "Hogwarts House"])

            second = run_root(
                "logreg_predict.py",
                str(FIXTURES / "preprocessing_basic_validation.csv"),
                str(model),
                "--output",
                str(output),
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), first)

            for args in [
                (str(REPO_ROOT / "does-not-exist.csv"), str(model)),
                (str(FIXTURES / "preprocessing_basic_validation.csv"), str(tmp / "missing.json")),
                (str(FIXTURES / "prediction_missing_feature.csv"), str(model)),
                (str(FIXTURES / "prediction_invalid_index.csv"), str(model)),
            ]:
                error_output = tmp / "error.csv"
                failed = run_root(
                    "logreg_predict.py",
                    *args,
                    "--output",
                    str(error_output),
                )
                self.assertEqual(failed.returncode, 1)
                self.assertEqual(failed.stdout, "")
                self.assertIn("logreg_predict.py: error:", failed.stderr)
                self.assertNotIn("Traceback", failed.stderr)
                self.assertFalse(error_output.exists())

        self.assertFalse((REPO_ROOT / "houses.csv").exists())


def _save_temp_model(tmp: Path, state) -> Path:
    model = tmp / "weights.json"
    save_model(state, model)
    return model


if __name__ == "__main__":
    unittest.main()
