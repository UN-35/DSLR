"""Tests for training orchestration and the logreg_train.py CLI."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    CANONICAL_CLASS_ORDER,
    BinaryTrainingConfig,
    DatasetNotFoundError,
    MiniBatchTrainingConfig,
    StochasticTrainingConfig,
    load_csv,
    load_model,
    predict_house_labels,
    train_and_save_model,
    train_model_from_csv,
)


def run_root(script: str, *args: str, cwd: Path | None = None):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *args],
        cwd=cwd or REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class TestTrainingOrchestration(unittest.TestCase):
    def test_real_training_report_and_save_load(self):
        config = BinaryTrainingConfig(
            learning_rate=0.1,
            max_iterations=5000,
            tolerance=1e-9,
            minimum_iterations=10,
        )
        report = train_model_from_csv(REPO_ROOT / "data" / "dataset_train.csv", config=config)
        self.assertEqual(report.training_rows, 1600)
        self.assertEqual(report.feature_count, 10)
        self.assertEqual(report.matrix_column_count, 11)
        self.assertEqual(report.class_order, CANONICAL_CLASS_ORDER)
        self.assertAlmostEqual(report.training_accuracy, 0.981875)
        self.assertEqual(len(report.class_summaries), 4)
        for summary in report.class_summaries:
            self.assertEqual(summary.iterations_run, 5000)
            self.assertGreater(summary.final_loss, 0.0)

        with tempfile.TemporaryDirectory() as tmp_name:
            output = Path(tmp_name) / "dslr_weights.json"
            saved_report, saved_path = train_and_save_model(
                REPO_ROOT / "data" / "dataset_train.csv",
                output,
                config=config,
            )
            self.assertEqual(saved_report.training_accuracy, report.training_accuracy)
            self.assertEqual(saved_path, output)
            self.assertTrue(output.is_file())
            loaded = load_model(output)
            train = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
            self.assertEqual(
                predict_house_labels(train, loaded),
                predict_house_labels(train, saved_report.model_state),
            )

    def test_training_is_deterministic_and_does_not_use_test_labels(self):
        config = BinaryTrainingConfig(
            learning_rate=0.1,
            max_iterations=50,
            tolerance=0.0,
            minimum_iterations=0,
        )
        first = train_model_from_csv(REPO_ROOT / "data" / "dataset_train.csv", config=config)
        second = train_model_from_csv(REPO_ROOT / "data" / "dataset_train.csv", config=config)
        self.assertEqual(first, second)
        with self.assertRaises(Exception):
            train_model_from_csv(REPO_ROOT / "data" / "dataset_test.csv", config=config)

    def test_sgd_training_orchestration_is_deterministic(self):
        config = StochasticTrainingConfig(learning_rate=0.01, epochs=5, seed=42)
        first = train_model_from_csv(
            REPO_ROOT / "data" / "dataset_train.csv",
            optimizer="sgd",
            sgd_config=config,
        )
        second = train_model_from_csv(
            REPO_ROOT / "data" / "dataset_train.csv",
            optimizer="sgd",
            sgd_config=config,
        )
        self.assertEqual(first, second)
        self.assertEqual(first.optimizer, "sgd")
        self.assertEqual(len(first.class_summaries), 4)
        for summary in first.class_summaries:
            self.assertEqual(summary.iterations_run, 5)

    def test_minibatch_training_orchestration_is_deterministic(self):
        config = MiniBatchTrainingConfig(
            learning_rate=0.01,
            epochs=5,
            seed=42,
            batch_size=32,
        )
        first = train_model_from_csv(
            REPO_ROOT / "data" / "dataset_train.csv",
            optimizer="mini-batch",
            minibatch_config=config,
        )
        second = train_model_from_csv(
            REPO_ROOT / "data" / "dataset_train.csv",
            optimizer="mini-batch",
            minibatch_config=config,
        )
        self.assertEqual(first, second)
        self.assertEqual(first.optimizer, "mini-batch")
        self.assertEqual(len(first.class_summaries), 4)
        for summary in first.class_summaries:
            self.assertEqual(summary.iterations_run, 5)

    def test_missing_training_path_fails(self):
        with self.assertRaises(DatasetNotFoundError):
            train_model_from_csv(REPO_ROOT / "does-not-exist.csv")


class TestTrainingCli(unittest.TestCase):
    def test_help_and_missing_argument(self):
        help_result = run_root("logreg_train.py", "--help")
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("usage:", help_result.stdout)
        self.assertIn("DATASET", help_result.stdout)
        self.assertIn("--output", help_result.stdout)
        self.assertIn("--optimizer", help_result.stdout)
        self.assertIn("--batch-size", help_result.stdout)

        missing = run_root("logreg_train.py")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)
        self.assertNotIn("Traceback", missing.stderr)

    def test_real_cli_success_writes_requested_model(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            output = Path(tmp_name) / "dslr_weights.json"
            result = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                "--output",
                str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.is_file())
            self.assertIn("Optimizer: batch", result.stdout)
            self.assertIn("Classes:", result.stdout)
            self.assertIn("Features (10):", result.stdout)
            self.assertIn("Training rows: 1600", result.stdout)
            self.assertIn("Training accuracy: 0.981875", result.stdout)
            self.assertIn(str(output), result.stdout)
            self.assertEqual(result.stderr, "")
            load_model(output)
            self.assertFalse((REPO_ROOT / "weights.json").exists())

    def test_cli_supports_explicit_batch_sgd_and_minibatch_optimizers(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            batch_output = tmp / "batch.json"
            batch = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                "--optimizer",
                "batch",
                "--output",
                str(batch_output),
            )
            self.assertEqual(batch.returncode, 0, batch.stderr)
            self.assertIn("Optimizer: batch", batch.stdout)
            load_model(batch_output)

            sgd_output = tmp / "sgd.json"
            sgd = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                "--optimizer",
                "sgd",
                "--epochs",
                "3",
                "--seed",
                "42",
                "--output",
                str(sgd_output),
            )
            self.assertEqual(sgd.returncode, 0, sgd.stderr)
            self.assertIn("Optimizer: sgd", sgd.stdout)
            self.assertTrue(sgd_output.is_file())
            load_model(sgd_output)

            minibatch_output = tmp / "minibatch.json"
            minibatch = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                "--optimizer",
                "mini-batch",
                "--epochs",
                "3",
                "--seed",
                "42",
                "--batch-size",
                "32",
                "--output",
                str(minibatch_output),
            )
            self.assertEqual(minibatch.returncode, 0, minibatch.stderr)
            self.assertIn("Optimizer: mini-batch", minibatch.stdout)
            self.assertTrue(minibatch_output.is_file())
            load_model(minibatch_output)

    def test_default_output_in_temporary_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            result = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                cwd=tmp,
            )
            default_output = tmp / "weights.json"
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(default_output.is_file())
            load_model(default_output)
            self.assertFalse((REPO_ROOT / "weights.json").exists())

    def test_expected_cli_errors_do_not_write_model(self):
        missing = run_root("logreg_train.py", str(REPO_ROOT / "does-not-exist.csv"))
        self.assertEqual(missing.returncode, 1)
        self.assertIn("logreg_train.py: error:", missing.stderr)
        self.assertNotIn("Traceback", missing.stderr)
        self.assertEqual(missing.stdout, "")

        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            bad_output = tmp / "missing" / "weights.json"
            result = run_root(
                "logreg_train.py",
                str(REPO_ROOT / "data" / "dataset_train.csv"),
                "--output",
                str(bad_output),
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("logreg_train.py: error:", result.stderr)
            self.assertFalse(bad_output.exists())

        self.assertFalse((REPO_ROOT / "houses.csv").exists())

    def test_importing_root_train_module_is_safe(self):
        spec = importlib.util.spec_from_file_location(
            "logreg_train_import_test",
            REPO_ROOT / "logreg_train.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        before = (REPO_ROOT / "weights.json").exists()
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.main))
        self.assertEqual(before, (REPO_ROOT / "weights.json").exists())


if __name__ == "__main__":
    unittest.main()
