"""Tests for optional training diagnostics."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    BinaryTrainingConfig,
    CANONICAL_CLASS_ORDER,
    DIAGNOSTIC_OUTPUT_FILES,
    CheckpointAccuracy,
    TrainingDiagnostics,
    VisualizationError,
    analyze_training_diagnostics,
    create_training_diagnostics,
    load_csv,
    render_training_diagnostics,
)


def small_diagnostics():
    dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
    return analyze_training_diagnostics(
        dataset,
        config=BinaryTrainingConfig(
            learning_rate=0.2,
            max_iterations=5,
            tolerance=0.0,
            minimum_iterations=0,
        ),
        features=("Useful A", "Useful B"),
        checkpoints=(0, 1, 2, 5),
        validation_fraction=0.5,
    )


class TestDiagnosticsAnalysis(unittest.TestCase):
    def test_analysis_structure_class_order_and_dimensions(self):
        diagnostics = small_diagnostics()
        self.assertIsInstance(diagnostics, TrainingDiagnostics)
        self.assertEqual(diagnostics.class_order, CANONICAL_CLASS_ORDER)
        self.assertEqual(diagnostics.features, ("Useful A", "Useful B"))
        self.assertEqual(diagnostics.training_rows, 8)
        self.assertEqual(diagnostics.matrix_column_count, 3)
        self.assertEqual(
            tuple(item.class_label for item in diagnostics.class_diagnostics),
            CANONICAL_CLASS_ORDER,
        )
        for item in diagnostics.class_diagnostics:
            self.assertEqual(len(item.weights), 3)
            self.assertEqual(len(item.losses), 6)
            self.assertEqual(item.iterations_run, 5)
            self.assertGreater(item.losses[0], item.losses[-1])
        self.assertEqual(
            tuple(item.checkpoint for item in diagnostics.checkpoint_accuracies),
            (0, 1, 2, 5),
        )
        self.assertTrue(
            all(isinstance(item, CheckpointAccuracy) for item in diagnostics.checkpoint_accuracies)
        )
        with self.assertRaises(FrozenInstanceError):
            diagnostics.training_rows = 0

    def test_checkpoint_results_are_deterministic_and_inputs_are_not_mutated(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        headers_before = tuple(dataset.headers)
        rows_before = tuple(tuple(row.items()) for row in dataset.rows)
        first = analyze_training_diagnostics(
            dataset,
            config=BinaryTrainingConfig(
                learning_rate=0.2,
                max_iterations=5,
                tolerance=0.0,
                minimum_iterations=0,
            ),
            features=("Useful A", "Useful B"),
            checkpoints=(0, 1, 2, 5),
            validation_fraction=0.5,
        )
        second = analyze_training_diagnostics(
            dataset,
            config=BinaryTrainingConfig(
                learning_rate=0.2,
                max_iterations=5,
                tolerance=0.0,
                minimum_iterations=0,
            ),
            features=("Useful A", "Useful B"),
            checkpoints=(0, 1, 2, 5),
            validation_fraction=0.5,
        )
        self.assertEqual(first, second)
        self.assertEqual(tuple(dataset.headers), headers_before)
        self.assertEqual(tuple(tuple(row.items()) for row in dataset.rows), rows_before)

    def test_invalid_checkpoints_fail(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        config = BinaryTrainingConfig(max_iterations=5, tolerance=0.0, minimum_iterations=0)
        for checkpoints in ((), (-1,), (0, 0), (6,), (True,)):
            with self.subTest(checkpoints=checkpoints):
                with self.assertRaises(VisualizationError):
                    analyze_training_diagnostics(
                        dataset,
                        config=config,
                        features=("Useful A", "Useful B"),
                        checkpoints=checkpoints,
                    )


class TestDiagnosticsRendering(unittest.TestCase):
    def test_render_writes_four_nonempty_pngs_and_preserves_report(self):
        diagnostics = small_diagnostics()
        before = diagnostics
        with tempfile.TemporaryDirectory() as tmp_name:
            output_dir = Path(tmp_name) / "nested" / "diagnostics"
            paths = render_training_diagnostics(diagnostics, output_dir)
            self.assertEqual(tuple(path.name for path in paths), DIAGNOSTIC_OUTPUT_FILES)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
                self.assertEqual(path.read_bytes()[:8].hex(), "89504e470d0a1a0a")
                self.assertNotEqual(REPO_ROOT, path.parent)
        self.assertEqual(diagnostics, before)

    def test_output_dir_file_path_fails(self):
        diagnostics = small_diagnostics()
        with tempfile.TemporaryDirectory() as tmp_name:
            bad_path = Path(tmp_name) / "not-a-dir"
            bad_path.write_text("x", encoding="utf-8")
            with self.assertRaises(VisualizationError):
                render_training_diagnostics(diagnostics, bad_path)

    def test_cli_generates_diagnostics_for_fixture(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            output_dir = Path(tmp_name) / "diagnostics"
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "training_diagnostics.py"),
                    str(FIXTURES / "pair_plot_known_selection.csv"),
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=REPO_ROOT,
                env={**__import__("os").environ, "MPLBACKEND": "Agg"},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Validation checkpoints:", result.stdout)
            self.assertEqual(result.stderr, "")
            for filename in DIAGNOSTIC_OUTPUT_FILES:
                self.assertTrue((output_dir / filename).is_file())


class TestDiagnosticsPolicy(unittest.TestCase):
    def test_imports_are_lazy_and_no_test_data_access(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
            "import dslr.diagnostics; "
            "print('matplotlib.pyplot' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")

        tree = ast.parse((SRC_ROOT / "dslr" / "diagnostics.py").read_text(encoding="utf-8"))
        forbidden_imports = {"sklearn", "pandas", "scipy", "seaborn"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn("dataset_test", node.value)
                self.assertNotIn("dataset_truth", node.value)


if __name__ == "__main__":
    unittest.main()
