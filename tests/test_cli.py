"""Tests for the milestone 1 root CLI skeletons."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_EXIT_CODE = 64
PENDING_TEXT = "implementation pending"

SCRIPTS = {
    "describe.py": {
        "help_terms": ["usage:", "DATASET", "Path to the CSV dataset to describe"],
        "outputs": [],
    },
    "histogram.py": {
        "help_terms": ["usage:", "DATASET", "--save", "Optional future plot output path"],
        "outputs": ["plot.png"],
    },
    "scatter_plot.py": {
        "help_terms": ["usage:", "DATASET", "--save", "Optional future plot output path"],
        "outputs": ["plot.png"],
    },
    "pair_plot.py": {
        "help_terms": ["usage:", "DATASET", "--save", "Optional future plot output path"],
        "outputs": ["plot.png"],
    },
    "logreg_train.py": {
        "help_terms": ["usage:", "DATASET", "--output", "weights.json"],
        "outputs": ["weights.json"],
    },
    "logreg_predict.py": {
        "help_terms": ["usage:", "DATASET", "WEIGHTS", "--output", "houses.csv"],
        "outputs": ["houses.csv"],
    },
}


def run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a root script from the repository root."""
    return subprocess.run(
        [sys.executable, script, *args],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def import_root_module(script: str):
    """Import a root script by file path without executing main."""
    module_name = script.replace(".py", "_import_test")
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / script)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestCliHelp(unittest.TestCase):
    def test_describe_help(self):
        result = run_script("describe.py", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout)
        self.assertIn("DATASET", result.stdout)
        self.assertIn("Path to the CSV dataset to describe", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_histogram_help(self):
        result = run_script("histogram.py", "--help")
        self.assertEqual(result.returncode, 0)
        for term in SCRIPTS["histogram.py"]["help_terms"]:
            self.assertIn(term, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_scatter_plot_help(self):
        result = run_script("scatter_plot.py", "--help")
        self.assertEqual(result.returncode, 0)
        for term in SCRIPTS["scatter_plot.py"]["help_terms"]:
            self.assertIn(term, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_pair_plot_help(self):
        result = run_script("pair_plot.py", "--help")
        self.assertEqual(result.returncode, 0)
        for term in SCRIPTS["pair_plot.py"]["help_terms"]:
            self.assertIn(term, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_logreg_train_help(self):
        result = run_script("logreg_train.py", "--help")
        self.assertEqual(result.returncode, 0)
        for term in SCRIPTS["logreg_train.py"]["help_terms"]:
            self.assertIn(term, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_logreg_predict_help(self):
        result = run_script("logreg_predict.py", "--help")
        self.assertEqual(result.returncode, 0)
        for term in SCRIPTS["logreg_predict.py"]["help_terms"]:
            self.assertIn(term, result.stdout)
        self.assertNotIn("Traceback", result.stderr)


class TestCliMissingArguments(unittest.TestCase):
    def test_describe_missing_args(self):
        result = run_script("describe.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_histogram_missing_args(self):
        result = run_script("histogram.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_scatter_plot_missing_args(self):
        result = run_script("scatter_plot.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_pair_plot_missing_args(self):
        result = run_script("pair_plot.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_logreg_train_missing_args(self):
        result = run_script("logreg_train.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_logreg_predict_missing_args(self):
        result = run_script("logreg_predict.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class TestCliImports(unittest.TestCase):
    def test_importing_root_modules_does_not_execute_main_or_create_outputs(self):
        before_weights = (REPO_ROOT / "weights.json").exists()
        before_houses = (REPO_ROOT / "houses.csv").exists()

        for script in SCRIPTS:
            module = import_root_module(script)
            self.assertTrue(callable(module.build_parser))
            self.assertTrue(callable(module.main))

        self.assertEqual(before_weights, (REPO_ROOT / "weights.json").exists())
        self.assertEqual(before_houses, (REPO_ROOT / "houses.csv").exists())
        self.assertFalse((REPO_ROOT / "weights.json").exists())
        self.assertFalse((REPO_ROOT / "houses.csv").exists())
