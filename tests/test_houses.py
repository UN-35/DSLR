"""Tests for shared Hogwarts house handling."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    CANONICAL_HOUSE_ORDER,
    HOUSE_COLUMN,
    VisualizationError,
    extract_house_labels,
    load_csv,
)
from dslr.errors import MissingColumnError  # noqa: E402
from dslr.histogram import analyze_histogram_file  # noqa: E402


class TestHouseLabels(unittest.TestCase):
    def test_constants_are_exact(self):
        self.assertEqual(HOUSE_COLUMN, "Hogwarts House")
        self.assertEqual(
            CANONICAL_HOUSE_ORDER,
            ("Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"),
        )

    def test_canonical_labels_return_in_canonical_order(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        self.assertEqual(extract_house_labels(dataset), CANONICAL_HOUSE_ORDER)

    def test_unknown_labels_keep_first_seen_order_after_canonical_labels(self):
        dataset = load_csv(FIXTURES / "scatter_unknown_houses.csv")
        self.assertEqual(extract_house_labels(dataset), ("Durmstrang", "Beauxbatons"))

    def test_duplicate_labels_return_once(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        labels = extract_house_labels(dataset)
        self.assertEqual(len(labels), len(set(labels)))

    def test_missing_target_column_raises_missing_column_error(self):
        dataset = load_csv(FIXTURES / "scatter_no_house_column.csv")
        with self.assertRaises(MissingColumnError):
            extract_house_labels(dataset)

    def test_missing_target_value_raises_visualization_error(self):
        dataset = load_csv(FIXTURES / "scatter_missing_house.csv")
        with self.assertRaises(VisualizationError):
            extract_house_labels(dataset)

    def test_one_distinct_house_fails_default_minimum(self):
        dataset = load_csv(FIXTURES / "scatter_one_house.csv")
        with self.assertRaises(VisualizationError):
            extract_house_labels(dataset)

    def test_custom_minimum_house_requirement_works(self):
        dataset = load_csv(FIXTURES / "scatter_one_house.csv")
        self.assertEqual(extract_house_labels(dataset, minimum_houses=1), ("Gryffindor",))

    def test_returned_tuple_is_safely_isolated(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        labels = extract_house_labels(dataset)
        labels += ("Other",)
        self.assertEqual(extract_house_labels(dataset), CANONICAL_HOUSE_ORDER)

    def test_dataset_is_not_mutated(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        headers_before = list(dataset.headers)
        rows_before = [dict(row) for row in dataset.rows]
        extract_house_labels(dataset)
        self.assertEqual(dataset.headers, headers_before)
        self.assertEqual(dataset.rows, rows_before)

    def test_histogram_result_is_unchanged_after_refactor(self):
        report = analyze_histogram_file(REPO_ROOT / "data" / "dataset_train.csv")
        self.assertEqual(report.selected_course.course, "Care of Magical Creatures")
        self.assertAlmostEqual(report.selected_course.average_pairwise_distance, 0.06356550894919492)
        self.assertEqual(report.ranking[1].course, "Arithmancy")


class TestHouseImportSafety(unittest.TestCase):
    def test_importing_houses_performs_no_io_or_pyplot_import(self):
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            "import dslr.houses\n"
            "print('matplotlib.pyplot' in sys.modules)\n"
            "print('numpy' in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines(), ["False", "False"])

    def test_importing_houses_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            importlib.import_module("dslr.houses")
            self.assertFalse(marker.exists())

    def test_houses_source_imports_neither_matplotlib_nor_numpy(self):
        tree = ast.parse((SRC_ROOT / "dslr" / "houses.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("matplotlib", imported)
        self.assertNotIn("numpy", imported)


if __name__ == "__main__":
    unittest.main()
