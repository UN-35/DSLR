"""Tests for the mandatory pair_plot.py program."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import os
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
    CANONICAL_HOUSE_ORDER,
    PairPlotError,
    VisualizationError,
    analyze_pair_plot_dataset,
    analyze_pair_plot_file,
    create_pair_plot_figure,
    derive_model_feature_selection,
    format_pair_plot_report,
    load_csv,
    render_pair_plot,
)
from dslr.errors import DatasetFormatError, DatasetNotFoundError, MissingColumnError  # noqa: E402
from dslr.pair_plot import create_pair_plot  # noqa: E402
from dslr.plotting import import_pyplot  # noqa: E402


REAL_SELECTED = [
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
]


def run_pair_plot(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    return subprocess.run(
        [sys.executable, "pair_plot.py", *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def png_signature(path: Path) -> str:
    return path.read_bytes()[:8].hex()


class TestPairPlotAnalysis(unittest.TestCase):
    def test_valid_fixture_analysis(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        captured = io.StringIO()
        before_files = set(Path(tempfile.gettempdir()).iterdir())
        with contextlib.redirect_stdout(captured):
            analysis = analyze_pair_plot_dataset(dataset)
        self.assertEqual(captured.getvalue(), "")
        self.assertEqual(analysis.features, ("Useful A", "Useful B", "Homogeneous", "Redundant A"))
        self.assertEqual(analysis.houses, CANONICAL_HOUSE_ORDER)
        self.assertEqual(len(analysis.pair_ranking), 6)
        self.assertEqual(analysis.selection.selected, ("Useful A", "Useful B"))
        self.assertEqual(before_files, set(Path(tempfile.gettempdir()).iterdir()))
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            "from dslr import load_csv, analyze_pair_plot_dataset\n"
            f"dataset = load_csv({str(FIXTURES / 'pair_plot_known_selection.csv')!r})\n"
            "analyze_pair_plot_dataset(dataset)\n"
            "print('matplotlib.pyplot' in sys.modules)\n"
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
        self.assertEqual(result.stdout.strip(), "False")

    def test_repeated_analysis_is_deterministic_and_does_not_mutate(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        before = list(dataset.headers)
        self.assertEqual(analyze_pair_plot_dataset(dataset), analyze_pair_plot_dataset(dataset))
        self.assertEqual(dataset.headers, before)

    def test_input_failures(self):
        with self.assertRaises(DatasetNotFoundError):
            analyze_pair_plot_file(FIXTURES / "missing.csv")
        failure_cases = [
            ("pair_plot_no_house_column.csv", MissingColumnError),
            ("pair_plot_missing_house.csv", VisualizationError),
            ("pair_plot_one_house.csv", VisualizationError),
            ("pair_plot_no_numeric_features.csv", PairPlotError),
            ("pair_plot_one_numeric_feature.csv", PairPlotError),
            ("pair_plot_constant_feature.csv", VisualizationError),
            ("pair_plot_malformed_numeric.csv", DatasetFormatError),
        ]
        for fixture, error_type in failure_cases:
            with self.subTest(fixture=fixture):
                with self.assertRaises(error_type):
                    analyze_pair_plot_dataset(load_csv(FIXTURES / fixture))
        with self.assertRaises(VisualizationError):
            analyze_pair_plot_dataset(load_csv(REPO_ROOT / "data" / "dataset_test.csv"))


class TestPairPlotMatrix(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "pair_plot_long_headers.csv")
        self.analysis = analyze_pair_plot_dataset(self.dataset)
        self.pyplot = import_pyplot()

    def tearDown(self):
        self.pyplot.close("all")

    def test_matrix_structure_and_labels(self):
        figure = create_pair_plot_figure(self.dataset, self.analysis)
        self.assertEqual(len(figure.axes), 9)
        self.assertEqual(len(self.analysis.features), 3)
        self.assertEqual(len(self.analysis.pair_ranking), 3)
        self.assertEqual(len(figure.legends), 1)
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertEqual(labels, list(CANONICAL_HOUSE_ORDER))
        self.assertIn("selected model features", figure._suptitle.get_text())
        all_labels = [axis.get_xlabel() for axis in figure.axes] + [
            axis.get_ylabel() for axis in figure.axes
        ]
        self.assertTrue(any("Defense Against" in label for label in all_labels))
        self.assertTrue(any("Care of Magical" in label for label in all_labels))

    def test_cell_contents(self):
        figure = create_pair_plot_figure(self.dataset, self.analysis)
        axes = figure.axes
        diagonal = [axes[0], axes[4], axes[8]]
        lower = [axes[3], axes[6], axes[7]]
        upper = [axes[1], axes[2], axes[5]]
        self.assertEqual(len(diagonal), 3)
        self.assertEqual(len(lower), 3)
        self.assertEqual(len(upper), 3)
        self.assertTrue(all(axis.patches or axis.lines for axis in diagonal))
        self.assertTrue(all(axis.collections for axis in lower))
        self.assertTrue(all("r =" in axis.texts[0].get_text() and "n =" in axis.texts[0].get_text() for axis in upper))

    def test_create_figure_has_no_show_save_or_backend_forcing(self):
        with mock.patch.object(self.pyplot, "show") as show_mock:
            figure = create_pair_plot_figure(self.dataset, self.analysis)
        show_mock.assert_not_called()
        self.assertEqual(len(figure.axes), 9)


class TestPairPlotRendering(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        self.analysis = analyze_pair_plot_dataset(self.dataset)
        self.pyplot = import_pyplot()

    def tearDown(self):
        self.pyplot.close("all")

    def test_render_without_save_shows_once_and_closes(self):
        with mock.patch.object(self.pyplot, "show") as show_mock:
            result = render_pair_plot(self.dataset, self.analysis)
        self.assertIsNone(result)
        show_mock.assert_called_once()
        self.assertEqual(self.pyplot.get_fignums(), [])

    def test_render_with_save_writes_png_and_closes(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_name:
            output = Path(tmp_name) / "nested" / "pair.png"
            with mock.patch.object(self.pyplot, "show") as show_mock:
                result = render_pair_plot(self.dataset, self.analysis, output)
            self.assertEqual(result, output)
            show_mock.assert_not_called()
            self.assertTrue(output.is_file())
            self.assertEqual(png_signature(output), "89504e470d0a1a0a")
            self.assertEqual(self.pyplot.get_fignums(), [])
            self.assertNotIn(REPO_ROOT, output.resolve().parents)

    def test_failed_save_removes_partial_output_and_directory_path_fails(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_name:
            output = Path(tmp_name) / "partial.png"
            original = self.pyplot.Figure.savefig

            def failing_savefig(figure, filename, *args, **kwargs):
                Path(filename).write_bytes(b"partial")
                raise OSError("planned failure")

            with mock.patch.object(self.pyplot.Figure, "savefig", failing_savefig):
                with self.assertRaises(VisualizationError):
                    render_pair_plot(self.dataset, self.analysis, output)
            self.assertFalse(output.exists())
            self.pyplot.Figure.savefig = original

            with self.assertRaises(VisualizationError):
                render_pair_plot(self.dataset, self.analysis, Path(tmp_name))


class TestPairPlotReportAndCli(unittest.TestCase):
    def test_report_contains_decision_and_is_deterministic(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        analysis = analyze_pair_plot_dataset(dataset)
        report = format_pair_plot_report(analysis, "/tmp/out.png")
        self.assertEqual(report, format_pair_plot_report(analysis, "/tmp/out.png"))
        self.assertIn("Pair plot course features: 4", report)
        self.assertIn("Evaluated feature pairs: 6", report)
        self.assertIn("Selected logistic-regression features (2):", report)
        self.assertIn("Useful A, Useful B", report)
        self.assertIn("Homogeneous - low_house_discrimination", report)
        self.assertIn("Redundant A - redundant_feature with Useful A", report)
        self.assertIn("Pair plot saved to: /tmp/out.png", report)
        self.assertNotIn("\x1b[", report)

    def test_root_cli_fixture_and_real_success(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_name:
            fixture_png = Path(tmp_name) / "fixture.png"
            result = run_pair_plot(
                "tests/fixtures/pair_plot_known_selection.csv",
                "--save",
                str(fixture_png),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertIn("Pair plot course features: 4", result.stdout)
            self.assertIn("Evaluated feature pairs: 6", result.stdout)
            self.assertIn("Useful A, Useful B", result.stdout)
            self.assertIn(str(fixture_png), result.stdout)
            self.assertTrue(fixture_png.is_file())
            self.assertEqual(png_signature(fixture_png), "89504e470d0a1a0a")

            real_png = Path(tmp_name) / "real.png"
            real = run_pair_plot("data/dataset_train.csv", "--save", str(real_png))
            self.assertEqual(real.returncode, 0, real.stderr)
            self.assertIn("Pair plot course features: 13", real.stdout)
            self.assertIn("Evaluated feature pairs: 78", real.stdout)
            self.assertIn("Selected logistic-regression features (10):", real.stdout)
            for feature in REAL_SELECTED:
                self.assertIn(feature, real.stdout)
            self.assertIn("Care of Magical Creatures - low_house_discrimination", real.stdout)
            self.assertIn("Arithmancy - low_house_discrimination", real.stdout)
            self.assertIn("Defense Against the Dark Arts - redundant_feature with Astronomy", real.stdout)
            self.assertTrue(real_png.is_file())
            self.assertEqual(png_signature(real_png), "89504e470d0a1a0a")

    def test_cli_help_errors_and_import_safety(self):
        help_result = run_pair_plot("--help")
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("usage:", help_result.stdout)
        self.assertIn("DATASET", help_result.stdout)
        self.assertIn("--save", help_result.stdout)
        self.assertNotIn("Traceback", help_result.stderr)

        missing = run_pair_plot()
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)

        for fixture in [
            "does-not-exist.csv",
            "tests/fixtures/pair_plot_no_house_column.csv",
            "tests/fixtures/pair_plot_missing_house.csv",
            "tests/fixtures/pair_plot_one_house.csv",
            "tests/fixtures/pair_plot_no_numeric_features.csv",
            "tests/fixtures/pair_plot_one_numeric_feature.csv",
            "data/dataset_test.csv",
        ]:
            with self.subTest(fixture=fixture):
                result = run_pair_plot(fixture)
                self.assertEqual(result.returncode, 1)
                self.assertNotIn("Traceback", result.stderr)
                self.assertNotIn("Pair plot course features", result.stdout)

        code = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            f"path = Path({str(REPO_ROOT / 'pair_plot.py')!r})\n"
            "spec = importlib.util.spec_from_file_location('pair_plot_import', path)\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "print('matplotlib.pyplot' in sys.modules)\n"
        )
        imported = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(imported.returncode, 0)
        self.assertEqual(imported.stdout.strip(), "False")

    def test_two_fresh_real_reports_are_deterministic(self):
        first = run_pair_plot("data/dataset_train.csv", "--save", "/tmp/dslr_pair_test_a.png")
        second = run_pair_plot("data/dataset_train.csv", "--save", "/tmp/dslr_pair_test_b.png")
        self.assertEqual(first.returncode, 0)
        self.assertEqual(second.returncode, 0)
        normalized_first = first.stdout.replace("/tmp/dslr_pair_test_a.png", "<path>")
        normalized_second = second.stdout.replace("/tmp/dslr_pair_test_b.png", "<path>")
        self.assertEqual(normalized_first, normalized_second)
        Path("/tmp/dslr_pair_test_a.png").unlink(missing_ok=True)
        Path("/tmp/dslr_pair_test_b.png").unlink(missing_ok=True)


class TestRealPairPlotValidation(unittest.TestCase):
    def test_real_matrix_and_decision(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        analysis = analyze_pair_plot_dataset(dataset)
        self.assertEqual(dataset.row_count, 1600)
        self.assertEqual(len(dataset.headers), 19)
        self.assertEqual(analysis.houses, CANONICAL_HOUSE_ORDER)
        self.assertEqual(len(analysis.features), 13)
        self.assertEqual(len(analysis.pair_ranking), 78)
        self.assertEqual(len(analysis.selection.selected), 10)
        self.assertEqual(list(analysis.selection.selected), REAL_SELECTED)
        figure = create_pair_plot_figure(dataset, analysis)
        self.assertEqual(len(figure.axes), 169)
        self.assertEqual(len(figure.legends), 1)
        self.assertEqual(
            [text.get_text() for text in figure.legends[0].get_texts()],
            list(CANONICAL_HOUSE_ORDER),
        )
        import_pyplot().close(figure)


class TestPairPlotForbiddenShortcutAudit(unittest.TestCase):
    def test_pair_plot_sources_avoid_forbidden_imports_calls_and_special_cases(self):
        forbidden_imports = {"numpy", "pandas", "seaborn", "scipy", "sklearn", "statistics", "plotly", "bokeh"}
        forbidden_calls = {
            "pairplot",
            "scatter_matrix",
            "corr",
            "corrcoef",
            "pearsonr",
            "cov",
            "covariance",
            "linregress",
            "polyfit",
            "use",
            "switch_backend",
        }
        for path in [
            SRC_ROOT / "dslr" / "feature_selection.py",
            SRC_ROOT / "dslr" / "pair_plot.py",
            REPO_ROOT / "pair_plot.py",
        ]:
            tree = ast.parse(path.read_text())
            imported = set()
            string_constants = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
                elif isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Name):
                        self.assertNotIn(func.id, forbidden_calls)
                    elif isinstance(func, ast.Attribute):
                        self.assertNotIn(func.attr, forbidden_calls)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    string_constants.append(node.value)
            self.assertTrue(imported.isdisjoint(forbidden_imports))
            for real_name in [
                "Arithmancy",
                "Astronomy",
                "Defense Against the Dark Arts",
                "Care of Magical Creatures",
            ]:
                self.assertNotIn(real_name, string_constants)


if __name__ == "__main__":
    unittest.main()
