"""Tests for the mandatory scatter_plot.py program."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import math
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
    VisualizationError,
    analyze_scatter_dataset,
    analyze_scatter_file,
    calculate_pair_similarity,
    create_scatter,
    create_scatter_figure,
    extract_house_labels,
    extract_paired_points_by_house,
    format_scatter_report,
    load_csv,
    manual_pearson_correlation,
    rank_feature_pairs,
    render_scatter,
    select_scatter_columns,
)
from dslr.errors import DatasetFormatError  # noqa: E402
from dslr.plotting import import_pyplot  # noqa: E402


REAL_FEATURES = [
    "Arithmancy",
    "Astronomy",
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Care of Magical Creatures",
    "Charms",
    "Flying",
]

INPUT_HASHES = {
    REPO_ROOT / "subject" / "en.subject.pdf": (
        "25a228c96a25e7484faef086c5848a308f3b64d2150efc5243bb7ba1074bc037"
    ),
    REPO_ROOT / "data" / "dataset_train.csv": (
        "4c5d5707412273c6f37886d07ca462eec880c4df50c589c76c7be0faae0ae81f"
    ),
    REPO_ROOT / "data" / "dataset_test.csv": (
        "eec9c7aa259fe1ad6c1fa95cb4f286d3dcfc378b3176dac53491f3d85f49db88"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_scatter(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    return subprocess.run(
        [sys.executable, "scatter_plot.py", *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class TestScatterFeatureSelection(unittest.TestCase):
    def test_source_order_and_exclusions(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        self.assertEqual(
            select_scatter_columns(dataset),
            ["Similar A", "Similar B", "Other", "Inverse"],
        )

    def test_optional_exclusions_work_and_do_not_mutate_headers(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        headers = list(dataset.headers)
        selected = select_scatter_columns(dataset, excluded=["Other"])
        selected.append("Mutated")
        self.assertEqual(
            select_scatter_columns(dataset, excluded=["Other"]),
            ["Similar A", "Similar B", "Inverse"],
        )
        self.assertEqual(dataset.headers, headers)

    def test_no_or_fewer_than_two_features_raise_visualization_error(self):
        for fixture in ["scatter_no_numeric_features.csv", "scatter_index_only.csv"]:
            with self.subTest(fixture=fixture):
                with self.assertRaises(VisualizationError):
                    rank_feature_pairs(load_csv(FIXTURES / fixture))

        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        with self.assertRaises(VisualizationError):
            rank_feature_pairs_with_exclusions_for_test(dataset, ["Similar B", "Other", "Inverse"])


class TestPairedExtraction(unittest.TestCase):
    def test_complete_rows_are_retained_and_grouped_in_order(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        grouped = extract_paired_points_by_house(
            dataset,
            "Similar A",
            "Similar B",
            CANONICAL_HOUSE_ORDER,
        )
        self.assertEqual(grouped[0][0], "Gryffindor")
        self.assertEqual(grouped[0][1], ((1.0, 2.0), (5.0, 10.0)))
        self.assertEqual(grouped[1][1], ((2.0, 4.0), (6.0, 12.0)))

    def test_missing_x_or_y_rows_are_skipped_without_zero_imputation(self):
        dataset = load_csv(FIXTURES / "scatter_missing_values.csv")
        grouped = extract_paired_points_by_house(
            dataset,
            "Feature X",
            "Feature Y",
            CANONICAL_HOUSE_ORDER,
        )
        counts = {house: len(points) for house, points in grouped}
        self.assertEqual(counts, {"Gryffindor": 2, "Hufflepuff": 0, "Ravenclaw": 0, "Slytherin": 1})
        all_points = [point for _house, points in grouped for point in points]
        self.assertNotIn((0.0, 4.0), all_points)
        self.assertNotIn((3.0, 0.0), all_points)

    def test_returned_structure_is_isolated_and_same_feature_fails(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        grouped = extract_paired_points_by_house(
            dataset,
            "Similar A",
            "Similar B",
            CANONICAL_HOUSE_ORDER,
        )
        grouped += (("Other", ()),)
        self.assertEqual(len(extract_paired_points_by_house(dataset, "Similar A", "Similar B", CANONICAL_HOUSE_ORDER)), 4)
        with self.assertRaises(VisualizationError):
            extract_paired_points_by_house(dataset, "Similar A", "Similar A", CANONICAL_HOUSE_ORDER)

    def test_malformed_numerical_values_fail_cleanly(self):
        dataset = load_csv(FIXTURES / "scatter_malformed_numeric.csv")
        with self.assertRaises(DatasetFormatError):
            extract_paired_points_by_house(
                dataset,
                "Feature A",
                "Feature B",
                CANONICAL_HOUSE_ORDER,
            )


class TestManualPearsonCorrelation(unittest.TestCase):
    def test_hand_calculated_correlations(self):
        self.assertAlmostEqual(manual_pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertAlmostEqual(manual_pearson_correlation([1, 2, 3, 4], [-1, -2, -3, -4]), -1.0)
        self.assertAlmostEqual(manual_pearson_correlation([-1, 0, 1, 0], [0, 1, 0, -1]), 0.0)

    def test_mixed_numbers_negative_values_generator_and_determinism(self):
        x = [1, 2.5, -3, 4]
        y = [2, 5.0, -6, 8]
        before = list(x)
        self.assertAlmostEqual(manual_pearson_correlation(x, y), 1.0)
        self.assertAlmostEqual(manual_pearson_correlation((value for value in x), (value for value in y)), 1.0)
        self.assertEqual(x, before)
        self.assertAlmostEqual(manual_pearson_correlation(x, y), manual_pearson_correlation(x, y))

    def test_invalid_inputs_raise_visualization_error(self):
        invalid_cases = [
            ([1], [2]),
            ([1, 2], [1]),
            ([1, 1], [2, 3]),
            ([1, 2], [3, 3]),
            ([True, 2], [1, 2]),
            ([False, 2], [1, 2]),
            (["1", 2], [1, 2]),
            ([float("nan"), 2], [1, 2]),
            ([float("inf"), 2], [1, 2]),
            ([object(), 2], [1, 2]),
        ]
        for x_values, y_values in invalid_cases:
            with self.subTest(x=x_values, y=y_values):
                with self.assertRaises(VisualizationError):
                    manual_pearson_correlation(x_values, y_values)

    def test_result_stays_within_bounds(self):
        value = manual_pearson_correlation([1, 2, 3], [3, 2, 1])
        self.assertGreaterEqual(value, -1.0)
        self.assertLessEqual(value, 1.0)


class TestPairRanking(unittest.TestCase):
    def test_every_unordered_pair_is_generated_once_in_source_order(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        ranking = rank_feature_pairs(dataset)
        pairs = {(item.x_feature, item.y_feature) for item in ranking}
        self.assertEqual(len(pairs), 6)
        self.assertIn(("Similar A", "Similar B"), pairs)
        self.assertIn(("Other", "Inverse"), pairs)

    def test_absolute_correlation_ranking_preserves_signed_value(self):
        dataset = load_csv(FIXTURES / "scatter_tie.csv")
        ranking = rank_feature_pairs(dataset)
        self.assertEqual(ranking[0].x_feature, "A")
        self.assertEqual(ranking[0].y_feature, "B")
        self.assertAlmostEqual(ranking[0].correlation, 1.0)
        self.assertEqual(ranking[1].x_feature, "A")
        self.assertEqual(ranking[1].y_feature, "C")
        self.assertAlmostEqual(ranking[1].correlation, -1.0)

    def test_negative_perfect_pair_can_rank_first(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        result = calculate_pair_similarity(dataset, "Similar A", "Inverse")
        self.assertAlmostEqual(result.correlation, -1.0)
        self.assertAlmostEqual(result.absolute_correlation, 1.0)
        self.assertEqual(result.paired_count, 8)

    def test_constant_and_insufficient_pairs_are_excluded(self):
        for fixture in ["scatter_constant_feature.csv", "scatter_insufficient_pairs.csv"]:
            with self.subTest(fixture=fixture):
                with self.assertRaises(VisualizationError):
                    rank_feature_pairs(load_csv(FIXTURES / fixture))

    def test_repeated_rankings_are_identical_and_dataclass_frozen(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        first = rank_feature_pairs(dataset)
        second = rank_feature_pairs(dataset)
        self.assertEqual(first, second)
        with self.assertRaises(Exception):
            first[0].paired_count = 0


class TestScatterAnalysis(unittest.TestCase):
    def test_analysis_structure_and_no_plotting_side_effects(self):
        dataset = load_csv(FIXTURES / "scatter_known_answer.csv")
        sys.modules.pop("matplotlib.pyplot", None)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            analysis = analyze_scatter_dataset(dataset)
        self.assertEqual(captured.getvalue(), "")
        self.assertFalse((REPO_ROOT / "scatter.png").exists())
        self.assertNotIn("matplotlib.pyplot", sys.modules)
        self.assertEqual(analysis.selected, analysis.ranking[0])
        self.assertEqual(analysis.selected.x_feature, "Similar A")
        self.assertEqual(analysis.selected.y_feature, "Similar B")
        self.assertEqual(analysis.houses, CANONICAL_HOUSE_ORDER)
        self.assertEqual(len(analysis.grouped_points), 4)
        self.assertEqual(analyze_scatter_dataset(dataset), analysis)

    def test_missing_house_and_dataset_test_fail_cleanly(self):
        for fixture in ["scatter_missing_house.csv", "scatter_one_house.csv"]:
            with self.subTest(fixture=fixture):
                with self.assertRaises(VisualizationError):
                    analyze_scatter_file(FIXTURES / fixture)
        with self.assertRaises(VisualizationError):
            analyze_scatter_file(REPO_ROOT / "data" / "dataset_test.csv")


class TestScatterFigureAndRendering(unittest.TestCase):
    def test_create_scatter_figure_contract(self):
        analysis = analyze_scatter_file(FIXTURES / "scatter_known_answer.csv")
        figure = create_scatter_figure(analysis)
        try:
            self.assertEqual(len(figure.axes), 1)
            axes = figure.axes[0]
            self.assertIn("Similar A", axes.get_title())
            self.assertIn("Similar B", axes.get_title())
            self.assertIn("Pearson r=1.000000", axes.get_title())
            self.assertEqual(axes.get_xlabel(), "Similar A")
            self.assertEqual(axes.get_ylabel(), "Similar B")
            labels = [text.get_text() for text in axes.get_legend().get_texts()]
            self.assertEqual(labels, list(CANONICAL_HOUSE_ORDER))
            self.assertEqual(len(axes.collections), 4)
            point_counts = [len(collection.get_offsets()) for collection in axes.collections]
            self.assertEqual(point_counts, [2, 2, 2, 2])
        finally:
            import_pyplot().close(figure)

    def test_missing_observations_are_not_plotted_as_zero(self):
        dataset = load_csv(FIXTURES / "scatter_missing_values.csv")
        houses = extract_house_labels(dataset)
        grouped = extract_paired_points_by_house(dataset, "Feature X", "Feature Y", houses)
        analysis = analyze_scatter_dataset(dataset)
        self.assertEqual(grouped, analysis.grouped_points)
        figure = create_scatter_figure(analysis)
        try:
            offsets = [tuple(point) for collection in figure.axes[0].collections for point in collection.get_offsets()]
            self.assertNotIn((0.0, 4.0), offsets)
            self.assertNotIn((3.0, 0.0), offsets)
        finally:
            import_pyplot().close(figure)

    def test_create_figure_does_not_show_save_or_force_backend(self):
        analysis = analyze_scatter_file(FIXTURES / "scatter_known_answer.csv")
        pyplot = import_pyplot()
        from matplotlib.figure import Figure

        with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(Figure, "savefig") as save_mock:
            figure = create_scatter_figure(analysis)
        try:
            show_mock.assert_not_called()
            save_mock.assert_not_called()
        finally:
            pyplot.close(figure)

    def test_render_without_save_shows_once_and_closes(self):
        analysis = analyze_scatter_file(FIXTURES / "scatter_known_answer.csv")
        pyplot = import_pyplot()
        with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(pyplot, "close", wraps=pyplot.close) as close_mock:
            self.assertIsNone(render_scatter(analysis))
        show_mock.assert_called_once_with()
        self.assertEqual(close_mock.call_count, 1)

    def test_render_with_save_writes_png_and_closes(self):
        analysis = analyze_scatter_file(FIXTURES / "scatter_known_answer.csv")
        pyplot = import_pyplot()
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "nested" / "scatter.png"
            with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(pyplot, "close", wraps=pyplot.close) as close_mock:
                result = render_scatter(analysis, destination)
            self.assertEqual(result, destination)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            show_mock.assert_not_called()
            self.assertEqual(close_mock.call_count, 1)

    def test_failed_save_removes_partial_and_invalid_path_raises(self):
        analysis = analyze_scatter_file(FIXTURES / "scatter_known_answer.csv")
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "partial.png"

            def failing_save(figure, filename, *args, **kwargs):
                Path(filename).write_bytes(b"partial")
                raise OSError("forced failure")

            with mock.patch.object(Figure, "savefig", new=failing_save):
                with self.assertRaises(VisualizationError):
                    render_scatter(analysis, destination)
            self.assertFalse(destination.exists())

            with self.assertRaises(VisualizationError):
                render_scatter(analysis, Path(tmp_name))


class TestScatterRootCli(unittest.TestCase):
    def test_help_exits_zero_and_does_not_import_pyplot(self):
        code = (
            "import sys\n"
            "import importlib.util\n"
            "from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('scatter_help_probe', Path('scatter_plot.py'))\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "try:\n"
            "    module.main(['--help'])\n"
            "except SystemExit:\n"
            "    pass\n"
            "print('PYplot imported:', 'matplotlib.pyplot' in sys.modules)\n"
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
        self.assertIn("usage:", result.stdout)
        self.assertIn("DATASET", result.stdout)
        self.assertIn("--save", result.stdout)
        self.assertIn("PYplot imported: False", result.stdout)

    def test_missing_argument_exits_two(self):
        result = run_scatter()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)

    def test_known_fixture_with_save(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "scatter.png"
            result = run_scatter(
                "tests/fixtures/scatter_known_answer.csv",
                "--save",
                str(destination),
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, "")
            self.assertIn("Similar A and Similar B", result.stdout)
            self.assertIn("Pearson correlation: 1.000000", result.stdout)
            self.assertIn("Paired observations: 8", result.stdout)
            self.assertIn(str(destination), result.stdout)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_real_training_data_with_save(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "real_scatter.png"
            result = run_scatter("data/dataset_train.csv", "--save", str(destination))
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, "")
            self.assertIn("Astronomy and Defense Against the Dark Arts", result.stdout)
            self.assertIn("Pearson correlation: -1.000000", result.stdout)
            self.assertIn("Paired observations: 1537", result.stdout)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_expected_errors_exit_one_without_partial_success(self):
        fixtures = [
            "does-not-exist.csv",
            "tests/fixtures/scatter_no_house_column.csv",
            "tests/fixtures/scatter_missing_house.csv",
            "tests/fixtures/scatter_one_house.csv",
            "tests/fixtures/scatter_no_numeric_features.csv",
            "tests/fixtures/scatter_constant_feature.csv",
            "data/dataset_test.csv",
        ]
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                with tempfile.TemporaryDirectory() as tmp_name:
                    destination = Path(tmp_name) / "failed.png"
                    result = run_scatter(fixture, "--save", str(destination))
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("scatter_plot.py: error:", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(destination.exists())

    def test_importing_root_scatter_does_not_execute_main_or_import_pyplot(self):
        code = (
            "import importlib.util\n"
            "import sys\n"
            "from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('root_scatter_import_test', Path('scatter_plot.py'))\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "print(callable(module.build_parser))\n"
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
        self.assertEqual(result.stdout.splitlines(), ["True", "False"])

    def test_two_fresh_real_executions_are_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            first = run_scatter("data/dataset_train.csv", "--save", str(Path(tmp_name) / "one.png"))
            second = run_scatter("data/dataset_train.csv", "--save", str(Path(tmp_name) / "two.png"))
        self.assertEqual(first.returncode, 0)
        self.assertEqual(first.stdout.splitlines()[:3], second.stdout.splitlines()[:3])


class TestRealDslrScatterValidation(unittest.TestCase):
    def test_real_dataset_selection_and_counts(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        self.assertEqual(dataset.row_count, 1600)
        self.assertEqual(len(dataset.headers), 19)
        self.assertEqual(extract_house_labels(dataset), CANONICAL_HOUSE_ORDER)
        self.assertEqual(select_scatter_columns(dataset), REAL_FEATURES)
        ranking = rank_feature_pairs(dataset)
        self.assertEqual(len(ranking), 78)
        selected = ranking[0]
        self.assertEqual(selected.x_feature, "Astronomy")
        self.assertEqual(selected.y_feature, "Defense Against the Dark Arts")
        self.assertAlmostEqual(selected.correlation, -1.0)
        self.assertAlmostEqual(selected.absolute_correlation, 1.0)
        self.assertEqual(selected.paired_count, 1537)
        runner_up = ranking[1]
        self.assertEqual((runner_up.x_feature, runner_up.y_feature), ("History of Magic", "Flying"))
        self.assertAlmostEqual(runner_up.correlation, -0.8962834248882757)
        self.assertEqual(runner_up.paired_count, 1557)

    def test_real_analysis_grouped_counts_and_figure(self):
        analysis = analyze_scatter_file(REPO_ROOT / "data" / "dataset_train.csv")
        counts = {house: len(points) for house, points in analysis.grouped_points}
        self.assertEqual(counts, {"Gryffindor": 317, "Hufflepuff": 506, "Ravenclaw": 426, "Slytherin": 288})
        figure = create_scatter_figure(analysis)
        try:
            self.assertEqual(len(figure.axes), 1)
            labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
            self.assertEqual(labels, list(CANONICAL_HOUSE_ORDER))
            self.assertIn("Astronomy", figure.axes[0].get_title())
            self.assertIn("Defense Against the Dark Arts", figure.axes[0].get_ylabel())
        finally:
            import_pyplot().close(figure)

    def test_real_input_hashes_remain_unchanged(self):
        analyze_scatter_file(REPO_ROOT / "data" / "dataset_train.csv")
        for path, expected in INPUT_HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(sha256(path), expected)


class TestScatterForbiddenShortcutAudit(unittest.TestCase):
    def test_scatter_sources_avoid_forbidden_imports_calls_and_special_cases(self):
        forbidden_imports = {
            "numpy",
            "pandas",
            "seaborn",
            "scipy",
            "sklearn",
            "statistics",
            "plotly",
            "bokeh",
        }
        forbidden_calls = {
            "corr",
            "corrcoef",
            "correlate",
            "covariance",
            "cov",
            "pearsonr",
            "spearmanr",
            "kendalltau",
            "linregress",
            "polyfit",
            "poly1d",
            "LinearRegression",
            "pairplot",
            "regplot",
            "lmplot",
            "use",
            "switch_backend",
        }
        forbidden_constants = {
            "Astronomy",
            "Defense Against the Dark Arts",
            "History of Magic",
            "Flying",
        }
        for path in [
            SRC_ROOT / "dslr" / "houses.py",
            SRC_ROOT / "dslr" / "scatter.py",
            REPO_ROOT / "scatter_plot.py",
        ]:
            with self.subTest(path=path):
                tree = ast.parse(path.read_text())
                imported = set()
                constants = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, forbidden_calls)
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, forbidden_calls)
                    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                        constants.add(node.value)
                self.assertTrue(forbidden_imports.isdisjoint(imported))
                if path.name in {"scatter.py", "scatter_plot.py"}:
                    self.assertTrue(forbidden_constants.isdisjoint(constants))


def rank_feature_pairs_with_exclusions_for_test(dataset, excluded):
    selected = select_scatter_columns(dataset, excluded=excluded)
    if len(selected) < 2:
        raise VisualizationError("not enough features")
    return selected


if __name__ == "__main__":
    unittest.main()
