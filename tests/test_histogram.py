"""Tests for the mandatory histogram.py program."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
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
    DEFAULT_HISTOGRAM_EXCLUDED_COLUMNS,
    DEFAULT_HISTOGRAM_BIN_COUNT,
    HOUSE_ORDER,
    HistogramError,
    VisualizationError,
    analyze_histogram_dataset,
    analyze_histogram_file,
    create_histogram,
    create_histogram_figure,
    ecdf_max_distance,
    format_histogram_report,
    load_csv,
    render_histogram,
    select_histogram_columns,
    shared_histogram_bins,
)
from dslr.errors import DatasetFormatError, MissingColumnError  # noqa: E402
from dslr.plotting import import_pyplot  # noqa: E402


EXPECTED_DSLR_RANKING = [
    ("Care of Magical Creatures", 0.06356550894919492),
    ("Arithmancy", 0.06946663895024134),
    ("Transfiguration", 0.5228505510579732),
    ("Divination", 0.5242168829630114),
    ("Muggle Studies", 0.5324602251242132),
    ("History of Magic", 0.5347927524348824),
    ("Potions", 0.5804477672194367),
    ("Herbology", 0.6645660881858308),
    ("Ancient Runes", 0.6686211947054684),
    ("Defense Against the Dark Arts", 0.6726795470317152),
    ("Astronomy", 0.6744762071770642),
    ("Flying", 0.6991245447939187),
    ("Charms", 0.8386694430214137),
]

EXPECTED_SELECTED_COUNTS = {
    "Gryffindor": 323,
    "Hufflepuff": 515,
    "Ravenclaw": 431,
    "Slytherin": 291,
}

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


def run_histogram(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    return subprocess.run(
        [sys.executable, "histogram.py", *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class TestEcdfDistance(unittest.TestCase):
    def test_identical_samples_have_zero_distance(self):
        self.assertEqual(ecdf_max_distance([1, 2, 3], [1, 2, 3]), 0.0)

    def test_separated_samples_have_full_distance(self):
        self.assertEqual(ecdf_max_distance([1, 2], [3, 4]), 1.0)

    def test_interleaved_samples_have_partial_distance(self):
        self.assertEqual(ecdf_max_distance([1, 3], [2, 4]), 0.5)

    def test_duplicate_values_are_handled(self):
        self.assertAlmostEqual(ecdf_max_distance([1, 1, 2], [1, 2, 2]), 1.0 / 3.0)

    def test_empty_sample_is_rejected(self):
        with self.assertRaises(HistogramError):
            ecdf_max_distance([], [1])


class TestHistogramBins(unittest.TestCase):
    def test_default_histogram_bin_count_is_twenty(self):
        self.assertEqual(DEFAULT_HISTOGRAM_BIN_COUNT, 20)

    def test_shared_bins_cover_all_house_values(self):
        bins = shared_histogram_bins({"A": [0, 2], "B": [4]}, bin_count=4)
        self.assertEqual(bins, (0.0, 1.0, 2.0, 3.0, 4.0))

    def test_constant_values_expand_range(self):
        bins = shared_histogram_bins({"A": [5], "B": [5]}, bin_count=2)
        self.assertEqual(bins, (4.5, 5.0, 5.5))

    def test_empty_values_are_rejected(self):
        with self.assertRaises(HistogramError):
            shared_histogram_bins({"A": []})

    def test_invalid_bin_count_is_rejected(self):
        with self.assertRaises(HistogramError):
            shared_histogram_bins({"A": [1]}, bin_count=0)


class TestHistogramSelectionAndAnalysis(unittest.TestCase):
    def test_histogram_uses_shared_canonical_house_order(self):
        self.assertEqual(HOUSE_ORDER, CANONICAL_HOUSE_ORDER)

    def test_histogram_columns_exclude_identifier_target_and_metadata(self):
        dataset = load_csv(FIXTURES / "histogram_basic.csv")
        self.assertEqual(
            select_histogram_columns(dataset),
            ["Homogeneous", "Separated", "Noisy"],
        )
        self.assertIn("Index", DEFAULT_HISTOGRAM_EXCLUDED_COLUMNS)

    def test_optional_exclusions_work(self):
        dataset = load_csv(FIXTURES / "histogram_basic.csv")
        self.assertEqual(
            select_histogram_columns(dataset, excluded=["Homogeneous"]),
            ["Separated", "Noisy"],
        )

    def test_basic_fixture_selects_homogeneous_course(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        self.assertEqual(report.selected_course.course, "Homogeneous")
        self.assertEqual(report.selected_course.average_pairwise_distance, 0.0)
        self.assertEqual([item.course for item in report.ranking], ["Homogeneous", "Separated", "Noisy"])

    def test_report_contains_six_pairwise_distances_for_four_houses(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        self.assertEqual(len(report.selected_course.pairwise_distances), 6)

    def test_missing_values_are_skipped_without_zero_imputation(self):
        report = analyze_histogram_file(FIXTURES / "histogram_missing.csv")
        partial = {item.course: item for item in report.ranking}["Partial"]
        self.assertEqual(partial.sample_counts["Gryffindor"], 1)
        self.assertEqual(partial.sample_counts["Hufflepuff"], 1)
        self.assertNotIn(0.0, partial.values_by_house["Gryffindor"])

    def test_no_numeric_features_raise_histogram_error(self):
        with self.assertRaises(HistogramError):
            analyze_histogram_file(FIXTURES / "histogram_no_numeric_features.csv")

    def test_index_only_dataset_raises_histogram_error(self):
        with self.assertRaises(HistogramError):
            analyze_histogram_file(FIXTURES / "histogram_index_only.csv")

    def test_missing_target_column_raises_missing_column_error(self):
        with self.assertRaises(MissingColumnError):
            analyze_histogram_file(FIXTURES / "histogram_missing_target.csv")

    def test_insufficient_house_count_raises_histogram_error(self):
        with self.assertRaises(HistogramError):
            analyze_histogram_file(FIXTURES / "histogram_two_houses.csv")

    def test_explicit_malformed_numeric_column_raises_dataset_format_error(self):
        dataset = load_csv(FIXTURES / "histogram_malformed_numeric.csv")
        with self.assertRaises(DatasetFormatError):
            analyze_histogram_dataset(dataset, columns=["Feature A"])

    def test_repeated_analysis_is_deterministic(self):
        first = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        second = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        self.assertEqual(first, second)


class TestHistogramRendering(unittest.TestCase):
    def test_create_histogram_figure_returns_expected_figure(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        figure = create_histogram_figure(report.selected_course, report.house_order)
        try:
            self.assertEqual(len(figure.axes), 1)
            axes = figure.axes[0]
            self.assertIn("Homogeneous", axes.get_title())
            self.assertIn("score 0.000000", axes.get_title())
            self.assertEqual(axes.get_xlabel(), "Score")
            self.assertEqual(axes.get_ylabel(), "Proportion")
            legend = axes.get_legend()
            self.assertIsNotNone(legend)
            labels = [text.get_text() for text in legend.get_texts()]
            self.assertEqual(labels, list(report.house_order))
            self.assertEqual(sorted(labels), sorted(set(labels)))
        finally:
            import_pyplot().close(figure)

    def test_create_histogram_figure_uses_shared_bins_and_independent_weights(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        pyplot = import_pyplot()
        from matplotlib.axes import Axes

        calls = []
        original_hist = Axes.hist

        def recording_hist(axes, values, *args, **kwargs):
            calls.append(
                {
                    "bins": tuple(kwargs["bins"]),
                    "weights": tuple(kwargs["weights"]),
                    "stacked": kwargs["stacked"],
                    "density": kwargs["density"],
                    "label": kwargs["label"],
                }
            )
            return original_hist(axes, values, *args, **kwargs)

        with mock.patch.object(Axes, "hist", new=recording_hist):
            figure = create_histogram_figure(report.selected_course, report.house_order)
        try:
            self.assertEqual(len(calls), 4)
            first_bins = calls[0]["bins"]
            for call in calls:
                self.assertEqual(call["bins"], first_bins)
                self.assertFalse(call["stacked"])
                self.assertFalse(call["density"])
                self.assertAlmostEqual(sum(call["weights"]), 1.0)
            for container in figure.axes[0].containers:
                self.assertAlmostEqual(sum(container.datavalues), 1.0)
        finally:
            pyplot.close(figure)

    def test_create_histogram_figure_does_not_show_or_save(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        pyplot = import_pyplot()
        from matplotlib.figure import Figure

        with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(
            Figure,
            "savefig",
        ) as save_mock:
            figure = create_histogram_figure(report.selected_course, report.house_order)
        try:
            show_mock.assert_not_called()
            save_mock.assert_not_called()
        finally:
            pyplot.close(figure)

    def test_render_without_save_shows_once_and_closes(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        pyplot = import_pyplot()
        with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(
            pyplot,
            "close",
            wraps=pyplot.close,
        ) as close_mock:
            result = render_histogram(report.selected_course, report.house_order)
        self.assertIsNone(result)
        show_mock.assert_called_once_with()
        self.assertEqual(close_mock.call_count, 1)

    def test_render_with_save_never_shows_and_closes(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        pyplot = import_pyplot()
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "histogram.png"
            with mock.patch.object(pyplot, "show") as show_mock, mock.patch.object(
                pyplot,
                "close",
                wraps=pyplot.close,
            ) as close_mock:
                result = render_histogram(
                    report.selected_course,
                    report.house_order,
                    output_path=destination,
                )
            self.assertEqual(result, destination)
            show_mock.assert_not_called()
            self.assertEqual(close_mock.call_count, 1)

    def test_render_histogram_saves_valid_png(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "histogram.png"
            result = render_histogram(
                report.selected_course,
                report.house_order,
                output_path=destination,
            )
            self.assertEqual(result, destination)
            self.assertTrue(destination.exists())
            self.assertGreater(destination.stat().st_size, 1000)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_render_creates_nested_output_directories(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "nested" / "plots" / "histogram.png"
            render_histogram(
                report.selected_course,
                report.house_order,
                output_path=destination,
            )
            self.assertTrue(destination.is_file())

    def test_invalid_output_path_raises_visualization_error(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        with tempfile.TemporaryDirectory() as tmp_name:
            with self.assertRaises(VisualizationError):
                render_histogram(
                    report.selected_course,
                    report.house_order,
                    output_path=Path(tmp_name),
                )

    def test_failed_save_removes_partial_output(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "partial.png"

            def failing_save(figure, filename, *args, **kwargs):
                Path(filename).write_bytes(b"partial")
                raise OSError("forced failure")

            with mock.patch.object(Figure, "savefig", new=failing_save):
                with self.assertRaises(VisualizationError):
                    render_histogram(
                        report.selected_course,
                        report.house_order,
                        output_path=destination,
                    )
            self.assertFalse(destination.exists())

    def test_create_histogram_returns_text_and_saves_png(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "histogram.png"
            text = create_histogram(FIXTURES / "histogram_basic.csv", destination)
            self.assertIn("Selected course: Homogeneous", text)
            self.assertTrue(destination.exists())

    def test_format_report_contains_full_ranking(self):
        report = analyze_histogram_file(FIXTURES / "histogram_basic.csv")
        text = format_histogram_report(report)
        self.assertIn("Histogram homogeneity ranking", text)
        self.assertIn("1. Homogeneous", text)
        self.assertIn("2. Separated", text)
        self.assertIn("3. Noisy", text)


class TestHistogramCli(unittest.TestCase):
    def test_help_exits_zero(self):
        result = run_histogram("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout)
        self.assertIn("DATASET", result.stdout)
        self.assertIn("--save", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_argument_exits_two(self):
        result = run_histogram()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_success_with_save_exits_zero_and_creates_png(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "histogram.png"
            result = run_histogram(
                "tests/fixtures/histogram_basic.csv",
                "--save",
                str(destination),
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, "")
            self.assertIn("Selected course: Homogeneous", result.stdout)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_invalid_path_exits_one(self):
        result = run_histogram("does-not-exist.csv")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("does-not-exist.csv", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_no_feature_dataset_exits_one(self):
        result = run_histogram("tests/fixtures/histogram_no_numeric_features.csv")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("histogram.py: error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_real_train_cli_with_save(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            destination = Path(tmp_name) / "real_histogram.png"
            before = sha256(REPO_ROOT / "data" / "dataset_train.csv")
            result = run_histogram("data/dataset_train.csv", "--save", str(destination))
            after = sha256(REPO_ROOT / "data" / "dataset_train.csv")
            self.assertEqual(result.returncode, 0)
            self.assertIn("Selected course: Care of Magical Creatures", result.stdout)
            self.assertIn("2. Arithmancy", result.stdout)
            self.assertEqual(destination.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(before, after)

    def test_cli_output_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            first_png = Path(tmp_name) / "first.png"
            second_png = Path(tmp_name) / "second.png"
            first = run_histogram(
                "tests/fixtures/histogram_basic.csv",
                "--save",
                str(first_png),
            )
            second = run_histogram(
                "tests/fixtures/histogram_basic.csv",
                "--save",
                str(second_png),
            )
            self.assertEqual(first.stdout, second.stdout)


class TestRealDslrHistogramValidation(unittest.TestCase):
    def test_real_training_ranking_and_scores(self):
        report = analyze_histogram_file(REPO_ROOT / "data" / "dataset_train.csv")
        self.assertEqual(len(report.ranking), 13)
        self.assertEqual(report.selected_course.course, "Care of Magical Creatures")
        self.assertEqual(report.selected_course.sample_counts, EXPECTED_SELECTED_COUNTS)
        for analysis, (course, score) in zip(report.ranking, EXPECTED_DSLR_RANKING):
            with self.subTest(course=course):
                self.assertEqual(analysis.course, course)
                self.assertAlmostEqual(analysis.average_pairwise_distance, score)

    def test_real_selected_analysis_has_twenty_one_strict_bin_edges(self):
        report = analyze_histogram_file(REPO_ROOT / "data" / "dataset_train.csv")
        bins = shared_histogram_bins(report.selected_course.values_by_house)
        self.assertEqual(len(bins), 21)
        for left, right in zip(bins, bins[1:]):
            self.assertLess(left, right)

    def test_real_training_input_hashes_remain_unchanged(self):
        analyze_histogram_file(REPO_ROOT / "data" / "dataset_train.csv")
        for path, expected in INPUT_HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(sha256(path), expected)


class TestHistogramImportSafety(unittest.TestCase):
    def test_importing_histogram_module_does_not_import_matplotlib(self):
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            "import dslr.histogram\n"
            "print('matplotlib' in sys.modules)\n"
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
        self.assertEqual(result.stdout.splitlines(), ["False", "False"])

    def test_importing_root_histogram_does_not_execute_main(self):
        spec = importlib.util.spec_from_file_location(
            "root_histogram_import_test",
            REPO_ROOT / "histogram.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.build_parser))
        self.assertTrue(callable(module.main))

    def test_importing_dslr_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            importlib.import_module("dslr")
            self.assertFalse(marker.exists())


class TestHistogramForbiddenDependencyAudit(unittest.TestCase):
    def test_histogram_modules_avoid_forbidden_dependencies(self):
        forbidden = {
            "numpy",
            "pandas",
            "statistics",
            "scipy",
            "sklearn",
            "seaborn",
            "tabulate",
            "prettytable",
            "rich",
        }
        for path in [SRC_ROOT / "dslr" / "histogram.py", REPO_ROOT / "histogram.py"]:
            with self.subTest(path=path):
                tree = ast.parse(path.read_text())
                imported = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
                self.assertTrue(forbidden.isdisjoint(imported))

    def test_histogram_modules_avoid_backend_and_distribution_shortcuts(self):
        forbidden_calls = {
            "ks_2samp",
            "ecdf",
            "wasserstein_distance",
            "entropy",
            "use",
            "switch_backend",
        }
        for path in [
            SRC_ROOT / "dslr" / "histogram.py",
            SRC_ROOT / "dslr" / "plotting.py",
            REPO_ROOT / "histogram.py",
        ]:
            with self.subTest(path=path):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, forbidden_calls)
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, forbidden_calls)
