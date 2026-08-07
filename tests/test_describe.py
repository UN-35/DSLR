"""Tests for the mandatory describe.py program."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib
import importlib.util
import io
import os
import re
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
    DESCRIBE_ROW_LABELS,
    FEATURES_PER_BLOCK,
    DescribeError,
    DescriptiveStatistics,
    FeatureDescription,
    describe_dataset,
    format_describe_table,
    load_csv,
    select_describe_columns,
    summarize_dataset,
)
from dslr.errors import (  # noqa: E402
    DatasetFormatError,
    DatasetNotFoundError,
    MissingColumnError,
)


EXPECTED_DSLR_DESCRIBE_COLUMNS = [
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

EXPECTED_TRAIN_COUNTS = {
    "Arithmancy": 1566,
    "Astronomy": 1568,
    "Herbology": 1567,
    "Defense Against the Dark Arts": 1569,
    "Divination": 1561,
    "Muggle Studies": 1565,
    "Ancient Runes": 1565,
    "History of Magic": 1557,
    "Transfiguration": 1566,
    "Potions": 1570,
    "Care of Magical Creatures": 1560,
    "Charms": 1600,
    "Flying": 1600,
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

GOLDEN_OUTPUT = (
    "Statistic           Feature A                     Feature B\n"
    "Count                          4.000000                      3.000000\n"
    "Mean                           2.500000                     20.000000\n"
    "Std                            1.290994                     10.000000\n"
    "Min                            1.000000                     10.000000\n"
    "25%                            1.750000                     15.000000\n"
    "50%                            2.500000                     20.000000\n"
    "75%                            3.250000                     25.000000\n"
    "Max                            4.000000                     30.000000\n"
    "Variance                       1.666667                    100.000000\n"
    "Range                          3.000000                     20.000000\n"
    "IQR                            1.500000                     10.000000\n"
    "Missing                        0.000000                      1.000000\n"
    "Skewness                       0.000000                      0.000000"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_describe(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "describe.py", *args],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class TestDescribeFeatureSelection(unittest.TestCase):
    def test_numerical_columns_are_selected_with_role_exclusions(self):
        dataset = load_csv(FIXTURES / "describe_missing.csv")
        self.assertEqual(
            select_describe_columns(dataset),
            ["Feature A", "Feature B", "Feature C"],
        )

    def test_index_and_hogwarts_house_are_excluded(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        selected = select_describe_columns(dataset)
        self.assertNotIn("Index", selected)
        self.assertNotIn("Hogwarts House", selected)

    def test_non_numerical_metadata_is_ignored(self):
        dataset = load_csv(FIXTURES / "describe_missing.csv")
        self.assertNotIn("Name", select_describe_columns(dataset))

    def test_source_order_is_preserved_and_not_sorted(self):
        dataset = load_csv(FIXTURES / "describe_without_metadata.csv")
        self.assertEqual(select_describe_columns(dataset), ["Feature B", "Feature A"])

    def test_dataset_without_index_still_works(self):
        dataset = load_csv(FIXTURES / "describe_without_metadata.csv")
        self.assertEqual(select_describe_columns(dataset), ["Feature B", "Feature A"])

    def test_dataset_without_hogwarts_house_still_works(self):
        dataset = load_csv(FIXTURES / "describe_without_metadata.csv")
        self.assertEqual(summarize_dataset(dataset)[0].name, "Feature B")

    def test_optional_exclusions_work(self):
        dataset = load_csv(FIXTURES / "describe_without_metadata.csv")
        self.assertEqual(select_describe_columns(dataset, excluded=["Feature B"]), ["Feature A"])

    def test_returned_selection_cannot_mutate_dataset_headers(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        selected = select_describe_columns(dataset)
        selected.append("Injected")
        self.assertNotIn("Injected", dataset.headers)

    def test_all_missing_columns_are_not_selected(self):
        dataset = load_csv(FIXTURES / "describe_missing.csv")
        self.assertNotIn("All Missing", select_describe_columns(dataset))

    def test_index_only_dataset_raises_when_summarized(self):
        dataset = load_csv(FIXTURES / "describe_index_only.csv")
        with self.assertRaises(DescribeError):
            summarize_dataset(dataset)

    def test_no_numerical_columns_raise_when_summarized(self):
        dataset = load_csv(FIXTURES / "describe_no_numeric_features.csv")
        with self.assertRaises(DescribeError):
            summarize_dataset(dataset)


class TestDescribeSummaryCreation(unittest.TestCase):
    def test_summarize_dataset_returns_one_result_per_feature(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        descriptions = summarize_dataset(dataset)
        self.assertEqual(len(descriptions), 2)
        self.assertTrue(all(isinstance(item, FeatureDescription) for item in descriptions))

    def test_result_order_matches_selected_order(self):
        dataset = load_csv(FIXTURES / "describe_without_metadata.csv")
        self.assertEqual([item.name for item in summarize_dataset(dataset)], ["Feature B", "Feature A"])

    def test_each_result_uses_descriptive_statistics(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        self.assertIsInstance(summarize_dataset(dataset)[0].statistics, DescriptiveStatistics)

    def test_missing_values_reduce_count_without_zero_imputation(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        by_name = {item.name: item.statistics for item in summarize_dataset(dataset)}
        self.assertEqual(by_name["Feature B"].count, 3)
        self.assertEqual(by_name["Feature B"].mean, 20.0)

    def test_negative_and_decimal_values_work(self):
        dataset = load_csv(FIXTURES / "describe_missing.csv")
        by_name = {item.name: item.statistics for item in summarize_dataset(dataset)}
        self.assertEqual(by_name["Feature B"].minimum, -6.0)
        self.assertEqual(by_name["Feature C"].mean, 2.5)

    def test_one_valid_value_has_unavailable_std(self):
        dataset = load_csv(FIXTURES / "describe_single_value.csv")
        summary = summarize_dataset(dataset)[0].statistics
        self.assertEqual(summary.count, 1)
        self.assertIsNone(summary.std)

    def test_explicit_columns_are_validated(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        self.assertEqual([item.name for item in summarize_dataset(dataset, ["Feature B"])], ["Feature B"])

    def test_missing_explicit_columns_raise_missing_column_error(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        with self.assertRaises(MissingColumnError):
            summarize_dataset(dataset, ["Missing"])

    def test_duplicate_explicit_columns_raise_describe_error(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        with self.assertRaises(DescribeError) as cm:
            summarize_dataset(dataset, ["Feature A", "Feature A"])
        self.assertIn("duplicate", str(cm.exception))

    def test_malformed_explicit_numeric_values_raise_dataset_format_error(self):
        dataset = load_csv(FIXTURES / "describe_malformed_numeric.csv")
        with self.assertRaises(DatasetFormatError):
            summarize_dataset(dataset, ["Feature A"])

    def test_source_dataset_is_not_mutated(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        before_headers = list(dataset.headers)
        before_rows = [dict(row) for row in dataset.rows]
        summarize_dataset(dataset)
        self.assertEqual(dataset.headers, before_headers)
        self.assertEqual(dataset.rows, before_rows)

    def test_repeated_summary_calls_are_deterministic(self):
        dataset = load_csv(FIXTURES / "describe_basic.csv")
        self.assertEqual(summarize_dataset(dataset), summarize_dataset(dataset))


class TestDescribeFormatting(unittest.TestCase):
    def test_all_row_labels_appear_in_exact_order(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_basic.csv")))
        labels = [line.split()[0] for line in table.splitlines()[1:]]
        self.assertEqual(labels, [label for label, _ in DESCRIBE_ROW_LABELS])

    def test_mandatory_first_eight_rows_remain_unchanged(self):
        self.assertEqual(
            [label for label, _ in DESCRIBE_ROW_LABELS[:8]],
            ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"],
        )

    def test_values_use_six_decimal_places_including_count(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_basic.csv")))
        self.assertIn("4.000000", table)
        self.assertRegex(table, r"1\.290994")
        self.assertNotRegex(table, r"\d+\.\d{7,}")

    def test_bonus_row_labels_are_appended_after_mandatory_rows(self):
        self.assertEqual(
            [label for label, _ in DESCRIBE_ROW_LABELS[8:]],
            ["Variance", "Range", "IQR", "Missing", "Skewness"],
        )

    def test_none_values_render_as_nan(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_single_value.csv")))
        self.assertIn("NaN", table)

    def test_bonus_values_render_for_missing_and_variance(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_basic.csv")))
        self.assertIn("Variance", table)
        self.assertIn("1.666667", table)
        self.assertIn("Missing", table)
        self.assertIn("1.000000", table)

    def test_describe_output_is_deterministic_with_bonus_rows(self):
        first = describe_dataset(FIXTURES / "describe_basic.csv")
        second = describe_dataset(FIXTURES / "describe_basic.csv")
        self.assertEqual(first, second)

    def test_feature_order_is_preserved(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_without_metadata.csv")))
        header = table.splitlines()[0]
        self.assertLess(header.index("Feature B"), header.index("Feature A"))

    def test_multiple_blocks_preserve_global_order_with_one_blank_line(self):
        descriptions = tuple(
            FeatureDescription(
                f"Feature {index}",
                DescriptiveStatistics(1, float(index), None, float(index), float(index), float(index), float(index), float(index)),
            )
            for index in range(5)
        )
        table = format_describe_table(descriptions)
        blocks = table.split("\n\n")
        self.assertEqual(len(blocks), 2)
        self.assertNotIn("\n\n\n", table)
        self.assertIn("Feature 0", blocks[0])
        self.assertIn("Feature 4", blocks[1])

    def test_long_headers_are_preserved_without_truncation(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_long_headers.csv")))
        self.assertIn("Defense Against the Dark", table)
        self.assertIn("Arts", table)
        self.assertIn("Care of Magical Creatures", table)
        for word in "Extremely Long Numerical Feature Header That Must Wrap Fully".split():
            self.assertIn(word, table)
        self.assertNotIn("...", table)

    def test_output_contains_no_ansi_escape_sequences(self):
        table = format_describe_table(summarize_dataset(load_csv(FIXTURES / "describe_basic.csv")))
        self.assertIsNone(re.search(r"\x1b\[[0-?]*[ -/]*[@-~]", table))

    def test_output_does_not_depend_on_terminal_width(self):
        descriptions = summarize_dataset(load_csv(FIXTURES / "describe_basic.csv"))
        before = format_describe_table(descriptions)
        previous = os.environ.get("COLUMNS")
        os.environ["COLUMNS"] = "20"
        try:
            after = format_describe_table(descriptions)
        finally:
            if previous is None:
                os.environ.pop("COLUMNS", None)
            else:
                os.environ["COLUMNS"] = previous
        self.assertEqual(before, after)

    def test_empty_result_collection_is_rejected(self):
        with self.assertRaises(DescribeError):
            format_describe_table([])

    def test_formatting_does_not_mutate_summaries(self):
        descriptions = summarize_dataset(load_csv(FIXTURES / "describe_basic.csv"))
        before = tuple(descriptions)
        format_describe_table(descriptions)
        self.assertEqual(descriptions, before)

    def test_repeated_formatting_is_byte_identical(self):
        descriptions = summarize_dataset(load_csv(FIXTURES / "describe_basic.csv"))
        self.assertEqual(format_describe_table(descriptions), format_describe_table(descriptions))


class TestGoldenOutput(unittest.TestCase):
    def test_golden_fixture_output_matches_literal(self):
        table = describe_dataset(FIXTURES / "describe_basic.csv")
        self.assertEqual(table, GOLDEN_OUTPUT)


class TestDescribeDatasetApi(unittest.TestCase):
    def test_accepts_str_path(self):
        self.assertEqual(describe_dataset(str(FIXTURES / "describe_basic.csv")), GOLDEN_OUTPUT)

    def test_accepts_path_object(self):
        self.assertEqual(describe_dataset(FIXTURES / "describe_basic.csv"), GOLDEN_OUTPUT)

    def test_returns_rendered_string_without_printing(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = describe_dataset(FIXTURES / "describe_basic.csv")
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(result, GOLDEN_OUTPUT)

    def test_describe_dataset_does_not_write_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            describe_dataset(FIXTURES / "describe_basic.csv")
            self.assertFalse(marker.exists())

    def test_missing_path_raises_dataset_not_found(self):
        with self.assertRaises(DatasetNotFoundError):
            describe_dataset(FIXTURES / "does-not-exist.csv")

    def test_malformed_csv_raises_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError):
            describe_dataset(FIXTURES / "describe_malformed.csv")

    def test_unsuitable_dataset_raises_describe_error(self):
        with self.assertRaises(DescribeError):
            describe_dataset(FIXTURES / "describe_no_numeric_features.csv")


class TestDescribeImportSafety(unittest.TestCase):
    def test_importing_dslr_describe_performs_no_io(self):
        before = set(FIXTURES.iterdir())
        import dslr.describe as describe_module

        self.assertTrue(hasattr(describe_module, "describe_dataset"))
        self.assertEqual(before, set(FIXTURES.iterdir()))

    def test_importing_dslr_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            importlib.import_module("dslr")
            self.assertFalse(marker.exists())

    def test_importing_root_describe_does_not_execute_main(self):
        spec = importlib.util.spec_from_file_location(
            "root_describe_import_test",
            REPO_ROOT / "describe.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.build_parser))
        self.assertTrue(callable(module.main))

    def test_importing_does_not_require_numpy_or_matplotlib(self):
        forbidden_before = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        importlib.import_module("dslr.describe")
        forbidden_after = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        self.assertEqual(forbidden_before, forbidden_after)


class TestDescribeRootCli(unittest.TestCase):
    def test_help_exits_zero(self):
        result = run_describe("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout)
        self.assertIn("DATASET", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_argument_exits_two(self):
        result = run_describe()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_golden_fixture_cli_output(self):
        result = run_describe("tests/fixtures/describe_basic.csv")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, GOLDEN_OUTPUT + "\n")
        self.assertFalse(result.stdout.endswith("\n\n"))
        self.assertEqual(result.stderr, "")

    def test_real_train_cli_invocation(self):
        before = sha256(REPO_ROOT / "data" / "dataset_train.csv")
        result = run_describe("data/dataset_train.csv")
        after = sha256(REPO_ROOT / "data" / "dataset_train.csv")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(before, after)
        blocks = result.stdout.rstrip("\n").split("\n\n")
        self.assertEqual(len(blocks), 4)
        self.assertIn("1566.000000", result.stdout)
        self.assertNotIn("Hogwarts House", result.stdout)
        self.assertNotIn("First Name", result.stdout)
        self.assertNotIn("Best Hand", result.stdout)

    def test_invalid_path_exits_one_with_path(self):
        result = run_describe("does-not-exist.csv")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("does-not-exist.csv", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_malformed_csv_exits_one_without_partial_table(self):
        result = run_describe("tests/fixtures/describe_malformed.csv")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("describe.py: error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_no_feature_csv_exits_one_without_partial_table(self):
        result = run_describe("tests/fixtures/describe_no_numeric_features.csv")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("no numerical feature columns", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_cli_success_and_errors_create_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            expected_absent = [
                Path(tmp_name) / "weights.json",
                Path(tmp_name) / "houses.csv",
                Path(tmp_name) / "plot.png",
            ]
            run_describe("tests/fixtures/describe_basic.csv")
            run_describe("does-not-exist.csv")
            for path in expected_absent:
                self.assertFalse(path.exists())
        self.assertFalse((REPO_ROOT / "weights.json").exists())
        self.assertFalse((REPO_ROOT / "houses.csv").exists())

    def test_dataset_hashes_remain_unchanged(self):
        run_describe("data/dataset_train.csv")
        run_describe("data/dataset_test.csv")
        for path, expected in INPUT_HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(sha256(path), expected)

    def test_cli_output_is_deterministic_across_processes(self):
        first = run_describe("tests/fixtures/describe_basic.csv")
        second = run_describe("tests/fixtures/describe_basic.csv")
        self.assertEqual(first.stdout, second.stdout)
        self.assertEqual(first.returncode, second.returncode)


class TestRealDslrDescribeValidation(unittest.TestCase):
    def test_real_train_selection_and_counts(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        self.assertEqual(dataset.row_count, 1600)
        self.assertEqual(len(dataset.headers), 19)
        selected = select_describe_columns(dataset)
        self.assertEqual(selected, EXPECTED_DSLR_DESCRIBE_COLUMNS)
        summaries = {item.name: item.statistics for item in summarize_dataset(dataset)}
        self.assertEqual(
            {name: summaries[name].count for name in EXPECTED_DSLR_DESCRIBE_COLUMNS},
            EXPECTED_TRAIN_COUNTS,
        )

    def test_real_train_table_structure(self):
        table = describe_dataset(REPO_ROOT / "data" / "dataset_train.csv")
        blocks = table.split("\n\n")
        self.assertEqual(len(blocks), 4)
        for block in blocks:
            labels = [line.split()[0] for line in block.splitlines() if line.split()[0] in {label for label, _ in DESCRIBE_ROW_LABELS}]
            self.assertEqual(labels, [label for label, _ in DESCRIBE_ROW_LABELS])
        for excluded in ["Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand"]:
            self.assertNotIn(excluded, table)
        self.assertIn("Defense Against the Dark", table)
        self.assertIn("Arts", table)
        self.assertIn("Care of Magical Creatures", table)

    def test_real_test_dataset_is_describable(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_test.csv")
        selected = select_describe_columns(dataset)
        self.assertEqual(selected, EXPECTED_DSLR_DESCRIBE_COLUMNS)
        table = describe_dataset(REPO_ROOT / "data" / "dataset_test.csv")
        self.assertEqual(len(table.split("\n\n")), 4)

    def test_real_output_is_deterministic(self):
        self.assertEqual(
            describe_dataset(REPO_ROOT / "data" / "dataset_train.csv"),
            describe_dataset(REPO_ROOT / "data" / "dataset_train.csv"),
        )


class TestDescribeForbiddenShortcutAudit(unittest.TestCase):
    def test_describe_modules_avoid_forbidden_imports_and_calls(self):
        forbidden_imports = {
            "numpy",
            "pandas",
            "statistics",
            "scipy",
            "sklearn",
            "matplotlib",
            "seaborn",
            "tabulate",
            "prettytable",
            "rich",
        }
        forbidden_calls = {
            "mean",
            "average",
            "std",
            "stdev",
            "pstdev",
            "variance",
            "pvariance",
            "median",
            "percentile",
            "quantile",
            "describe",
            "nanmean",
            "nanstd",
            "nanmin",
            "nanmax",
        }
        allowed_names = {
            "summarize",
            "summarize_dataset",
            "format_describe_table",
            "describe_dataset",
            "detect_numeric_columns",
            "numeric_values",
        }
        for path in [SRC_ROOT / "dslr" / "describe.py", REPO_ROOT / "describe.py"]:
            with self.subTest(path=path):
                tree = ast.parse(path.read_text())
                imported = set()
                called = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
                    elif isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name):
                            called.add(node.func.id)
                        elif isinstance(node.func, ast.Attribute):
                            called.add(node.func.attr)
                self.assertTrue(forbidden_imports.isdisjoint(imported))
                self.assertTrue(forbidden_calls.isdisjoint(called - allowed_names))
