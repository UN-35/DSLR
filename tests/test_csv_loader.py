"""Tests for the shared standard-library CSV loader."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dslr import Dataset, load_csv  # noqa: E402
from dslr.errors import (  # noqa: E402
    DatasetFormatError,
    DatasetNotFoundError,
    MissingColumnError,
)


EXPECTED_DSLR_HEADERS = [
    "Index",
    "Hogwarts House",
    "First Name",
    "Last Name",
    "Birthday",
    "Best Hand",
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

EXPECTED_NUMERIC_COLUMNS = [
    "Index",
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


class TestBasicLoading(unittest.TestCase):
    def test_valid_mixed_csv_loads(self):
        dataset = load_csv(FIXTURES / "valid_mixed.csv")
        self.assertIsInstance(dataset, Dataset)
        self.assertEqual(dataset.row_count, 4)
        self.assertEqual(dataset.headers, ["Index", "Hogwarts House", "First Name", "Score", "Note"])
        self.assertEqual(dataset.rows[0]["First Name"], "Zoë")
        self.assertEqual(dataset.rows[2]["Score"], "1e3")

    def test_source_path_is_path(self):
        dataset = load_csv(str(FIXTURES / "valid_mixed.csv"))
        self.assertIsInstance(dataset.source_path, Path)
        self.assertEqual(dataset.source_path, FIXTURES / "valid_mixed.csv")

    def test_headers_and_rows_preserve_order(self):
        dataset = load_csv(FIXTURES / "valid_mixed.csv")
        self.assertEqual(list(dataset.rows[0].keys()), dataset.headers)
        self.assertEqual(dataset.get_column("First Name"), ["Zoë", "Ada", "Lin", "Mia"])

    def test_every_row_has_every_header(self):
        dataset = load_csv(FIXTURES / "valid_mixed.csv")
        for row in dataset.rows:
            self.assertEqual(list(row), dataset.headers)

    def test_non_missing_values_remain_strings(self):
        dataset = load_csv(FIXTURES / "valid_mixed.csv")
        self.assertIsInstance(dataset.rows[0]["Score"], str)
        self.assertEqual(dataset.rows[1]["Score"], "-2")


class TestCsvBehavior(unittest.TestCase):
    def test_quoted_commas_remain_inside_one_field(self):
        dataset = load_csv(FIXTURES / "quoted_commas.csv")
        self.assertEqual(dataset.rows[0]["Name"], "Doe, Jane")

    def test_escaped_csv_quoting_is_parsed(self):
        dataset = load_csv(FIXTURES / "quoted_commas.csv")
        self.assertEqual(dataset.rows[0]["Comment"], 'said "hello"')

    def test_utf8_text_loads(self):
        dataset = load_csv(FIXTURES / "valid_mixed.csv")
        self.assertEqual(dataset.rows[0]["First Name"], "Zoë")

    def test_final_newline_does_not_create_extra_row(self):
        dataset = load_csv(FIXTURES / "quoted_commas.csv")
        self.assertEqual(dataset.row_count, 2)


class TestMissingValues(unittest.TestCase):
    def test_supported_missing_tokens_become_none(self):
        dataset = load_csv(FIXTURES / "missing_values.csv")
        row = dataset.rows[0]
        for column in [
            "Empty",
            "Whitespace",
            "TokenNaN",
            "Tokennan",
            "TokenNULL",
            "Tokennull",
            "TokenNone",
        ]:
            self.assertIsNone(row[column])

    def test_unrelated_text_remains_unchanged(self):
        dataset = load_csv(FIXTURES / "missing_values.csv")
        self.assertEqual(dataset.rows[0]["Text"], "  Not missing  ")


class TestErrorBehavior(unittest.TestCase):
    def test_missing_path_raises_dataset_not_found(self):
        missing = FIXTURES / "does_not_exist.csv"
        with self.assertRaises(DatasetNotFoundError) as cm:
            load_csv(missing)
        self.assertIn(str(missing), str(cm.exception))

    def test_directory_path_raises_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError):
            load_csv(FIXTURES)

    def test_empty_file_raises_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError):
            load_csv(FIXTURES / "empty.csv")

    def test_duplicate_headers_raise_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError) as cm:
            load_csv(FIXTURES / "duplicate_headers.csv")
        self.assertIn("duplicate header", str(cm.exception))

    def test_empty_header_name_raises_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError) as cm:
            load_csv(FIXTURES / "empty_header.csv")
        self.assertIn("empty header", str(cm.exception))

    def test_short_row_raises_dataset_format_error(self):
        with tempfile.NamedTemporaryFile("w", newline="", suffix=".csv") as handle:
            handle.write("A,B,C\n1,2\n")
            handle.flush()
            with self.assertRaises(DatasetFormatError) as cm:
                load_csv(handle.name)
        self.assertIn("row 2", str(cm.exception))

    def test_long_row_raises_dataset_format_error(self):
        with tempfile.NamedTemporaryFile("w", newline="", suffix=".csv") as handle:
            handle.write("A,B,C\n1,2,3,4\n")
            handle.flush()
            with self.assertRaises(DatasetFormatError) as cm:
                load_csv(handle.name)
        self.assertIn("row 2", str(cm.exception))

    def test_malformed_csv_syntax_raises_dataset_format_error(self):
        with self.assertRaises(DatasetFormatError) as cm:
            load_csv(FIXTURES / "malformed_csv.csv")
        self.assertIn("malformed CSV", str(cm.exception))

    def test_raw_csv_error_is_not_exposed(self):
        try:
            load_csv(FIXTURES / "malformed_csv.csv")
        except Exception as exc:
            self.assertIsInstance(exc, DatasetFormatError)


class TestColumnHelpers(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "valid_mixed.csv")

    def test_require_column_accepts_existing_column(self):
        self.assertEqual(self.dataset.require_column("Score"), "Score")

    def test_require_column_rejects_missing_column(self):
        with self.assertRaises(MissingColumnError) as cm:
            self.dataset.require_column("Missing")
        self.assertIn("Missing", str(cm.exception))

    def test_get_column_preserves_row_order_and_none_values(self):
        dataset = load_csv(FIXTURES / "missing_values.csv")
        self.assertEqual(dataset.get_column("Empty"), [None])

    def test_changing_returned_column_list_does_not_mutate_dataset(self):
        values = self.dataset.get_column("First Name")
        values.reverse()
        self.assertEqual(self.dataset.get_column("First Name"), ["Zoë", "Ada", "Lin", "Mia"])

    def test_categorical_values_skips_missing_cells(self):
        dataset = load_csv(FIXTURES / "missing_values.csv")
        self.assertEqual(dataset.categorical_values("Text"), ["  Not missing  "])
        self.assertEqual(dataset.categorical_values("Empty"), [])

    def test_categorical_values_preserves_duplicates_and_ordering(self):
        self.assertEqual(self.dataset.categorical_values("Note"), ["ready", "ready", "repeat", "repeat"])

    def test_validate_schema_accepts_complete_requirements(self):
        self.dataset.validate_schema(["Index", "Score"])

    def test_validate_schema_reports_missing_requirements(self):
        with self.assertRaises(MissingColumnError) as cm:
            self.dataset.validate_schema(["Score", "Missing A", "Missing B"])
        message = str(cm.exception)
        self.assertIn("Missing A", message)
        self.assertIn("Missing B", message)


class TestNumericalExtraction(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "numeric_detection.csv")

    def test_numeric_values_parses_supported_float_forms(self):
        self.assertEqual(self.dataset.numeric_values("ValidInt"), [1.0, 2.0, 3.0])
        self.assertEqual(self.dataset.numeric_values("ValidDecimal"), [1.5, 2.5, 3.5])
        self.assertEqual(self.dataset.numeric_values("ValidNegative"), [-2.0, -3.0, -4.0])
        self.assertEqual(self.dataset.numeric_values("ValidScientific"), [1000.0, 2000.0, 3000.0])

    def test_numeric_values_skips_missing_values(self):
        self.assertEqual(self.dataset.numeric_values("AllMissing"), [])

    def test_malformed_text_raises_dataset_format_error(self):
        dataset = load_csv(FIXTURES / "malformed_numeric.csv")
        with self.assertRaises(DatasetFormatError) as cm:
            dataset.numeric_values("Score")
        self.assertIn("Score", str(cm.exception))
        self.assertIn("not-a-number", str(cm.exception))

    def test_nonfinite_values_raise_dataset_format_error(self):
        dataset = load_csv(FIXTURES / "nonfinite_numeric.csv")
        with self.assertRaises(DatasetFormatError) as cm:
            dataset.numeric_values("Score")
        self.assertIn("Score", str(cm.exception))
        self.assertIn("inf", str(cm.exception))


class TestNumericalDetection(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "numeric_detection.csv")

    def test_valid_numeric_columns_are_detected_in_source_order(self):
        self.assertEqual(
            self.dataset.detect_numeric_columns(),
            ["Index", "ValidInt", "ValidDecimal", "ValidNegative", "ValidScientific"],
        )

    def test_hogwarts_house_is_excluded_by_default(self):
        self.assertNotIn("Hogwarts House", self.dataset.detect_numeric_columns())

    def test_optional_exclusions_work(self):
        self.assertEqual(
            self.dataset.detect_numeric_columns(excluded=["Index", "ValidInt"]),
            ["ValidDecimal", "ValidNegative", "ValidScientific"],
        )

    def test_all_missing_malformed_and_nonfinite_columns_are_excluded(self):
        detected = self.dataset.detect_numeric_columns()
        self.assertNotIn("AllMissing", detected)
        self.assertNotIn("MixedText", detected)
        self.assertNotIn("NonFinite", detected)

    def test_index_is_not_automatically_excluded(self):
        self.assertEqual(self.dataset.detect_numeric_columns()[0], "Index")

    def test_categorical_columns_do_not_cause_detection_failure(self):
        self.assertIsInstance(self.dataset.detect_numeric_columns(), list)


class TestHeaderOnlyFile(unittest.TestCase):
    def test_header_only_loads_with_zero_rows(self):
        dataset = load_csv(FIXTURES / "header_only.csv")
        self.assertEqual(dataset.row_count, 0)
        self.assertEqual(dataset.headers, ["Index", "Name", "Score"])

    def test_header_only_get_column_returns_empty_list(self):
        dataset = load_csv(FIXTURES / "header_only.csv")
        self.assertEqual(dataset.get_column("Score"), [])

    def test_header_only_detects_no_numeric_columns(self):
        dataset = load_csv(FIXTURES / "header_only.csv")
        self.assertEqual(dataset.detect_numeric_columns(), [])


class TestImportSafety(unittest.TestCase):
    def test_importing_csv_loader_requires_no_numpy_or_matplotlib(self):
        forbidden_before = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        import dslr.csv_loader as csv_loader

        self.assertTrue(hasattr(csv_loader, "load_csv"))
        forbidden_after = {name for name in ("numpy", "matplotlib") if name in sys.modules}
        self.assertEqual(forbidden_before, forbidden_after)

    def test_importing_dslr_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            importlib.import_module("dslr")
            self.assertFalse(marker.exists())

    def test_importing_csv_loader_file_performs_no_io(self):
        before = set(FIXTURES.iterdir())
        spec = importlib.util.spec_from_file_location(
            "csv_loader_import_safety",
            SRC_ROOT / "dslr" / "csv_loader.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        sys.modules["csv_loader_import_safety"] = module
        spec.loader.exec_module(module)
        sys.modules.pop("csv_loader_import_safety", None)
        self.assertEqual(before, set(FIXTURES.iterdir()))


class TestRealDslrDatasets(unittest.TestCase):
    def test_real_train_dataset_loads_read_only(self):
        path = REPO_ROOT / "data" / "dataset_train.csv"
        before = sha256(path)
        dataset = load_csv(path)
        after = sha256(path)
        self.assertEqual(before, after)
        self.assertEqual(before, INPUT_HASHES[path])
        self.assertEqual(dataset.row_count, 1600)
        self.assertEqual(len(dataset.headers), 19)
        self.assertEqual(dataset.headers, EXPECTED_DSLR_HEADERS)

    def test_real_test_dataset_loads_read_only(self):
        path = REPO_ROOT / "data" / "dataset_test.csv"
        before = sha256(path)
        dataset = load_csv(path)
        after = sha256(path)
        self.assertEqual(before, after)
        self.assertEqual(before, INPUT_HASHES[path])
        self.assertEqual(dataset.row_count, 400)
        self.assertEqual(len(dataset.headers), 19)
        self.assertEqual(dataset.headers, EXPECTED_DSLR_HEADERS)

    def test_real_train_and_test_targets(self):
        train = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        test = load_csv(REPO_ROOT / "data" / "dataset_test.csv")
        self.assertEqual(len(train.categorical_values("Hogwarts House")), 1600)
        self.assertEqual(test.get_column("Hogwarts House"), [None] * 400)

    def test_real_datasets_detect_expected_numeric_columns(self):
        train = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        test = load_csv(REPO_ROOT / "data" / "dataset_test.csv")
        self.assertEqual(train.detect_numeric_columns(), EXPECTED_NUMERIC_COLUMNS)
        self.assertEqual(test.detect_numeric_columns(), EXPECTED_NUMERIC_COLUMNS)
        self.assertEqual(len(train.detect_numeric_columns()), 14)
        self.assertEqual(len(test.detect_numeric_columns()), 14)
        self.assertNotIn("Hogwarts House", train.detect_numeric_columns())

    def test_real_index_values_are_numeric_and_ordered(self):
        train = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        test = load_csv(REPO_ROOT / "data" / "dataset_test.csv")
        train_index = train.numeric_values("Index")
        test_index = test.numeric_values("Index")
        self.assertEqual(train_index[0], 0.0)
        self.assertEqual(train_index[-1], 1599.0)
        self.assertEqual(test_index[0], 0.0)
        self.assertEqual(test_index[-1], 399.0)


class TestForbiddenDependencyChecks(unittest.TestCase):
    def test_csv_loader_does_not_import_forbidden_dependencies(self):
        forbidden = {"numpy", "pandas", "matplotlib", "seaborn", "sklearn", "scipy", "statistics"}
        tree = ast.parse((SRC_ROOT / "dslr" / "csv_loader.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(forbidden.isdisjoint(imported))
