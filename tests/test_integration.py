"""End-to-end integration and regression tests for mandatory DSLR workflows."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VALID_HOUSES = {"Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"}
EXPECTED_FEATURES = (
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
)


def run_command(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(PYTHON), *args],
        cwd=cwd or REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def read_prediction_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


class TestMandatoryIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_context = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmp_context.name)
        cls.model_path = cls.tmp / "weights.json"
        result = run_command(
            "logreg_train.py",
            "data/dataset_train.csv",
            "--output",
            str(cls.model_path),
        )
        if result.returncode != 0:
            raise AssertionError(result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_context.cleanup()

    def test_all_six_help_commands_exit_zero(self):
        for script in (
            "describe.py",
            "histogram.py",
            "scatter_plot.py",
            "pair_plot.py",
            "logreg_train.py",
            "logreg_predict.py",
        ):
            with self.subTest(script=script):
                result = run_command(script, "--help")
                self.assertEqual(result.returncode, 0)
                self.assertIn("usage:", result.stdout)
                self.assertNotIn("Traceback", result.stderr)

    def test_full_train_model_predict_flow_and_determinism(self):
        first_output = self.tmp / "houses.csv"
        second_output = self.tmp / "houses_second.csv"
        first = run_command(
            "logreg_predict.py",
            "data/dataset_test.csv",
            str(self.model_path),
            "--output",
            str(first_output),
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stderr, "")
        second = run_command(
            "logreg_predict.py",
            "data/dataset_test.csv",
            str(self.model_path),
            "--output",
            str(second_output),
        )
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first_output.read_bytes(), second_output.read_bytes())

        rows = read_prediction_csv(first_output)
        self.assertEqual(rows[0], ["Index", "Hogwarts House"])
        self.assertEqual(len(rows) - 1, 400)
        self.assertEqual([row[0] for row in rows[1:]], [str(index) for index in range(400)])
        for _, house in rows[1:]:
            self.assertIn(house, VALID_HOUSES)

    def test_model_reloads_successfully(self):
        probe = subprocess.run(
            [
                str(PYTHON),
                "-c",
                "from dslr import load_model; load_model(r'%s'); print('loaded')" % self.model_path,
            ],
            cwd=REPO_ROOT,
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), "loaded")

    def test_corrupted_model_errors_without_partial_output(self):
        bad_model = self.tmp / "corrupt.json"
        bad_model.write_text("{bad-json", encoding="utf-8")
        output = self.tmp / "bad_houses.csv"
        result = run_command(
            "logreg_predict.py",
            "data/dataset_test.csv",
            str(bad_model),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("logreg_predict.py: error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(output.exists())

    def test_missing_required_feature_errors_without_partial_output(self):
        missing_feature = self.tmp / "missing_feature.csv"
        with missing_feature.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["Index", "Hogwarts House", "Astronomy"])
            writer.writerow(["0", "", "10"])
        output = self.tmp / "missing_feature_houses.csv"
        result = run_command(
            "logreg_predict.py",
            str(missing_feature),
            str(self.model_path),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("missing required columns", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(output.exists())

    def test_reordered_and_extra_test_columns_are_accepted(self):
        source = REPO_ROOT / "data" / "dataset_test.csv"
        reordered = self.tmp / "reordered_extra.csv"
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        headers = ["Extra", *reversed(reader.fieldnames or [])]
        with reordered.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({"Extra": "ignored"} | row)
        output = self.tmp / "reordered_houses.csv"
        result = run_command(
            "logreg_predict.py",
            str(reordered),
            str(self.model_path),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(read_prediction_csv(output)) - 1, 400)

    def test_invalid_output_path_errors_without_traceback(self):
        result = run_command(
            "logreg_predict.py",
            "data/dataset_test.csv",
            str(self.model_path),
            "--output",
            str(self.tmp / "missing" / "houses.csv"),
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("logreg_predict.py: error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_no_generated_outputs_inside_repo(self):
        self.assertFalse((REPO_ROOT / "weights.json").exists())
        self.assertFalse((REPO_ROOT / "houses.csv").exists())


if __name__ == "__main__":
    unittest.main()
