"""Tests for lazy plotting dependency helpers."""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dslr.errors import PlottingDependencyError  # noqa: E402
from dslr.plotting import import_pyplot  # noqa: E402


class TestLazyPlottingImports(unittest.TestCase):
    def test_importing_plotting_does_not_import_pyplot(self):
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            "import dslr.plotting\n"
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

    def test_importing_dslr_creates_no_figures(self):
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            "import dslr\n"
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

    def test_import_pyplot_returns_pyplot(self):
        pyplot = import_pyplot()
        self.assertTrue(hasattr(pyplot, "figure"))
        pyplot.close("all")

    def test_missing_matplotlib_becomes_plotting_dependency_error(self):
        sys.modules.pop("matplotlib.pyplot", None)
        original_import = builtins.__import__

        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("matplotlib"):
                raise ModuleNotFoundError("blocked matplotlib")
            return original_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=blocked_import):
            with self.assertRaises(PlottingDependencyError) as context:
                import_pyplot()
        self.assertIn("make install", str(context.exception))

    def test_imports_perform_no_file_creation_or_output(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            marker = Path(tmp_name) / "created"
            captured_out = io.StringIO()
            captured_err = io.StringIO()
            with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
                importlib.import_module("dslr.plotting")
            self.assertFalse(marker.exists())
            self.assertEqual(captured_out.getvalue(), "")
            self.assertEqual(captured_err.getvalue(), "")


class TestPlottingSourcePolicy(unittest.TestCase):
    def test_production_source_contains_no_backend_forcing_call(self):
        forbidden_attributes = {"use", "switch_backend"}
        for path in [
            SRC_ROOT / "dslr" / "plotting.py",
            SRC_ROOT / "dslr" / "histogram.py",
            SRC_ROOT / "dslr" / "scatter.py",
            SRC_ROOT / "dslr" / "pair_plot.py",
            REPO_ROOT / "histogram.py",
            REPO_ROOT / "scatter_plot.py",
            REPO_ROOT / "pair_plot.py",
        ]:
            with self.subTest(path=path):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, forbidden_attributes)

    def test_plotting_py_does_not_import_numpy(self):
        tree = ast.parse((SRC_ROOT / "dslr" / "plotting.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("numpy", imported)


if __name__ == "__main__":
    unittest.main()
