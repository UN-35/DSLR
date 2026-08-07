#!/usr/bin/env python3
"""AST-based prohibited API audit for DSLR production code."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

PRODUCTION_PATHS = (
    "describe.py",
    "histogram.py",
    "scatter_plot.py",
    "pair_plot.py",
    "logreg_train.py",
    "logreg_predict.py",
    "src/__init__.py",
    "src/dslr",
)

FORBIDDEN_IMPORT_ROOTS = {
    "pandas",
    "sklearn",
    "scipy",
    "seaborn",
    "statistics",
    "statsmodels",
    "tensorflow",
    "torch",
    "jax",
    "xgboost",
    "lightgbm",
}

FORBIDDEN_CALL_NAMES = {
    "LogisticRegression",
    "OneVsRestClassifier",
    "SGDClassifier",
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "expit",
    "minimize",
    "least_squares",
    "curve_fit",
    "pearsonr",
    "spearmanr",
    "kendalltau",
    "linregress",
    "corrcoef",
    "correlate",
    "cov",
    "covariance",
    "polyfit",
    "poly1d",
    "pairplot",
    "scatter_matrix",
    "regplot",
    "lmplot",
    "fit_predict",
    "predict_proba",
    "binary_crossentropy",
    "GradientTape",
    "autograd",
    "backward",
}

FORBIDDEN_NUMPY_STATISTICS = {
    "mean",
    "std",
    "min",
    "max",
    "percentile",
    "quantile",
    "nanmean",
    "nanstd",
    "nanmin",
    "nanmax",
    "average",
}

FORBIDDEN_STATISTICS_MODULE_CALLS = {
    "count",
    "mean",
    "stdev",
    "pstdev",
    "variance",
    "pvariance",
    "median",
    "quantile",
    "quantiles",
}

BACKEND_CALLS = {"use", "switch_backend"}
DEBUG_PRINT_ALLOWED = {
    "describe.py",
    "histogram.py",
    "scatter_plot.py",
    "pair_plot.py",
    "logreg_train.py",
    "logreg_predict.py",
    "src/dslr/cli.py",
}


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    message: str


def production_files() -> tuple[Path, ...]:
    """Return production Python files audited by this script."""
    files: list[Path] = []
    for entry in PRODUCTION_PATHS:
        path = REPO_ROOT / entry
        if path.is_file() and path.suffix == ".py":
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.py")))
    return tuple(sorted(set(files)))


def audit_file(path: Path) -> list[Violation]:
    """Return AST audit violations for one file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    relative = path.relative_to(REPO_ROOT).as_posix()
    aliases: dict[str, str] = {}
    violations: list[Violation] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                aliases[alias.asname or root] = alias.name
                if root == "numpy" and relative != "src/dslr/logistic_regression.py":
                    violations.append(_violation(path, node, "NumPy is only allowed in logistic_regression.py"))
                elif root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(_violation(path, node, f"forbidden import {alias.name!r}"))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if root == "numpy" and relative != "src/dslr/logistic_regression.py":
                violations.append(_violation(path, node, "NumPy is only allowed in logistic_regression.py"))
            elif root in FORBIDDEN_IMPORT_ROOTS:
                violations.append(_violation(path, node, f"forbidden import from {module!r}"))
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{module}.{alias.name}" if module else alias.name
        elif isinstance(node, ast.Call):
            violations.extend(_audit_call(path, relative, aliases, node))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            violations.extend(_audit_string_constant(path, node, node.value))
    return violations


def _audit_call(
    path: Path,
    relative: str,
    aliases: dict[str, str],
    node: ast.Call,
) -> list[Violation]:
    violations: list[Violation] = []
    call_name = _call_name(node.func)
    owner_name = _call_owner(node.func)
    resolved_owner = aliases.get(owner_name or "", owner_name or "")

    if call_name == "print" and relative not in DEBUG_PRINT_ALLOWED:
        violations.append(_violation(path, node, "unexpected production print call"))

    if call_name in FORBIDDEN_CALL_NAMES:
        if not _is_project_owned_allowed_call(call_name, resolved_owner):
            violations.append(_violation(path, node, f"forbidden shortcut call {call_name!r}"))

    if call_name and call_name.startswith("fmin"):
        violations.append(_violation(path, node, f"forbidden optimizer call {call_name!r}"))

    if call_name == "step" and owner_name == "optimizer":
        violations.append(_violation(path, node, "forbidden optimizer.step call"))

    if call_name in BACKEND_CALLS and _is_matplotlib_owner(resolved_owner):
        violations.append(_violation(path, node, f"production backend forcing call {call_name!r}"))

    if relative == "src/dslr/statistics.py" and call_name in FORBIDDEN_STATISTICS_MODULE_CALLS:
        violations.append(_violation(path, node, f"forbidden statistics helper {call_name!r}"))

    if call_name in FORBIDDEN_NUMPY_STATISTICS and _is_numpy_owner(resolved_owner):
        if relative == "src/dslr/statistics.py":
            violations.append(_violation(path, node, f"forbidden NumPy statistic {call_name!r}"))
        elif relative != "src/dslr/logistic_regression.py":
            violations.append(_violation(path, node, f"forbidden NumPy statistic {call_name!r} outside logistic math"))

    return violations


def _audit_string_constant(path: Path, node: ast.Constant, value: str) -> list[Violation]:
    violations: list[Violation] = []
    lowered = value.lower()
    if "dataset_truth" in lowered:
        violations.append(_violation(path, node, "dataset_truth access is forbidden"))
    if "/home/" in value or "/users/" in lowered:
        violations.append(_violation(path, node, "absolute local path string is forbidden"))
    return violations


def _is_project_owned_allowed_call(call_name: str, owner: str) -> bool:
    if owner.startswith("dslr."):
        return True
    return call_name in {
        "predict_binary_probabilities",
        "train_binary_logistic_regression",
        "predict_house_labels",
        "predict_class_probabilities",
        "fit_preprocessor",
        "transform_dataset",
        "selected_model_features",
    }


def _is_numpy_owner(owner: str) -> bool:
    return owner in {"np", "numpy"} or owner.startswith("numpy")


def _is_matplotlib_owner(owner: str) -> bool:
    return owner in {"matplotlib", "plt", "pyplot"} or owner.startswith("matplotlib")


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _call_owner(func: ast.expr) -> str | None:
    if isinstance(func, ast.Attribute):
        return _qualified_name(func.value)
    return None


def _qualified_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _qualified_name(node.value)
        if base is None:
            return node.attr
        return f"{base}.{node.attr}"
    return None


def _violation(path: Path, node: ast.AST, message: str) -> Violation:
    return Violation(path=path, line=getattr(node, "lineno", 0), message=message)


def main() -> int:
    files = production_files()
    violations: list[Violation] = []
    for path in files:
        violations.extend(audit_file(path))
    if violations:
        for violation in violations:
            relative = violation.path.relative_to(REPO_ROOT)
            print(f"{relative}:{violation.line}: {violation.message}", file=sys.stderr)
        print(f"FORBIDDEN API AUDIT FAILED: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    print(f"FORBIDDEN API AUDIT PASSED: scanned {len(files)} production Python files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
