#!/usr/bin/env python3
"""Generate optional DSLR training diagnostic plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dslr import DSLRError  # noqa: E402


def build_parser():
    """Build the diagnostics command parser."""
    parser = argparse.ArgumentParser(
        prog="training_diagnostics.py",
        description="Generate optional DSLR training diagnostics.",
    )
    parser.add_argument("dataset", metavar="DATASET", help="Path to dataset_train.csv.")
    parser.add_argument(
        "--output-dir",
        required=True,
        metavar="PATH",
        help="Directory where diagnostic PNG files will be written.",
    )
    return parser


def main(argv=None):
    """Run diagnostics and render plots."""
    args = build_parser().parse_args(argv)
    from dslr import (
        create_training_diagnostics,
        format_diagnostics_report,
    )

    try:
        diagnostics, paths = create_training_diagnostics(args.dataset, args.output_dir)
    except DSLRError as exc:
        print(f"training_diagnostics.py: error: {exc}", file=sys.stderr)
        return 1
    print(format_diagnostics_report(diagnostics, paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
