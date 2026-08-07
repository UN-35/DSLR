"""CLI entry point for the DSLR scatter plot program."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dslr import DSLRError, cli, create_scatter


def build_parser():
    """Build the scatter plot command parser."""
    parser = cli.create_parser(
        "scatter_plot.py",
        "Find and plot the two most similar numerical course features.",
    )
    cli.add_dataset_argument(parser, "Path to the training CSV dataset.")
    cli.add_save_argument(parser)
    return parser


def main(argv=None):
    """Run the mandatory scatter plot command."""
    args = build_parser().parse_args(argv)
    try:
        report = create_scatter(args.dataset, args.save)
    except DSLRError as exc:
        print(f"scatter_plot.py: error: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
