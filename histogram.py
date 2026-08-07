"""CLI entry point for the DSLR histogram program."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dslr import DSLRError, cli, create_histogram


def build_parser():
    """Build the histogram command parser."""
    parser = cli.create_parser(
        "histogram.py",
        "Prepare the required histogram interface for Hogwarts course analysis.",
    )
    cli.add_dataset_argument(parser, "Path to the training CSV dataset.")
    cli.add_save_argument(parser)
    return parser


def main(argv=None):
    """Run the mandatory histogram command."""
    args = build_parser().parse_args(argv)
    try:
        report = create_histogram(args.dataset, args.save)
    except DSLRError as exc:
        print(f"histogram.py: error: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
