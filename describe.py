"""CLI entry point for the DSLR describe program."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dslr import DSLRError, cli, describe_dataset


def build_parser():
    """Build the describe command parser."""
    parser = cli.create_parser(
        "describe.py",
        "Display manual descriptive statistics for numerical dataset features.",
    )
    cli.add_dataset_argument(parser, "Path to the CSV dataset to describe.")
    return parser


def main(argv=None):
    """Run the mandatory describe command."""
    args = build_parser().parse_args(argv)
    try:
        table = describe_dataset(args.dataset)
    except DSLRError as exc:
        print(f"describe.py: error: {exc}", file=sys.stderr)
        return 1
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
