"""Train the DSLR logistic-regression model and write weights JSON."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dslr import DSLRError, cli


def build_parser():
    """Build the training command parser."""
    parser = cli.create_parser(
        "logreg_train.py",
        "Train the DSLR one-vs-rest logistic-regression model.",
    )
    cli.add_dataset_argument(parser, "Path to dataset_train.csv.")
    cli.add_output_argument(
        parser,
        default="weights.json",
        help_text="Model output path.",
    )
    return parser


def main(argv=None):
    """Train the model and write the requested JSON file."""
    args = build_parser().parse_args(argv)
    from dslr import format_training_report, train_and_save_model

    try:
        report, saved_path = train_and_save_model(args.dataset, args.output)
    except DSLRError as exc:
        print(f"logreg_train.py: error: {exc}", file=sys.stderr)
        return 1
    print(format_training_report(report, saved_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
