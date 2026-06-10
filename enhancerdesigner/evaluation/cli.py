"""Small CLI helpers for evaluation config authoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _dump_target_stub(csv_path: Path, target_column: str, species_filter: list[str] | None) -> None:
    df = pd.read_csv(csv_path)
    if species_filter is not None:
        df = df[df["Species"].isin(species_filter)]
    labels = sorted(df[target_column].dropna().astype(str).unique().tolist())
    print("target_to_track:")
    for label in labels:
        print(f"  {label}: null")


def main() -> None:
    """CLI entry point for evaluation helpers."""
    parser = argparse.ArgumentParser(prog="python -m enhancerdesigner.evaluation.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    stub_parser = subparsers.add_parser("dump-target-stub")
    stub_parser.add_argument("--csv", type=Path, required=True)
    stub_parser.add_argument("--target-column", type=str, required=True)
    stub_parser.add_argument("--species-filter", nargs="+", default=None)

    args = parser.parse_args()
    if args.command == "dump-target-stub":
        _dump_target_stub(csv_path=args.csv, target_column=args.target_column, species_filter=args.species_filter)


if __name__ == "__main__":
    main()
