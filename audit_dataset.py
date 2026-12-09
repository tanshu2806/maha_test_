#!/usr/bin/env python3
"""Preflight the labelled dataset splits without training a model or printing text."""

import argparse
import json
from pathlib import Path

from training_data import read_labeled_split

LABELS = ["NOT", "PRFN", "OFFN", "HATE"]


def main():
    parser = argparse.ArgumentParser(
        description="Check split headers, filtered row counts, and class balance before training."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--train", type=Path, help="Optional explicit training CSV path.")
    parser.add_argument("--validation", type=Path, help="Optional explicit validation CSV path.")
    parser.add_argument("--test", type=Path, help="Optional explicit test CSV path.")
    parser.add_argument("--json-out", type=Path, help="Optional aggregate-only JSON report path.")
    args = parser.parse_args()

    paths = {
        "train": args.train or args.data_dir / "train.csv",
        "validation": args.validation or args.data_dir / "validation.csv",
        "test": args.test or args.data_dir / "test.csv",
    }
    if len({path.resolve() for path in paths.values()}) != len(paths):
        parser.error("Train, validation, and test paths must refer to different files.")
    if args.json_out and args.json_out.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("--json-out must not overwrite any input split.")

    report = {
        "labels": LABELS,
        "splits": {},
        "note": (
            "Counts and proportions describe rows retained by the shared training loader. "
            "Blank-text and unsupported-label counts may overlap. No comment text is included."
        ),
    }
    for name, path in paths.items():
        frame = read_labeled_split(path, name, LABELS)
        audit = frame.attrs["split_audit"]
        used_rows = audit["used_rows"]
        class_counts = audit["class_counts"]
        report["splits"][name] = {
            **audit,
            "missing_labels": [
                label for label, count in class_counts.items() if count == 0
            ],
            "class_proportions": {
                label: class_counts[label] / used_rows for label in LABELS
            },
        }

    report["class_proportion_spread"] = {
        label: {
            "proportion_by_split": {
                name: details["class_proportions"][label]
                for name, details in report["splits"].items()
            },
            "max_difference": max(
                details["class_proportions"][label]
                for details in report["splits"].values()
            ) - min(
                details["class_proportions"][label]
                for details in report["splits"].values()
            ),
        }
        for label in LABELS
    }

    print("\nDataset preflight summary")
    for name, details in report["splits"].items():
        print(
            f"{name}: {details['used_rows']}/{details['source_rows']} rows retained; "
            f"class_counts={details['class_counts']}"
        )
    print("\nClass proportion spread across splits (largest minus smallest)")
    for label, details in report["class_proportion_spread"].items():
        print(f"{label}: {details['max_difference']:.4f}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nAggregate preflight report saved to {args.json_out}")


if __name__ == "__main__":
    main()
