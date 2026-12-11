"""Read image paths and diagnoses from the case-grouped split manifest."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def iter_examples(split):
    """Yield each image path and its diagnosis for the requested split."""
    if split not in {"train", "val", "test"}:
        raise ValueError("Choose train, val, or test.")

    with (DATA / "splits.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            if row["split"] == split:
                yield DATA / row["image"], row["label"]
