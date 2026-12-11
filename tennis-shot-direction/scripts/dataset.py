"""Pair consecutive strokes within the matches assigned to each split."""

import csv
import gzip
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def iter_examples(split):
    """Yield prior-stroke features and the next shot direction for the requested split."""
    if split not in {"train", "val", "test"}:
        raise ValueError("Choose train, val, or test.")

    with (DATA / "splits.csv").open(newline="") as manifest:
        matches = {(r["source"], r["Date"], r["Tournament"], r["Round"], r["Player1"], r["Player2"])
                   for r in csv.DictReader(manifest) if r["split"] == split}

    for source in sorted({key[0] for key in matches}):
        previous = None
        with gzip.open(DATA / source, "rt", newline="") as shots:
            for row in csv.DictReader(shots):
                match = (source, row["Date"], row["Tournament"], row["Round"], row["Player1"], row["Player2"])
                point = (*match, row["Point"], row["Serve"])
                shot = int(row["Shot"])
                if (match in matches and previous and point == previous[0]
                        and shot == previous[1] + 1 and row["ShotDirection"] in DIRECTIONS):
                    yield previous[2], row["ShotDirection"]
                previous = point, shot, {name: row[name] for name in PRIOR_FEATURES}


DIRECTIONS = {"right_hander's_forehand_side", "right_hander's_backhand_side", "down_the_middle"}
PRIOR_FEATURES = ("ShotHand", "ShotType", "ShotDirection", "ServeDirection", "ShotDepth")
