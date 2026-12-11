"""Evaluate a depth-six candidate for the tennis decision-tree baseline."""

import argparse

from baseline import evaluate, fit_tree, load_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test matches")
    args = parser.parse_args()
    tree = fit_tree(load_counts("train"), remaining_depth=6)
    evaluate(tree, "val")
    if args.test:
        evaluate(tree, "test")
