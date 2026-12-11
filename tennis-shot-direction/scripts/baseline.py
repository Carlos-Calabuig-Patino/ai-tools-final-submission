"""Train a shallow categorical decision tree and report next-shot macro F1."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional

from dataset import DIRECTIONS, PRIOR_FEATURES, iter_examples


@dataclass
class Node:
    prediction: str
    feature: int = -1
    value: str = ""
    yes: Optional["Node"] = None
    no: Optional["Node"] = None

    def predict(self, features):
        node = self
        while node.feature >= 0:
            node = node.yes if features[node.feature] == node.value else node.no
        return node.prediction


def load_counts(split):
    # Identical inputs share one histogram, preserving every shot's weight.
    rows = defaultdict(Counter)
    for x, y in iter_examples(split):
        rows[tuple(x[name] for name in PRIOR_FEATURES)][y] += 1
    if not rows:
        raise ValueError(f"No labeled examples in the {split} split")
    return rows


def weighted_impurity(counts):
    size = sum(counts.values())
    return size - sum(count * count for count in counts.values()) / size


def fit_tree(rows, remaining_depth=3):
    totals = Counter()
    for counts in rows.values():
        totals.update(counts)
    node = Node(max(sorted(totals), key=totals.get))
    if remaining_depth == 0 or len(totals) == 1:
        return node

    best_cost = weighted_impurity(totals)
    for feature in range(len(PRIOR_FEATURES)):
        groups = defaultdict(Counter)
        for features, counts in rows.items():
            groups[features[feature]].update(counts)
        if len(groups) < 2:
            continue
        for value in sorted(groups):
            yes = groups[value]
            no = totals - yes
            cost = weighted_impurity(yes) + weighted_impurity(no)
            if cost < best_cost - 1e-9:
                best_cost = cost
                node.feature = feature
                node.value = value

    if node.feature >= 0:
        yes_rows, no_rows = {}, {}
        for features, counts in rows.items():
            branch = yes_rows if features[node.feature] == node.value else no_rows
            branch[features] = counts
        node.yes = fit_tree(yes_rows, remaining_depth - 1)
        node.no = fit_tree(no_rows, remaining_depth - 1)
    return node


def macro_f1(confusion):
    scores = []
    for label in DIRECTIONS:
        actual = sum(confusion[label, other] for other in DIRECTIONS)
        predicted = sum(confusion[other, label] for other in DIRECTIONS)
        denominator = actual + predicted
        scores.append(2 * confusion[label, label] / denominator if denominator else 0)
    return sum(scores) / len(scores)


def evaluate(tree, split):
    model, majority = Counter(), Counter()
    for features, counts in load_counts(split).items():
        y_pred = tree.predict(features)
        for y, count in counts.items():
            model[y, y_pred] += count
            majority[y, tree.prediction] += count
    print(f"{split} ({sum(model.values())} shots): tree macro F1 = {macro_f1(model):.4f}, "
          f"training-majority macro F1 = {macro_f1(majority):.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test matches")
    args = parser.parse_args()
    tree = fit_tree(load_counts("train"))
    evaluate(tree, "val")
    if args.test:
        evaluate(tree, "test")
