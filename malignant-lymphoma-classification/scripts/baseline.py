"""Train Kassidy's three-class CNN using the repository's case-level split."""

import argparse

import numpy as np
import tensorflow as tf

from image_pipeline import CLASSES, IMAGE_SIZE, SEED, image_batches


def build_model():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input((*IMAGE_SIZE, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def report_score(model, split, batches):
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for x, y in batches:
        y_pred = model(x, training=False).numpy().argmax(axis=1)
        y = y.numpy().argmax(axis=1)
        np.add.at(counts, (y, y_pred), 1)
    totals = counts.sum(axis=0) + counts.sum(axis=1)
    f1 = np.divide(2 * counts.diagonal(), totals, out=np.zeros(len(CLASSES)), where=totals > 0)
    print(f"{split} macro F1 ({counts.sum()} images): {f1.mean():.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test cases")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    train = image_batches("train")
    val = image_batches("val")
    model = build_model()
    model.fit(train, epochs=10, validation_data=val, shuffle=False, verbose=2)
    report_score(model, "Validation", val)
    if args.test:
        report_score(model, "Test", image_batches("test"))


if __name__ == "__main__":
    main()
