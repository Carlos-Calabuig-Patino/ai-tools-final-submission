"""Train Carlos's multi-scale lymphoma CNN at the selected one-epoch setting."""

import argparse
from collections import Counter
from math import sqrt

import tensorflow as tf

from baseline import report_score
from dataset import iter_examples
from image_pipeline import CLASSES, IMAGE_SIZE, SEED, image_batches


def training_weights():
    counts = Counter(label for _, label in iter_examples("train"))
    frequencies = [counts[label] for label in CLASSES]
    if 0 in frequencies:
        raise ValueError("Every diagnosis must appear in the training split.")
    total = sum(frequencies)
    raw = [sqrt(total / (len(CLASSES) * n)) for n in frequencies]
    mean = sum(n * weight for n, weight in zip(frequencies, raw)) / total
    return {i: weight / mean for i, weight in enumerate(raw)}


def build_model():
    layers = tf.keras.layers

    def conv(x, filters, kernel, stride=1):
        return layers.Conv2D(filters, kernel, strides=stride, padding="same",
                             activation="relu", kernel_initializer="he_normal")(x)

    inputs = layers.Input((*IMAGE_SIZE, 1))
    x = conv(inputs, 16, 5, stride=2)
    x = layers.MaxPooling2D()(x)
    for width, reduced in [(32, 6), (64, 11)]:
        fine = conv(x, width // 2, 3)
        coarse = conv(conv(x, reduced, 1), width // 2, 5)
        x = layers.Concatenate()([fine, coarse])
        x = layers.MaxPooling2D()(x)
    # Average each quadrant of the final 14-by-14 feature map separately.
    x = layers.AveragePooling2D(pool_size=7, strides=7)(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.2)(x)
    model = tf.keras.Model(inputs, layers.Dense(len(CLASSES), activation="softmax")(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="categorical_crossentropy")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also evaluate held-out test cases")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    train = image_batches("train")
    val = image_batches("val")
    model = build_model()
    weights = training_weights()
    print("Training class weights:", dict(zip(CLASSES, weights.values())))
    model.fit(train, epochs=1, class_weight=weights, verbose=2)
    report_score(model, "Validation", val)
    if args.test:
        report_score(model, "Test", image_batches("test"))


if __name__ == "__main__":
    main()
