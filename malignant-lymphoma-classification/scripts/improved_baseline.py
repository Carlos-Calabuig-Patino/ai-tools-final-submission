"""Train Kassidy's lymphoma baseline with global average pooling and dropout."""

import argparse

import tensorflow as tf

from baseline import report_score
from image_pipeline import CLASSES, IMAGE_SIZE, SEED, image_batches


def build_model():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input((*IMAGE_SIZE, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test cases")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    train = image_batches("train")
    val = image_batches("val")
    model = build_model()
    model.fit(train, epochs=40, validation_data=val, shuffle=False, verbose=2)
    report_score(model, "Validation", val)
    if args.test:
        report_score(model, "Test", image_batches("test"))


if __name__ == "__main__":
    main()
