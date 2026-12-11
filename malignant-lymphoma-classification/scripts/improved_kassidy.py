"""Train Kassidy's frozen VGG16 classifier on RGB lymphoma images."""

import argparse

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

from baseline import report_score
from image_pipeline import CLASSES, IMAGE_SIZE, SEED, image_batches


def build_model():
    shape = (*IMAGE_SIZE, 3)
    vgg_base = VGG16(weights="imagenet", include_top=False, input_shape=shape)
    vgg_base.trainable = False
    inputs = layers.Input(shape=shape)
    # Restore the pixel scale expected by ImageNet preprocessing.
    x = layers.Rescaling(255.0)(inputs)
    x = layers.Lambda(preprocess_input)(x)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.10)(x)
    x = vgg_base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="VGG16_Lymphoma")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate(model, split, batches):
    loss, accuracy = model.evaluate(batches, verbose=1)
    print(f"{split} loss: {loss:.4f}")
    print(f"{split} accuracy: {accuracy:.4f}")
    report_score(model, split, batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test cases")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    train = image_batches("train", vgg16_rgb=True)
    val = image_batches("val", vgg16_rgb=True)
    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5),
    ]
    model.fit(train, validation_data=val, epochs=20, callbacks=callbacks)
    evaluate(model, "Validation", val)
    if args.test:
        evaluate(model, "Test", image_batches("test", vgg16_rgb=True))
    model.save("vgg16_lymphoma.keras")
    print("Model saved as vgg16_lymphoma.keras")


if __name__ == "__main__":
    main()
