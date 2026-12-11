"""Shared image preprocessing for the lymphoma models."""

import numpy as np
import tensorflow as tf
from PIL import Image

from dataset import iter_examples

CLASSES = ("CLL", "FL", "MCL")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def image_batches(split, *, vgg16_rgb=False):
    """Return grayscale batches by default or the historical RGB input for VGG16."""
    images = []
    labels = []
    mode = "RGB" if vgg16_rgb else "L"
    resampling = Image.Resampling.BILINEAR if vgg16_rgb else Image.Resampling.NEAREST
    for path, label in iter_examples(split):
        with Image.open(path) as image:
            pixels = image.convert(mode).resize(IMAGE_SIZE, resampling)
            images.append(np.asarray(pixels))
        labels.append(CLASSES.index(label))
    y = tf.keras.utils.to_categorical(labels, len(CLASSES))
    x = np.stack(images)
    if not vgg16_rgb:
        x = x[..., None]
    data = tf.data.Dataset.from_tensor_slices((x, y))
    preprocessing = [tf.keras.layers.Rescaling(1 / 255)]
    if split == "train":
        data = data.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
    if vgg16_rgb:
        # VGG16 applies its historical augmentation inside the model.
        rescale = preprocessing[0]
        return data.batch(BATCH_SIZE).map(lambda x, y: (rescale(x), y))
    if split == "train":
        preprocessing.extend([
            tf.keras.layers.RandomRotation(15 / 360, fill_mode="nearest", seed=SEED),
            tf.keras.layers.RandomZoom(0.02, width_factor=0.02, fill_mode="nearest", seed=SEED + 1),
        ])
    transform = tf.keras.Sequential(preprocessing)
    return data.batch(BATCH_SIZE).map(lambda x, y: (transform(x, training=split == "train"), y))
