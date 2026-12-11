# Malignant lymphoma model architectures

## Baseline (Kassidy)

[Two-block convolutional neural network (CNN)](baseline.py)

The model takes a 224 × 224 grayscale image from the [shared image pipeline](image_pipeline.py) and learns spatial features with two convolution and pooling blocks. A flattened feature map feeds a three-way softmax over CLL, FL, and MCL.

| Parameter | Setting |
|---|---|
| Convolutions | 32 then 64 filters, 3 × 3 kernels, valid padding, ReLU |
| Max pooling | 2 × 2, stride 2 after each convolution |
| Classifier | Flatten, then 3 softmax outputs |
| Optimization | Adam (learning rate 0.001), categorical cross-entropy |
| Training | 10 epochs, batch size 32, seed 42 |

## Improved baseline (Kassidy)

[Two-block CNN with global average pooling](improved_baseline.py)

The model takes a 224 × 224 grayscale image from the shared image pipeline and learns spatial features with two convolution and pooling blocks. Global average pooling summarizes the learned feature maps, and dropout regularizes the classifier. A three-way softmax classifies the image as CLL, FL, or MCL.

| Parameter | Setting |
|---|---|
| Convolutions | 32 then 64 filters, 3 × 3 kernels, valid padding, ReLU |
| Max pooling | 2 × 2, stride 2 after each convolution |
| Classifier | Global average pooling, dropout, then 3 softmax outputs |
| Dropout | 0.2 |
| Optimization | Adam (learning rate 0.001), categorical cross-entropy |
| Training | 40 epochs, batch size 32, seed 42 |

## Improved model (Carlos)

[Compact multi-scale CNN with 2 × 2 spatial pooling (24,468 trainable parameters)](improved_carlos.py)

Parallel branches learn fine and coarse tissue features from the shared 224 × 224 grayscale images. Averaging each quadrant separately preserves its location for the three-class classifier.

| Parameter | Setting |
|---|---|
| Stem | 16 filters, 5 × 5, stride 2, followed by 2 × 2 max pooling |
| Multi-scale stages | Stage widths 32 and 64. Half the channels come from a 3 × 3 convolution and half from a 5 × 5 convolution preceded by a 1 × 1 reduction to 6 or 11 channels. Concatenate, then max-pool by 2. |
| Convolutions | Same padding, ReLU, He normal initialization |
| Classifier | 7 × 7 average pooling at stride 7 on the 14 × 14 feature map, flatten, dropout 0.2, three-way softmax |
| Optimization | Adam at 0.001, categorical cross-entropy weighted by square-root inverse training-class frequency. The mean weight across training images is 1. |
| Training | One epoch, batch size 32, seed 42, deterministic TensorFlow operations |
| Evaluation | Unweighted validation macro F1 by default. Pass `--test` for final test evaluation. |

## Improved model (Kassidy)

[Frozen VGG16 with a three-class classifier](improved_kassidy.py)

The model uses transfer learning with VGG16 pretrained on ImageNet to extract image features from 224 × 224 RGB lymphoma images. The pretrained convolutional layers are frozen while a custom classification head learns to classify CLL, FL, and MCL.

| Parameter | Setting |
|---|---|
| Convolutions | VGG16 blocks with 3 × 3 kernels and ReLU activations |
| Training augmentation | Random horizontal flip, rotation up to ±18°, and zoom up to ±10% |
| Max pooling | 2 × 2 pooling within VGG16 blocks |
| Classifier | Global average pooling, dense layer, dropout, then 3 softmax outputs |
| Dense layer | 256 units, ReLU |
| Dropout | 0.5 |
| Optimization | Adam (learning rate 0.0001), categorical cross-entropy. Reduce the learning rate after 5 epochs without improvement in validation loss. |
| Training | Up to 20 epochs with early stopping on validation loss (patience 15, restore best weights), batch size 32, seed 42 |
