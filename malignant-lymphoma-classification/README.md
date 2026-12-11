# Malignant Lymphoma Classification

The selected project classifies stained tissue images into three diagnostic categories: chronic lymphocytic leukemia, follicular lymphoma, and mantle cell lymphoma.

## Dataset

The 374 microscope images show hematoxylin-and-eosin-stained biopsy tissue. There are 113 CLL, 139 FL, and 122 MCL images. Orlov et al. describe the data in their 2010 paper, [Automatic Classification of Lymphoma Images With Transform-Based Global Features](https://doi.org/10.1109/TITB.2010.2050695). The distributor reports that the original source did not specify a license. [Kaggle dataset](https://www.kaggle.com/datasets/andrewmvd/malignant-lymphoma-classification).

### Shared splits

The [split manifest](data/splits.csv) assigns whole cases within each diagnosis, targeting roughly 70/15/15 by case. Related images share a split, including slide variants such as `sj-05-6124-R3` and `sj-05-6124-R4`. The case prefix is a filename-based proxy for patient identity. The resulting sets contain 244 training, 64 validation, and 66 test images. Each manifest row identifies a TIFF path and its observed class (`CLL`, `FL`, or `MCL`). The model receives image pixels as `x` and the encoded diagnosis as `y`.

All four models load their assignments through `dataset.iter_examples` in the [shared image pipeline](scripts/image_pipeline.py).

For both baselines and Carlos's multi-scale CNN, each batch contains up to 32 grayscale images (224 × 224, scaled to [0, 1]) and one-hot labels in CLL, FL, MCL order. The training pipeline shuffles all 244 images each epoch and applies random rotation (±15°) and zoom (±2% along each axis). Grayscale resizing uses nearest-neighbor interpolation. Rotation and zoom use bilinear interpolation and fill borders with the nearest edge pixel. Validation and test receive only grayscale conversion, resizing, and pixel normalization. The grayscale models share seed 42, batch size, and preprocessing.

Kassidy's recorded VGG16 experiment uses RGB input. It uses bilinear resizing and applies its own ImageNet preprocessing and training augmentation. All models share the same case assignments. Differences between VGG16 and the grayscale models therefore reflect both architecture and preprocessing.

## Evaluation

Each script reports validation macro F1 by default. Add `--test` for final evaluation on the held-out cases. The table records the team’s ROSIE runs.

Macro F1 gives each diagnosis equal weight. See [architecture notes and parameters](scripts/README.md) for each implementation.

| Model | Owner | Architecture | Validation macro F1 | Test macro F1 |
|---|---|---|---:|---:|
| Baseline | Kassidy | Two-block CNN | 0.1053 | 0.1490 |
| Improved baseline | Kassidy | Two-block CNN with global average pooling | 0.1768 | 0.1545 |
| Improved model | Carlos | Multi-scale CNN with 2 × 2 spatial pooling | 0.3591 | 0.5196 |
| Improved model | Kassidy | VGG16 | 0.3495 | 0.5384 |
