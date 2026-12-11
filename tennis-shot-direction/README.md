# Tennis Shot Direction Prediction

Predict the next rally shot’s direction from the preceding stroke. The team prepared this proposal as a contingency for the selected lymphoma project.

## Dataset

The eight compressed CSVs cover ATP and WTA matches at all four Grand Slams. Each row records one shot, including its type and direction. Peter Spivack compiled the data from Jeff Sackmann’s Match Charting Project for the SCORE Sports Data Repository in 2025. [Grand Slam Tennis Shot-Level Data](https://data.scorenetwork.org/tennis/tennis-shot-level-data.html). Files are reproduced as published under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

### Shared splits

The manifest assigns whole matches within each tour and tournament: 2,100 matches for training, 450 for validation, and 450 for testing. These partitions measure performance on held-out matches across the historical period. Each `x` contains the preceding stroke’s features from the same point and service attempt. Its `y` is the observed direction of the next stroke. The loader skips unknown target directions and nonconsecutive shots.

The [loader](scripts/dataset.py) reads the [match assignments](data/splits.csv) and yields a fresh sequence of `(x, y)` pairs on each call to `iter_examples(split)`.

## Run

From the repository root, run either model with Python 3. Both use the standard library.

```bash
python3 tennis-shot-direction/scripts/baseline.py
python3 tennis-shot-direction/scripts/improved_baseline.py
```

Both scripts fit on training matches and report validation macro F1. Compare the candidate with the recorded baseline before selecting a depth. Use `--test` only for final evaluation.

## Evaluation

Macro F1 weights the three directions equally: the right-hander’s forehand side, the backhand side, and down the middle. The table records ROSIE results. In a local validation run, the depth-six candidate scored 0.4570 on 318,753 shots. The team has not recorded a ROSIE score or a held-out test score for this candidate. See the [architecture notes](scripts/README.md).

| Model | Owner | Architecture | Validation macro F1 | Test macro F1 |
|---|---|---|---:|---:|
| Baseline | Carlos | Depth-three categorical decision tree | 0.4436 | 0.4421 |
| Improved baseline candidate | Carlos | Depth-six categorical decision tree | — | — |
