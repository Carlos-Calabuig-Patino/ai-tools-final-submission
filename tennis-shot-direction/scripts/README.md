# Tennis shot direction model architectures

## Baseline (Carlos)

The [baseline decision tree](baseline.py) predicts the direction of the next shot from the preceding stroke’s hand, type, direction, serve direction, and depth. At each node, it chooses the category equality test that most reduces weighted Gini impurity. Each leaf predicts the most frequent training label among shots reaching that leaf.

| Parameter | Baseline | Improved baseline candidate |
|---|---|---|
| Maximum depth | 3 | 6 |
| Split criterion | Weighted Gini impurity | Weighted Gini impurity |
| Inputs | Five categorical features | Same five features |

## Improved baseline candidate (Carlos)

The [candidate](improved_baseline.py) allows three additional levels of splits so the tree can distinguish more combinations of strokes. It reuses the baseline’s training and scoring functions. Compare validation macro F1 with the depth-three baseline to determine whether the extra depth helps.

## Contingency development

Carlos and Kassidy developed their individual improved models for the lymphoma project. The tennis project retains two placeholders, [improved_carlos.py](improved_carlos.py) and [improved_kassidy.py](improved_kassidy.py). Neither file trains a model.
