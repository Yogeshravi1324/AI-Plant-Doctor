# Model and evaluation

MobileNetV3-Small transfer learning uses a 38-class head and 224 × 224 RGB inputs normalized with ImageNet statistics. Training augments images with horizontal flips and rotations. Evaluation uses resize and normalization. Phase A trains the head while the feature extractor is frozen. Phase B fine-tunes the model. The training script selects the checkpoint by validation macro F1 and evaluates that checkpoint on the held-out test split.

See the [training entry point](../scripts/train_leaf_disease.py), [trainer](../src/ai/classification/trainer.py), and [model](../src/ai/classification/model.py) for loss, optimizer, scheduler, and exact defaults. The original checkpoint records CPU execution, batch size 8, zero loader workers, and 15 epochs (five frozen, ten fine-tuning). The CPU model is unrecorded. The trainer uses weighted cross-entropy, AdamW and plateau-based learning-rate scheduling.

Saved evidence: [test metrics](../reports/leaf_disease/test_metrics.json), [per-class metrics](../reports/leaf_disease/per_class_metrics.csv), [confusion matrix](../reports/leaf_disease/confusion_matrix.csv), and [epoch history](../reports/leaf_disease/history.csv). The reported results describe held-out PlantVillage imagery. Field validation remains pending.

The confusion matrix contains 8,101 correct classifications across 8,146 test examples. Class indices follow the column order in the CSV.

![Confusion matrix for 38 PlantVillage classes](assets/confusion-matrix.png)
