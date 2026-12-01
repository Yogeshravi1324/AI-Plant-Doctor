# Dataset

The loader expects the PlantVillage color class folders at `data/raw/plantvillage/PlantVillage-Dataset-master/raw/color`. Place an authorized copy of the dataset there. The loader creates stratified 70/15/15 train/validation/test splits with split seed 42 and a default batch size of 8. Class names come from the sorted ImageFolder folders and are recorded in the checkpoint. Consult the [per-class report](../reports/leaf_disease/per_class_metrics.csv) for the actual labels.

The 14 crops in the saved class report are apple, blueberry, sour cherry, maize, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, and tomato.

Use new output directories for every experiment. The smoke check exercises one training and one validation batch. The full command trains for five frozen and ten fine-tuning epochs, then evaluates its best checkpoint on the test split.

```powershell
python -m scripts.train_leaf_disease --help
python -m scripts.train_leaf_disease --smoke-test --checkpoint-dir models/smoke-local --report-dir reports/smoke-local
python -m scripts.train_leaf_disease --phase-a-epochs 5 --phase-b-epochs 10 --device cpu --seed 42 --checkpoint-dir models/experiment-local --report-dir reports/experiment-local
```

The reference dataset and checkpoint are outside this release. The preparation run verified the CLI arguments and regression fixtures and did not start new training.

[PlantVillage data source](https://github.com/spMohanty/PlantVillage-Dataset) · [Published study](https://doi.org/10.3389/fpls.2016.01419)
