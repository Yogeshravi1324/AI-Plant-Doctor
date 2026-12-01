
"""Train the Phase 1 leaf disease classifier.

Examples:
    python scripts/train_leaf_disease.py
    python scripts/train_leaf_disease.py --resume
    python scripts/train_leaf_disease.py --smoke-test
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ai.classification.dataset import (  # noqa: E402
    BATCH_SIZE,
    DATASET_PATH,
    create_dataloaders,
)
from ai.classification.model import create_leaf_disease_model  # noqa: E402
from ai.classification.trainer import (  # noqa: E402
    EXPECTED_NUM_CLASSES,
    CheckpointError,
    LeafDiseaseTrainer,
)
from ai.evaluation.metrics import compute_summary_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train AI Plant Doctor leaf disease classification "
            "(MobileNetV3-Small, PlantVillage color, 38 classes). "
            "Phase A freezes the backbone; Phase B fine-tunes it. "
            "The test set is evaluated only once after training, using "
            "the best validation Macro-F1 checkpoint."
        )
    )
    parser.add_argument(
        "--phase-a-epochs",
        type=int,
        default=5,
        help="Epochs with a frozen feature extractor (default: 5).",
    )
    parser.add_argument(
        "--phase-b-epochs",
        type=int,
        default=10,
        help="Fine-tuning epochs after unfreezing (default: 10).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "leaf_disease",
        help="Directory for best.pt and last.pt.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "leaf_disease",
        help="Directory for CSV/JSON training reports.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from a checkpoint.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path used with --resume (default: last.pt).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device string. Defaults to cpu.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Python, NumPy and PyTorch seed for a new run.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run pipeline checks on one train batch and one val batch. "
            "Does not start full training and does not use the test set."
        ),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_runtime(
    class_names: list[str],
    class_weights: torch.Tensor,
    train_loader,
    val_loader,
) -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_PATH}")
    if len(class_names) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            "This experiment requires exactly "
            f"{EXPECTED_NUM_CLASSES} classes, found {len(class_names)}."
        )
    if tuple(class_weights.shape) != (EXPECTED_NUM_CLASSES,):
        raise ValueError(
            "Class weights have shape "
            f"{tuple(class_weights.shape)}, expected ({EXPECTED_NUM_CLASSES},)."
        )
    if len(train_loader) == 0:
        raise ValueError("The training loader is empty.")
    if len(val_loader) == 0:
        raise ValueError("The validation loader is empty.")


def build_trainer(
    args: argparse.Namespace,
    train_loader,
    val_loader,
    class_weights,
    class_names,
    device: torch.device,
) -> LeafDiseaseTrainer:
    model = create_leaf_disease_model(
        num_classes=len(class_names),
        pretrained=True,
        freeze_features=True,
    )
    phase_a_lr = 1e-3
    phase_b_backbone_lr = 3e-5
    phase_b_classifier_lr = 1e-4
    weight_decay = 1e-4
    early_stopping_patience = 5

    config = {
        "phase_a_epochs": args.phase_a_epochs,
        "phase_b_epochs": args.phase_b_epochs,
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "device": str(device),
        "phase_a_lr": phase_a_lr,
        "phase_b_backbone_lr": phase_b_backbone_lr,
        "phase_b_classifier_lr": phase_b_classifier_lr,
        "weight_decay": weight_decay,
        "early_stopping_patience": early_stopping_patience,
        "scheduler": "ReduceLROnPlateau",
        "expected_num_classes": EXPECTED_NUM_CLASSES,
        "dataset_path": str(DATASET_PATH),
    }
    return LeafDiseaseTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        class_names=list(class_names),
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        report_dir=args.report_dir,
        phase_a_epochs=args.phase_a_epochs,
        phase_b_epochs=args.phase_b_epochs,
        phase_a_lr=phase_a_lr,
        phase_b_backbone_lr=phase_b_backbone_lr,
        phase_b_classifier_lr=phase_b_classifier_lr,
        weight_decay=weight_decay,
        early_stopping_patience=early_stopping_patience,
        config=config,
    )


def run_smoke_tests(
    trainer: LeafDiseaseTrainer,
    train_loader,
    val_loader,
    smoke_dir: Path,
) -> None:
    """Exercise the pipeline without a full epoch or the test set."""

    results: list[tuple[str, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        results.append((name, status))
        suffix = f" — {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")
        if not ok:
            raise RuntimeError(f"Smoke test failed: {name}{suffix}")

    smoke_dir.mkdir(parents=True, exist_ok=True)
    trainer.checkpoint_dir = smoke_dir / "checkpoints"
    trainer.report_dir = smoke_dir / "reports"
    trainer.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer.report_dir.mkdir(parents=True, exist_ok=True)
    trainer.history_path = trainer.report_dir / "history.csv"

    # Model construction and output shape.
    trainer.model.eval()
    dummy = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        output = trainer.model(dummy)
    record(
        "Model construction",
        output.shape == (1, EXPECTED_NUM_CLASSES),
        f"output shape={tuple(output.shape)}",
    )

    # One training batch, loss, and metrics.
    train_images, train_labels = next(iter(train_loader))
    loss, logits, labels = trainer.train_one_batch(train_images, train_labels)
    record("One training batch", logits.shape[0] == train_labels.shape[0])
    record("Loss calculation", bool(torch.isfinite(loss)), f"loss={float(loss):.6f}")

    y_true = labels.cpu().numpy()
    y_pred = logits.argmax(dim=1).cpu().numpy()
    train_metrics = compute_summary_metrics(
        y_true, y_pred, trainer.num_classes
    )
    record(
        "Metrics calculation",
        "macro_f1" in train_metrics and 0.0 <= train_metrics["macro_f1"] <= 1.0,
        f"batch macro_f1={train_metrics['macro_f1']:.4f}",
    )

    # One validation batch. Do not iterate the full val set or the test set.
    trainer.model.eval()
    val_images, val_labels = next(iter(val_loader))
    val_images = val_images.to(trainer.device)
    val_labels = val_labels.to(trainer.device)
    with torch.no_grad():
        val_logits = trainer.model(val_images)
        val_loss = trainer.criterion(val_logits, val_labels)
    record(
        "One validation batch",
        val_logits.shape[1] == EXPECTED_NUM_CLASSES and bool(torch.isfinite(val_loss)),
        f"val_loss={float(val_loss):.6f}",
    )

    # Checkpoint save/load.
    trainer.completed_epoch = 0
    trainer.save_checkpoint(trainer.last_path)
    trainer.load_checkpoint(trainer.last_path)
    record(
        "Checkpoint saving and loading",
        trainer.last_path.exists(),
        str(trainer.last_path),
    )

    # Incompatible resume must fail loudly.
    incompatible = trainer._build_checkpoint()
    incompatible["class_names"] = list(trainer.class_names)
    incompatible["class_names"][-1] = "INCOMPATIBLE_CLASS"
    incompatible["class_to_idx"] = {
        name: index for index, name in enumerate(incompatible["class_names"])
    }
    bad_path = trainer.checkpoint_dir / "incompatible.pt"
    torch.save(incompatible, bad_path)
    raised = False
    try:
        trainer.load_checkpoint(bad_path)
    except CheckpointError:
        raised = True
    record(
        "Resume compatibility checks",
        raised,
        "incompatible class mapping rejected",
    )

    # Restore the valid smoke checkpoint after the failed load attempt.
    trainer.load_checkpoint(trainer.last_path)

    # CSV / JSON report generation using the smoke val batch, not the test set.
    smoke_true = val_labels.cpu().numpy()
    smoke_pred = val_logits.argmax(dim=1).cpu().numpy()
    smoke_metrics = compute_summary_metrics(
        smoke_true, smoke_pred, trainer.num_classes
    )
    trainer._append_history(
        {
            "epoch": 0,
            "phase": "smoke",
            "train_loss": float(loss),
            "val_loss": float(val_loss),
            "val_accuracy": smoke_metrics["accuracy"],
            "val_macro_f1": smoke_metrics["macro_f1"],
            "val_precision": smoke_metrics["macro_precision"],
            "val_recall": smoke_metrics["macro_recall"],
            "val_balanced_accuracy": smoke_metrics["balanced_accuracy"],
            "learning_rates": trainer._learning_rates_text(),
            "epoch_duration_sec": 0.0,
        }
    )
    trainer.save_smoke_reports(
        smoke_true,
        smoke_pred,
        float(val_loss),
        smoke_metrics,
    )
    expected_reports = [
        trainer.history_path,
        trainer.report_dir / "classification_report.csv",
        trainer.report_dir / "confusion_matrix.csv",
        trainer.report_dir / "per_class_metrics.csv",
        trainer.report_dir / "smoke_metrics.json",
    ]
    missing = [str(path) for path in expected_reports if not path.exists()]
    record(
        "CSV and JSON report generation",
        not missing,
        "all smoke report files written" if not missing else f"missing {missing}",
    )
    test_report_path = trainer.report_dir / "test_metrics.json"
    record(
        "Smoke test excludes test_metrics.json",
        not test_report_path.exists(),
        "test_metrics.json not created during smoke test",
    )

    print("Smoke tests completed.")
    for name, status in results:
        print(f"  {status}: {name}")


def evaluate_test_set(trainer: LeafDiseaseTrainer, test_loader) -> None:
    """Run the held-out test set once, using the best checkpoint."""

    if not trainer.best_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found at {trainer.best_path}. "
            "Cannot evaluate the test set."
        )

    print(f"Loading best checkpoint from {trainer.best_path}")
    trainer.load_checkpoint(trainer.best_path, restore_training_state=False)
    test_loss, test_metrics, y_true, y_pred = trainer.evaluate_loader(test_loader)
    trainer.save_final_reports(y_true, y_pred, test_loss, test_metrics)
    print(
        "Test "
        f"loss={test_loss:.4f} | acc={test_metrics['accuracy']:.4f} | "
        f"macro_f1={test_metrics['macro_f1']:.4f} | "
        f"balanced_acc={test_metrics['balanced_accuracy']:.4f}"
    )
    print(f"Wrote reports under {trainer.report_dir}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cpu":
        print(
            "Warning: this project is configured for CPU training. "
            f"Continuing with device={device}."
        )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    if not args.resume:
        set_seed(args.seed)

    print("Creating dataloaders (this scans PlantVillage folders once per ImageFolder).")
    train_loader, val_loader, test_loader, class_weights, class_names = (
        create_dataloaders(batch_size=BATCH_SIZE, num_workers=0)
    )
    class_names = list(class_names)
    validate_runtime(class_names, class_weights, train_loader, val_loader)

    trainer = build_trainer(
        args,
        train_loader,
        val_loader,
        class_weights,
        class_names,
        device,
    )

    if args.smoke_test:
        # Drop the test loader so smoke tests cannot iterate it.
        del test_loader
        smoke_dir = args.report_dir / "smoke_test"
        run_smoke_tests(trainer, train_loader, val_loader, smoke_dir)
        return

    if args.resume:
        resume_path = args.resume_checkpoint or trainer.last_path
        if not Path(resume_path).exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"Resuming from {resume_path}")
        trainer.load_checkpoint(Path(resume_path))
        print(
            f"Restored epoch {trainer.completed_epoch}, phase {trainer.phase}, "
            f"best val Macro-F1={trainer.best_val_macro_f1:.4f}"
        )

    trainer.fit()

    print("Training finished. Evaluating the test set once with best.pt.")
    evaluate_test_set(trainer, test_loader)


if __name__ == "__main__":
    main()
