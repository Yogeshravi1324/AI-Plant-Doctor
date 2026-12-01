
"""Two-phase training loop for the leaf disease classifier."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from ai.classification.model import LeafDiseaseClassifier
from ai.evaluation.metrics import (
    compute_classification_report_frame,
    compute_confusion_matrix_frame,
    compute_per_class_metrics,
    compute_summary_metrics,
)

EXPECTED_NUM_CLASSES = 38
PHASE_A = "A"
PHASE_B = "B"
HISTORY_COLUMNS = [
    "epoch",
    "phase",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "val_precision",
    "val_recall",
    "val_balanced_accuracy",
    "learning_rates",
    "epoch_duration_sec",
]


class CheckpointError(ValueError):
    """Raised when a checkpoint cannot be used with the current dataset."""


class LeafDiseaseTrainer:
    """Train MobileNetV3-Small in a frozen-head phase then a fine-tune phase.

    The test loader is never iterated here. Callers must evaluate the test
    set separately after training, using the best checkpoint.
    """

    def __init__(
        self,
        model: LeafDiseaseClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_weights: torch.Tensor,
        class_names: list[str],
        device: torch.device,
        checkpoint_dir: Path,
        report_dir: Path,
        phase_a_epochs: int,
        phase_b_epochs: int,
        phase_a_lr: float = 1e-3,
        phase_b_backbone_lr: float = 3e-5,
        phase_b_classifier_lr: float = 1e-4,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
        config: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(phase_a_epochs, bool) or not isinstance(phase_a_epochs, int) or phase_a_epochs < 0:
            raise ValueError("phase_a_epochs must be a non-negative integer.")
        if isinstance(phase_b_epochs, bool) or not isinstance(phase_b_epochs, int) or phase_b_epochs < 0:
            raise ValueError("phase_b_epochs must be a non-negative integer.")
        if (
            isinstance(early_stopping_patience, bool)
            or not isinstance(early_stopping_patience, int)
            or early_stopping_patience < 1
        ):
            raise ValueError("early_stopping_patience must be an integer >= 1.")
        for lr_name, lr_val in (
            ("phase_a_lr", phase_a_lr),
            ("phase_b_backbone_lr", phase_b_backbone_lr),
            ("phase_b_classifier_lr", phase_b_classifier_lr),
            ("weight_decay", weight_decay),
        ):
            if (
                isinstance(lr_val, bool)
                or not isinstance(lr_val, (int, float))
                or not math.isfinite(float(lr_val))
                or float(lr_val) < 0.0
            ):
                raise ValueError(f"{lr_name} must be a finite non-negative number.")
        if not train_loader or len(train_loader) == 0:
            raise ValueError("The training loader is empty.")
        if not val_loader or len(val_loader) == 0:
            raise ValueError("The validation loader is empty.")
        if len(class_names) != EXPECTED_NUM_CLASSES:
            raise ValueError(
                "Expected exactly "
                f"{EXPECTED_NUM_CLASSES} classes, found {len(class_names)}."
            )
        if tuple(class_weights.shape) != (EXPECTED_NUM_CLASSES,):
            raise ValueError(
                "Class weights must have shape "
                f"({EXPECTED_NUM_CLASSES},), got {tuple(class_weights.shape)}."
            )

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.class_names = list(class_names)
        self.class_to_idx = {
            name: index for index, name in enumerate(self.class_names)
        }
        self.num_classes = len(self.class_names)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.report_dir = Path(report_dir)
        self.phase_a_epochs = phase_a_epochs
        self.phase_b_epochs = phase_b_epochs
        self.phase_a_lr = phase_a_lr
        self.phase_b_backbone_lr = phase_b_backbone_lr
        self.phase_b_classifier_lr = phase_b_classifier_lr
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience

        merged_config = dict(config) if config else {}
        merged_config.update(
            {
                "phase_a_epochs": self.phase_a_epochs,
                "phase_b_epochs": self.phase_b_epochs,
                "device": str(self.device),
                "phase_a_lr": self.phase_a_lr,
                "phase_b_backbone_lr": self.phase_b_backbone_lr,
                "phase_b_classifier_lr": self.phase_b_classifier_lr,
                "weight_decay": self.weight_decay,
                "early_stopping_patience": self.early_stopping_patience,
                "expected_num_classes": self.num_classes,
            }
        )
        self.config = merged_config

        self._validate_model_output_dim()

        weights = class_weights.to(device=device, dtype=torch.float32)
        self.criterion = nn.CrossEntropyLoss(weight=weights)

        self.phase = PHASE_A
        self.features_frozen = True
        self.model.freeze_feature_extractor()
        self.optimizer = self._build_optimizer_phase_a()
        self.scheduler = self._build_scheduler(self.optimizer)

        self.completed_epoch = 0
        self.best_val_macro_f1 = -1.0
        self.epochs_without_improvement = 0

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.report_dir / "history.csv"

    @property
    def best_path(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    @property
    def last_path(self) -> Path:
        return self.checkpoint_dir / "last.pt"

    def _validate_model_output_dim(self) -> None:
        """Fail early if the classifier head does not match class count."""

        out_features = self.model.backbone.classifier[-1].out_features
        if out_features != self.num_classes:
            raise ValueError(
                "Model output dimension is "
                f"{out_features}, but the dataset has {self.num_classes} classes."
            )
        if self.model.num_classes != self.num_classes:
            raise ValueError(
                "Model.num_classes is "
                f"{self.model.num_classes}, expected {self.num_classes}."
            )

    def _build_optimizer_phase_a(self) -> AdamW:
        return AdamW(
            self.model.backbone.classifier.parameters(),
            lr=self.phase_a_lr,
            weight_decay=self.weight_decay,
        )

    def _build_optimizer_phase_b(self) -> AdamW:
        return AdamW(
            [
                {
                    "params": self.model.backbone.features.parameters(),
                    "lr": self.phase_b_backbone_lr,
                },
                {
                    "params": self.model.backbone.classifier.parameters(),
                    "lr": self.phase_b_classifier_lr,
                },
            ],
            weight_decay=self.weight_decay,
        )

    def _build_scheduler(self, optimizer: AdamW) -> ReduceLROnPlateau:
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        )

    def _learning_rates_text(self) -> str:
        rates = [f"{group['lr']:.8g}" for group in self.optimizer.param_groups]
        return ",".join(rates)

    def _collect_rng_state(self) -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }

    def _restore_rng_state(self, rng_state: dict[str, Any]) -> None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])

    def _build_checkpoint(self) -> dict[str, Any]:
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": self.completed_epoch,
            "phase": self.phase,
            "phase_a_epochs": self.phase_a_epochs,
            "phase_b_epochs": self.phase_b_epochs,
            "best_val_macro_f1": self.best_val_macro_f1,
            "epochs_without_improvement": self.epochs_without_improvement,
            "class_names": self.class_names,
            "class_to_idx": self.class_to_idx,
            "num_classes": self.num_classes,
            "features_frozen": self.features_frozen,
            "rng_state": self._collect_rng_state(),
            "config": self.config,
        }

    def save_checkpoint(self, path: Path) -> None:
        """Write a full resumable checkpoint atomically."""

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(self._build_checkpoint(), tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    @staticmethod
    def _validate_checkpoint_int(
        name: str,
        value: Any,
        *,
        min_value: int = 0,
    ) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise CheckpointError(
                f"Checkpoint field '{name}' must be an integer, got {value!r}. Resume aborted."
            )
        parsed = int(value)
        if parsed < min_value:
            raise CheckpointError(
                f"Checkpoint field '{name}' must be >= {min_value}, got {parsed}. Resume aborted."
            )
        return parsed

    @staticmethod
    def _validate_checkpoint_float(
        name: str,
        value: Any,
        *,
        allow_negative: bool = False,
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise CheckpointError(
                f"Checkpoint field '{name}' must be a finite number, got {value!r}. Resume aborted."
            )
        parsed = float(value)
        if not math.isfinite(parsed):
            raise CheckpointError(
                f"Checkpoint field '{name}' must be finite, got {value!r}. Resume aborted."
            )
        if not allow_negative and parsed < 0.0:
            raise CheckpointError(
                f"Checkpoint field '{name}' must be non-negative, got {parsed}. Resume aborted."
            )
        return parsed

    def _expected_optimizer_group_sizes(self, phase: str) -> list[int]:
        if phase == PHASE_A:
            return [sum(1 for _ in self.model.backbone.classifier.parameters())]
        if phase == PHASE_B:
            return [
                sum(1 for _ in self.model.backbone.features.parameters()),
                sum(1 for _ in self.model.backbone.classifier.parameters()),
            ]
        raise CheckpointError(
            f"Checkpoint has invalid phase {phase!r}; expected 'A' or 'B'. Resume aborted."
        )

    def _extract_saved_hyperparams(
        self,
        checkpoint: dict[str, Any],
    ) -> dict[str, int | float]:
        saved_config = checkpoint.get("config")
        config_dict = saved_config if isinstance(saved_config, dict) else {}

        extracted: dict[str, int | float] = {}
        int_specs = (
            ("phase_a_epochs", 0),
            ("phase_b_epochs", 0),
            ("early_stopping_patience", 1),
        )
        float_keys = (
            "phase_a_lr",
            "phase_b_backbone_lr",
            "phase_b_classifier_lr",
            "weight_decay",
        )
        missing: list[str] = []
        raw_ints: dict[str, tuple[Any, int]] = {}
        raw_floats: dict[str, Any] = {}

        for key, min_val in int_specs:
            val = checkpoint.get(key, config_dict.get(key))
            if val is None:
                missing.append(key)
            else:
                raw_ints[key] = (val, min_val)
        for key in float_keys:
            val = checkpoint.get(key, config_dict.get(key))
            if val is None:
                missing.append(key)
            else:
                raw_floats[key] = val

        if missing:
            raise CheckpointError(
                "Checkpoint is missing required training hyperparameter(s): "
                f"{', '.join(missing)}. Resume aborted."
            )

        for key, (val, min_val) in raw_ints.items():
            extracted[key] = self._validate_checkpoint_int(key, val, min_value=min_val)
        for key, val in raw_floats.items():
            extracted[key] = self._validate_checkpoint_float(key, val)
        return extracted

    def load_checkpoint(self, path: Path, *, restore_training_state: bool = True) -> dict[str, Any]:
        """Load a checkpoint with an explicit compatibility check."""

        checkpoint = _safe_torch_load(path, map_location=self.device)
        self._assert_checkpoint_compatible(
            checkpoint,
            restore_training_state=restore_training_state,
        )

        if checkpoint.get("features_frozen", True):
            self.model.freeze_feature_extractor()
            self.features_frozen = True
            self.phase = checkpoint.get("phase", PHASE_A)
            if restore_training_state:
                self.optimizer = self._build_optimizer_phase_a()
        else:
            self.model.unfreeze_feature_extractor()
            self.features_frozen = False
            self.phase = checkpoint.get("phase", PHASE_B)
            if restore_training_state:
                self.optimizer = self._build_optimizer_phase_b()

        self.model.load_state_dict(checkpoint["model_state_dict"])

        if restore_training_state:
            saved_config = checkpoint.get("config")
            if isinstance(saved_config, dict):
                merged_config = dict(saved_config)
                merged_config.update(
                    {
                        "phase_a_epochs": self.phase_a_epochs,
                        "phase_b_epochs": self.phase_b_epochs,
                        "device": str(self.device),
                        "phase_a_lr": self.phase_a_lr,
                        "phase_b_backbone_lr": self.phase_b_backbone_lr,
                        "phase_b_classifier_lr": self.phase_b_classifier_lr,
                        "weight_decay": self.weight_decay,
                        "early_stopping_patience": self.early_stopping_patience,
                        "expected_num_classes": self.num_classes,
                    }
                )
                self.config = merged_config
            self.scheduler = self._build_scheduler(self.optimizer)
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.completed_epoch = int(checkpoint["epoch"])
            self.best_val_macro_f1 = float(checkpoint["best_val_macro_f1"])
            self.epochs_without_improvement = int(
                checkpoint.get("epochs_without_improvement", 0)
            )
            if "rng_state" in checkpoint:
                self._restore_rng_state(checkpoint["rng_state"])

        return checkpoint

    def _assert_checkpoint_compatible(
        self,
        checkpoint: dict[str, Any],
        *,
        restore_training_state: bool = True,
    ) -> None:
        saved_names = list(checkpoint.get("class_names", []))
        saved_mapping = dict(checkpoint.get("class_to_idx", {}))
        saved_count = int(checkpoint.get("num_classes", len(saved_names)))

        if saved_count != self.num_classes or saved_names != self.class_names:
            raise CheckpointError(
                "Checkpoint class names do not match the current dataset. "
                f"Checkpoint has {saved_count} classes; dataset has "
                f"{self.num_classes}. Resume aborted."
            )
        if saved_mapping != self.class_to_idx:
            raise CheckpointError(
                "Checkpoint class-to-index mapping does not match the "
                "current dataset. Resume aborted."
            )

        if not restore_training_state:
            return

        saved_phase = checkpoint.get("phase")
        if saved_phase not in (PHASE_A, PHASE_B):
            raise CheckpointError(
                f"Checkpoint has invalid or missing phase {saved_phase!r}; "
                "expected 'A' or 'B'. Resume aborted."
            )

        saved_frozen = checkpoint.get("features_frozen")
        if not isinstance(saved_frozen, bool):
            raise CheckpointError(
                "Checkpoint has invalid or missing 'features_frozen' flag "
                f"({saved_frozen!r}); expected a boolean. Resume aborted."
            )

        if saved_phase == PHASE_A and not saved_frozen:
            raise CheckpointError(
                "Checkpoint has inconsistent state: phase='A' with "
                "features_frozen=False. Resume aborted."
            )
        if saved_phase == PHASE_B and saved_frozen:
            raise CheckpointError(
                "Checkpoint has inconsistent state: phase='B' with "
                "features_frozen=True. Resume aborted."
            )

        expected_group_sizes = self._expected_optimizer_group_sizes(saved_phase)
        opt_state = checkpoint.get("optimizer_state_dict")
        if not isinstance(opt_state, dict):
            raise CheckpointError(
                "Checkpoint is missing a valid optimizer_state_dict. Resume aborted."
            )
        saved_groups = opt_state.get("param_groups")
        if not isinstance(saved_groups, list):
            raise CheckpointError(
                "Checkpoint optimizer_state_dict is missing a valid param_groups list. "
                "Resume aborted."
            )
        if len(saved_groups) != len(expected_group_sizes):
            raise CheckpointError(
                f"Checkpoint optimizer has {len(saved_groups)} parameter group(s), "
                f"expected {len(expected_group_sizes)} for Phase {saved_phase}."
            )
        for group_idx, (group, expected_param_count) in enumerate(
            zip(saved_groups, expected_group_sizes)
        ):
            if not isinstance(group, dict) or not isinstance(group.get("params"), list):
                raise CheckpointError(
                    f"Checkpoint optimizer parameter group {group_idx} is malformed "
                    "(missing 'params' list). Resume aborted."
                )
            actual_param_count = len(group["params"])
            if actual_param_count != expected_param_count:
                raise CheckpointError(
                    f"Checkpoint optimizer parameter group {group_idx} has "
                    f"{actual_param_count} parameter(s), expected {expected_param_count} "
                    f"for Phase {saved_phase}. Resume aborted."
                )

        saved_hyperparams = self._extract_saved_hyperparams(checkpoint)
        mismatches: list[str] = []
        for key, saved_val in saved_hyperparams.items():
            current_val = getattr(self, key)
            if isinstance(saved_val, float):
                if not math.isclose(float(current_val), saved_val, rel_tol=1e-9, abs_tol=0.0):
                    mismatches.append(f"{key}: checkpoint={saved_val}, current={current_val}")
            elif int(current_val) != int(saved_val):
                mismatches.append(f"{key}: checkpoint={saved_val}, current={current_val}")

        if mismatches:
            details = "; ".join(mismatches)
            raise CheckpointError(
                "Checkpoint training configuration does not match the current run "
                f"({details}). Resume with matching settings to avoid mixing "
                "incompatible configurations."
            )

        saved_epoch = self._validate_checkpoint_int(
            "epoch", checkpoint.get("epoch"), min_value=0
        )
        self._validate_checkpoint_float(
            "best_val_macro_f1",
            checkpoint.get("best_val_macro_f1"),
            allow_negative=True,
        )
        if "epochs_without_improvement" in checkpoint:
            self._validate_checkpoint_int(
                "epochs_without_improvement",
                checkpoint["epochs_without_improvement"],
                min_value=0,
            )

        if saved_phase == PHASE_A and saved_epoch > self.phase_a_epochs:
            raise CheckpointError(
                f"Checkpoint is in Phase A at epoch {saved_epoch}, which exceeds "
                f"phase_a_epochs={self.phase_a_epochs}. Resume aborted."
            )
        if saved_phase == PHASE_B and saved_epoch < self.phase_a_epochs:
            raise CheckpointError(
                f"Checkpoint is in Phase B at epoch {saved_epoch}, before "
                f"phase_a_epochs={self.phase_a_epochs}. Resume aborted."
            )

    def _switch_to_phase_b(self) -> None:
        print("Starting Phase B: unfreezing the feature extractor.")
        self.model.unfreeze_feature_extractor()
        self.features_frozen = False
        self.phase = PHASE_B
        self.optimizer = self._build_optimizer_phase_b()
        self.scheduler = self._build_scheduler(self.optimizer)
        self.epochs_without_improvement = 0

    def train_one_batch(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a single optimisation step. Used by smoke tests and training."""

        self.model.train()
        images = images.to(self.device, non_blocking=False)
        labels = labels.to(self.device, non_blocking=False)

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(images)
        loss = self.criterion(logits, labels)
        loss.backward()
        self.optimizer.step()
        return loss.detach(), logits.detach(), labels.detach()

    def _run_epoch_training(self, epoch: int, total_epochs: int) -> float:
        self.model.train()
        running_loss = 0.0
        seen = 0
        progress = tqdm(
            self.train_loader,
            desc=f"Train {self.phase} {epoch}/{total_epochs}",
            leave=False,
        )
        for images, labels in progress:
            loss, _, batch_labels = self.train_one_batch(images, labels)
            batch_size = int(batch_labels.size(0))
            running_loss += float(loss) * batch_size
            seen += batch_size
            progress.set_postfix(loss=f"{float(loss):.4f}")

        if seen == 0:
            raise RuntimeError("Training epoch completed without samples.")
        return running_loss / seen

    def validate(self) -> tuple[float, dict[str, float]]:
        """Evaluate the validation loader only."""

        self.model.eval()
        running_loss = 0.0
        seen = 0
        true_chunks: list[np.ndarray] = []
        pred_chunks: list[np.ndarray] = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device, non_blocking=False)
                labels = labels.to(self.device, non_blocking=False)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                batch_size = int(labels.size(0))
                running_loss += float(loss.item()) * batch_size
                seen += batch_size
                true_chunks.append(labels.cpu().numpy())
                pred_chunks.append(logits.argmax(dim=1).cpu().numpy())

        if seen == 0:
            raise RuntimeError("Validation completed without samples.")

        y_true = np.concatenate(true_chunks)
        y_pred = np.concatenate(pred_chunks)
        metrics = compute_summary_metrics(y_true, y_pred, self.num_classes)
        return running_loss / seen, metrics

    def evaluate_loader(
        self,
        loader: DataLoader,
    ) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
        """Evaluate an arbitrary loader. Callers must not pass the test set
        until training has finished.
        """

        self.model.eval()
        running_loss = 0.0
        seen = 0
        true_chunks: list[np.ndarray] = []
        pred_chunks: list[np.ndarray] = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device, non_blocking=False)
                labels = labels.to(self.device, non_blocking=False)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                batch_size = int(labels.size(0))
                running_loss += float(loss.item()) * batch_size
                seen += batch_size
                true_chunks.append(labels.cpu().numpy())
                pred_chunks.append(logits.argmax(dim=1).cpu().numpy())

        if seen == 0:
            raise RuntimeError("Evaluation completed without samples.")

        y_true = np.concatenate(true_chunks)
        y_pred = np.concatenate(pred_chunks)
        metrics = compute_summary_metrics(y_true, y_pred, self.num_classes)
        return running_loss / seen, metrics, y_true, y_pred

    def _write_evaluation_reports(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss: float,
        metrics: dict[str, float],
        *,
        metrics_filename: str,
        loss_key: str,
        count_key: str,
    ) -> None:
        """Write classification report, confusion matrix, per-class CSV and JSON."""

        self.report_dir.mkdir(parents=True, exist_ok=True)

        report_frame = compute_classification_report_frame(
            y_true, y_pred, self.class_names
        )
        report_frame.to_csv(self.report_dir / "classification_report.csv")

        confusion_frame = compute_confusion_matrix_frame(
            y_true, y_pred, self.class_names
        )
        confusion_frame.to_csv(self.report_dir / "confusion_matrix.csv")

        per_class = compute_per_class_metrics(
            y_true, y_pred, self.class_names
        )
        per_class.to_csv(
            self.report_dir / "per_class_metrics.csv",
            index=False,
        )

        payload = {
            loss_key: loss,
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "num_classes": self.num_classes,
            count_key: int(len(y_true)),
        }
        with (self.report_dir / metrics_filename).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def save_final_reports(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        test_loss: float,
        test_metrics: dict[str, float],
    ) -> None:
        """Write final held-out test classification report, confusion matrix and JSON."""

        self._write_evaluation_reports(
            y_true,
            y_pred,
            test_loss,
            test_metrics,
            metrics_filename="test_metrics.json",
            loss_key="test_loss",
            count_key="num_test_samples",
        )

    def save_smoke_reports(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        val_loss: float,
        val_metrics: dict[str, float],
    ) -> None:
        """Write smoke-test validation reports without creating test_metrics.json."""

        self._write_evaluation_reports(
            y_true,
            y_pred,
            val_loss,
            val_metrics,
            metrics_filename="smoke_metrics.json",
            loss_key="validation_loss",
            count_key="num_validation_samples",
        )

    def _append_history(self, row: dict[str, Any]) -> None:
        frame = pd.DataFrame([row], columns=HISTORY_COLUMNS)
        header = not self.history_path.exists()
        frame.to_csv(self.history_path, mode="a", header=header, index=False)

    def _reset_history_if_new_run(self) -> None:
        if self.completed_epoch == 0 and self.history_path.exists():
            self.history_path.unlink()

    def fit(self) -> None:
        """Run Phase A then Phase B. Never touches a test loader."""

        total_epochs = self.phase_a_epochs + self.phase_b_epochs
        if total_epochs == 0:
            raise ValueError("No epochs requested.")

        self._reset_history_if_new_run()
        start_epoch = self.completed_epoch + 1

        try:
            for epoch in range(start_epoch, total_epochs + 1):
                if epoch == self.phase_a_epochs + 1 and self.phase != PHASE_B:
                    self._switch_to_phase_b()
                elif epoch <= self.phase_a_epochs:
                    if self.phase == PHASE_B:
                        raise CheckpointError(
                            f"Cannot run epoch {epoch} <= phase_a_epochs="
                            f"{self.phase_a_epochs} while already in Phase B."
                        )
                    if not self.features_frozen:
                        self.model.freeze_feature_extractor()
                        self.features_frozen = True
                    self.phase = PHASE_A

                epoch_started = time.perf_counter()
                train_loss = self._run_epoch_training(epoch, total_epochs)
                val_loss, val_metrics = self.validate()
                self.scheduler.step(val_loss)
                duration = time.perf_counter() - epoch_started

                self.completed_epoch = epoch
                improved = val_metrics["macro_f1"] > self.best_val_macro_f1
                if improved:
                    self.best_val_macro_f1 = val_metrics["macro_f1"]
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(self.best_path)
                    best_note = " * best"
                else:
                    if self.phase == PHASE_B:
                        self.epochs_without_improvement += 1
                    best_note = ""

                self.save_checkpoint(self.last_path)
                self._append_history(
                    {
                        "epoch": epoch,
                        "phase": self.phase,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_accuracy": val_metrics["accuracy"],
                        "val_macro_f1": val_metrics["macro_f1"],
                        "val_precision": val_metrics["macro_precision"],
                        "val_recall": val_metrics["macro_recall"],
                        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                        "learning_rates": self._learning_rates_text(),
                        "epoch_duration_sec": duration,
                    }
                )

                print(
                    f"Phase {self.phase} | Epoch {epoch}/{total_epochs} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_metrics['accuracy']:.4f} | "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
                    f"lr={self._learning_rates_text()} | "
                    f"time={duration:.1f}s{best_note}"
                )

                if (
                    self.phase == PHASE_B
                    and self.epochs_without_improvement >= self.early_stopping_patience
                ):
                    print(
                        "Early stopping: validation Macro-F1 did not improve "
                        f"for {self.early_stopping_patience} Phase B epochs."
                    )
                    break
        except KeyboardInterrupt:
            print("\nTraining interrupted. Saving a resumable last.pt checkpoint.")
            self.save_checkpoint(self.last_path)
            print(f"Saved {self.last_path}. Resume with --resume.")
            raise


def _safe_torch_load(path: Path, map_location: torch.device) -> dict[str, Any]:
    """Load checkpoints in a way that works on the installed PyTorch 2.15."""

    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)

    if not isinstance(payload, dict):
        raise CheckpointError(f"Checkpoint at {path} is not a dictionary.")
    return payload
