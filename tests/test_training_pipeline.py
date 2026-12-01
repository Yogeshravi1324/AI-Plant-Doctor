"""Focused unit tests for the Phase 1 leaf disease training pipeline."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for path in (SRC_ROOT, SCRIPTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_leaf_disease  # noqa: E402
from ai.classification.model import LeafDiseaseClassifier  # noqa: E402
from ai.classification.trainer import (  # noqa: E402
    EXPECTED_NUM_CLASSES,
    PHASE_A,
    PHASE_B,
    CheckpointError,
    LeafDiseaseTrainer,
)


def _make_synthetic_loaders(
    num_samples: int = 8,
    batch_size: int = 4,
) -> tuple[DataLoader, DataLoader, torch.Tensor, list[str]]:
    torch.manual_seed(0)
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.arange(num_samples) % EXPECTED_NUM_CLASSES
    dataset = TensorDataset(images, labels)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    class_weights = torch.ones(EXPECTED_NUM_CLASSES, dtype=torch.float32)
    class_names = [f"class_{i:02d}" for i in range(EXPECTED_NUM_CLASSES)]
    return train_loader, val_loader, class_weights, class_names


def _make_trainer(
    tmp_path: Path,
    *,
    phase_a_epochs: int = 2,
    phase_b_epochs: int = 2,
    phase_a_lr: float = 1e-3,
    phase_b_backbone_lr: float = 3e-5,
    phase_b_classifier_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
) -> LeafDiseaseTrainer:
    train_loader, val_loader, class_weights, class_names = _make_synthetic_loaders()
    model = LeafDiseaseClassifier(
        num_classes=EXPECTED_NUM_CLASSES,
        pretrained=False,
        freeze_features=True,
    )
    return LeafDiseaseTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        class_names=class_names,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path / "checkpoints",
        report_dir=tmp_path / "reports",
        phase_a_epochs=phase_a_epochs,
        phase_b_epochs=phase_b_epochs,
        phase_a_lr=phase_a_lr,
        phase_b_backbone_lr=phase_b_backbone_lr,
        phase_b_classifier_lr=phase_b_classifier_lr,
        weight_decay=weight_decay,
        early_stopping_patience=early_stopping_patience,
    )


def _feature_batchnorms(model: LeafDiseaseClassifier) -> list[nn.BatchNorm2d]:
    return [
        module
        for module in model.backbone.features.modules()
        if isinstance(module, nn.BatchNorm2d)
    ]


def test_phase_a_keeps_feature_batchnorm_frozen_and_phase_b_enables_train(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path, phase_a_epochs=1, phase_b_epochs=1)
    bns = _feature_batchnorms(trainer.model)
    assert bns, "Expected BatchNorm2d layers in MobileNetV3-Small features."

    initial_means = [bn.running_mean.clone() for bn in bns]
    initial_vars = [bn.running_var.clone() for bn in bns]

    # Calling model.train() during Phase A must keep features in eval mode
    # while keeping the classifier head in train mode.
    trainer.model.train()
    assert not trainer.model.backbone.features.training
    assert trainer.model.backbone.classifier.training
    assert all(not bn.training for bn in bns)

    images, labels = next(iter(trainer.train_loader))
    trainer.train_one_batch(images, labels)

    assert all(not bn.training for bn in bns)
    assert trainer.model.backbone.classifier.training
    for bn, prev_mean, prev_var in zip(bns, initial_means, initial_vars):
        assert torch.equal(bn.running_mean, prev_mean)
        assert torch.equal(bn.running_var, prev_var)

    # Switching to Phase B must allow features and BatchNorms to enter train mode.
    trainer._switch_to_phase_b()
    trainer.model.train()
    assert trainer.model.backbone.features.training
    assert trainer.model.backbone.classifier.training
    assert all(bn.training for bn in bns)

    trainer.train_one_batch(images, labels)
    assert any(
        not torch.equal(bn.running_mean, prev_mean)
        for bn, prev_mean in zip(bns, initial_means)
    )


def test_resume_phase_a_and_phase_b_checkpoints_and_reject_mismatch(tmp_path: Path) -> None:
    # Train 1 epoch of Phase A (out of 2), save last.pt, then resume and finish.
    trainer_a = _make_trainer(tmp_path / "run1", phase_a_epochs=2, phase_b_epochs=1)
    # Run only epoch 1 by temporarily limiting phase_b_epochs? Instead, run 1 epoch via fit
    # with phase_a_epochs=1? No, we want a Phase A checkpoint with phase_a_epochs=2.
    trainer_a.completed_epoch = 1
    trainer_a.phase = PHASE_A
    trainer_a.features_frozen = True
    trainer_a.save_checkpoint(trainer_a.last_path)

    # Mismatched phase_a_epochs must raise CheckpointError.
    mismatched = _make_trainer(tmp_path / "run1", phase_a_epochs=1, phase_b_epochs=2)
    with pytest.raises(CheckpointError, match="phase_a_epochs"):
        mismatched.load_checkpoint(trainer_a.last_path)

    # Matching phase_a_epochs resumes in Phase A and transitions to Phase B at epoch 3.
    resumed_a = _make_trainer(tmp_path / "run1", phase_a_epochs=2, phase_b_epochs=1)
    resumed_a.load_checkpoint(trainer_a.last_path)
    assert resumed_a.phase == PHASE_A
    assert resumed_a.features_frozen is True
    assert len(resumed_a.optimizer.param_groups) == 1
    resumed_a.fit()
    assert resumed_a.completed_epoch == 3
    assert resumed_a.phase == PHASE_B
    assert resumed_a.features_frozen is False
    assert len(resumed_a.optimizer.param_groups) == 2

    # Resuming a Phase B checkpoint must keep it unfrozen with 2 param groups.
    resumed_b = _make_trainer(tmp_path / "run1", phase_a_epochs=2, phase_b_epochs=1)
    resumed_b.load_checkpoint(resumed_a.last_path)
    assert resumed_b.phase == PHASE_B
    assert resumed_b.features_frozen is False
    assert len(resumed_b.optimizer.param_groups) == 2

    # Resuming with different phase_b_epochs or different Phase B learning rates must fail.
    diff_phase_b = _make_trainer(tmp_path / "run1", phase_a_epochs=2, phase_b_epochs=5)
    with pytest.raises(CheckpointError, match="phase_b_epochs"):
        diff_phase_b.load_checkpoint(trainer_a.last_path)

    diff_phase_b_lr = _make_trainer(
        tmp_path / "run1",
        phase_a_epochs=2,
        phase_b_epochs=1,
        phase_b_backbone_lr=1e-5,
        phase_b_classifier_lr=5e-4,
    )
    with pytest.raises(CheckpointError, match="phase_b_backbone_lr"):
        diff_phase_b_lr.load_checkpoint(trainer_a.last_path)


def test_load_checkpoint_strict_hyperparameter_compatibility(tmp_path: Path) -> None:
    saved_trainer = _make_trainer(
        tmp_path,
        phase_a_epochs=2,
        phase_b_epochs=3,
        phase_a_lr=5e-4,
        phase_b_backbone_lr=1e-5,
        phase_b_classifier_lr=2e-4,
        weight_decay=2e-4,
        early_stopping_patience=3,
    )
    saved_trainer.completed_epoch = 1
    saved_trainer.save_checkpoint(saved_trainer.last_path)

    # Matching hyperparameters must load cleanly.
    matching = _make_trainer(
        tmp_path,
        phase_a_epochs=2,
        phase_b_epochs=3,
        phase_a_lr=5e-4,
        phase_b_backbone_lr=1e-5,
        phase_b_classifier_lr=2e-4,
        weight_decay=2e-4,
        early_stopping_patience=3,
    )
    matching.load_checkpoint(saved_trainer.last_path)
    assert matching.completed_epoch == 1
    assert matching.phase == PHASE_A
    assert matching.optimizer.param_groups[0]["lr"] == 5e-4
    assert matching.optimizer.param_groups[0]["weight_decay"] == 2e-4

    # Mismatches on phase_a_lr, phase_b_classifier_lr, weight_decay, and
    # early_stopping_patience must all be rejected with CheckpointError.
    mismatch_cases = [
        ("phase_a_lr", {"phase_a_lr": 1e-3}),
        ("phase_b_classifier_lr", {"phase_b_classifier_lr": 1e-3}),
        ("weight_decay", {"weight_decay": 1e-5}),
        ("early_stopping_patience", {"early_stopping_patience": 10}),
    ]
    for field_name, overrides in mismatch_cases:
        kwargs = {
            "phase_a_epochs": 2,
            "phase_b_epochs": 3,
            "phase_a_lr": 5e-4,
            "phase_b_backbone_lr": 1e-5,
            "phase_b_classifier_lr": 2e-4,
            "weight_decay": 2e-4,
            "early_stopping_patience": 3,
            **overrides,
        }
        mismatched = _make_trainer(tmp_path, **kwargs)
        with pytest.raises(CheckpointError, match=field_name):
            mismatched.load_checkpoint(saved_trainer.last_path)

    # Missing required hyperparameters in a resumable checkpoint must raise CheckpointError.
    base_ckpt = torch.load(saved_trainer.last_path, map_location="cpu", weights_only=False)
    for missing_key in (
        "phase_a_epochs",
        "phase_b_epochs",
        "phase_a_lr",
        "phase_b_backbone_lr",
        "phase_b_classifier_lr",
        "weight_decay",
        "early_stopping_patience",
    ):
        incomplete = dict(base_ckpt)
        incomplete.pop(missing_key, None)
        incomplete["config"] = {
            k: v for k, v in base_ckpt["config"].items() if k != missing_key
        }
        bad_path = tmp_path / f"missing_{missing_key}.pt"
        torch.save(incomplete, bad_path)
        with pytest.raises(CheckpointError, match=missing_key):
            matching.load_checkpoint(bad_path)

    # Invalid optimizer param-group count must fail before mutating model/trainer state.
    bad_opt_ckpt = copy.deepcopy(base_ckpt)
    bad_opt_ckpt["optimizer_state_dict"] = {"state": {}, "param_groups": [{}, {}]}
    bad_opt_ckpt["epoch"] = 99  # Should not be applied if validation fails first.
    bad_opt_path = tmp_path / "bad_opt.pt"
    torch.save(bad_opt_ckpt, bad_opt_path)
    matching.completed_epoch = 1
    with pytest.raises(CheckpointError, match="parameter group"):
        matching.load_checkpoint(bad_opt_path)
    assert matching.completed_epoch == 1


def _assert_rejected_without_mutation(
    trainer: LeafDiseaseTrainer,
    bad_ckpt: dict,
    ckpt_path: Path,
    match_pattern: str,
) -> None:
    before_weights = {
        name: tensor.clone() for name, tensor in trainer.model.state_dict().items()
    }
    before_phase = trainer.phase
    before_frozen = trainer.features_frozen
    before_epoch = trainer.completed_epoch
    before_best = trainer.best_val_macro_f1
    before_patience_count = trainer.epochs_without_improvement
    before_config = dict(trainer.config)
    before_lr = trainer.optimizer.param_groups[0]["lr"]

    torch.save(bad_ckpt, ckpt_path)
    with pytest.raises(CheckpointError, match=match_pattern):
        trainer.load_checkpoint(ckpt_path)

    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, before_weights[name]), f"Model tensor {name} mutated"
    assert trainer.phase == before_phase
    assert trainer.features_frozen == before_frozen
    assert trainer.completed_epoch == before_epoch
    assert trainer.best_val_macro_f1 == before_best
    assert trainer.epochs_without_improvement == before_patience_count
    assert trainer.config == before_config
    assert trainer.optimizer.param_groups[0]["lr"] == before_lr


def test_checkpoint_rejects_invalid_phase_frozen_optimizer_and_hyperparams_without_mutation(
    tmp_path: Path,
) -> None:
    saved_trainer = _make_trainer(tmp_path / "saved", phase_a_epochs=2, phase_b_epochs=2)
    saved_trainer.completed_epoch = 1
    saved_trainer.save_checkpoint(saved_trainer.last_path)
    base_ckpt = torch.load(saved_trainer.last_path, map_location="cpu", weights_only=False)

    # Create a distinct target trainer with different weights and state to prove no mutation.
    target = _make_trainer(tmp_path / "target", phase_a_epochs=2, phase_b_epochs=2)
    with torch.no_grad():
        for param in target.model.backbone.classifier.parameters():
            param.add_(1.0)
    target.completed_epoch = 1
    target.best_val_macro_f1 = 0.5
    target.epochs_without_improvement = 0

    # 1. Missing and invalid phase.
    for idx, bad_phase in enumerate((None, "C", 1)):
        ckpt = copy.deepcopy(base_ckpt)
        if bad_phase is None:
            ckpt.pop("phase", None)
        else:
            ckpt["phase"] = bad_phase
        _assert_rejected_without_mutation(
            target, ckpt, tmp_path / f"bad_phase_{idx}.pt", "phase"
        )

    # 2. Missing and invalid features_frozen.
    for idx, bad_frozen in enumerate((None, 1, "true")):
        ckpt = copy.deepcopy(base_ckpt)
        if bad_frozen is None:
            ckpt.pop("features_frozen", None)
        else:
            ckpt["features_frozen"] = bad_frozen
        _assert_rejected_without_mutation(
            target, ckpt, tmp_path / f"bad_frozen_{idx}.pt", "features_frozen"
        )

    # 3. Wrong optimizer parameter count within a group (Phase A and Phase B).
    bad_group_a = copy.deepcopy(base_ckpt)
    bad_group_a["optimizer_state_dict"]["param_groups"][0]["params"] = [0]
    _assert_rejected_without_mutation(
        target, bad_group_a, tmp_path / "bad_group_a.pt", "parameter group 0"
    )

    saved_b = _make_trainer(tmp_path / "saved_b", phase_a_epochs=1, phase_b_epochs=2)
    saved_b.completed_epoch = 1
    saved_b._switch_to_phase_b()
    saved_b.completed_epoch = 2
    saved_b.save_checkpoint(saved_b.last_path)
    base_b_ckpt = torch.load(saved_b.last_path, map_location="cpu", weights_only=False)

    target_b = _make_trainer(tmp_path / "target_b", phase_a_epochs=1, phase_b_epochs=2)
    bad_group_b = copy.deepcopy(base_b_ckpt)
    bad_group_b["optimizer_state_dict"]["param_groups"][1]["params"] = [0]
    _assert_rejected_without_mutation(
        target_b, bad_group_b, tmp_path / "bad_group_b.pt", "parameter group 1"
    )

    # 4. NaN and infinite hyperparameters.
    for float_key in (
        "phase_a_lr",
        "phase_b_backbone_lr",
        "phase_b_classifier_lr",
        "weight_decay",
    ):
        for bad_name, bad_val in (
            ("nan", float("nan")),
            ("inf", float("inf")),
            ("ninf", float("-inf")),
        ):
            ckpt = copy.deepcopy(base_ckpt)
            ckpt["config"][float_key] = bad_val
            _assert_rejected_without_mutation(
                target, ckpt, tmp_path / f"{float_key}_{bad_name}.pt", float_key
            )

    # 5. Negative hyperparameters, invalid patience, and non-numeric/bool types.
    invalid_values = [
        ("phase_a_epochs", -1),
        ("phase_b_epochs", -1),
        ("phase_a_lr", -1e-3),
        ("phase_b_backbone_lr", -1e-5),
        ("phase_b_classifier_lr", -1e-4),
        ("weight_decay", -1e-4),
        ("early_stopping_patience", 0),
        ("early_stopping_patience", -2),
        ("phase_a_epochs", True),
        ("phase_a_epochs", "2"),
        ("phase_a_lr", True),
        ("phase_a_lr", "0.001"),
    ]
    for idx, (key, bad_val) in enumerate(invalid_values):
        ckpt = copy.deepcopy(base_ckpt)
        if key in ckpt:
            ckpt[key] = bad_val
        ckpt["config"][key] = bad_val
        _assert_rejected_without_mutation(
            target, ckpt, tmp_path / f"invalid_{key}_{idx}.pt", key
        )


def test_atomic_checkpoint_save_preserves_existing_on_failure(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path)
    trainer.completed_epoch = 1
    trainer.save_checkpoint(trainer.last_path)
    original_bytes = trainer.last_path.read_bytes()

    trainer.completed_epoch = 2
    with patch("ai.classification.trainer.torch.save", side_effect=RuntimeError("disk full")):
        with pytest.raises(RuntimeError, match="disk full"):
            trainer.save_checkpoint(trainer.last_path)

    assert trainer.last_path.read_bytes() == original_bytes
    leftover_tmps = list(trainer.checkpoint_dir.glob("*.tmp"))
    assert leftover_tmps == []


def test_training_configuration_consistency(tmp_path: Path) -> None:
    train_loader, val_loader, class_weights, class_names = _make_synthetic_loaders()
    args = argparse.Namespace(
        phase_a_epochs=2,
        phase_b_epochs=3,
        checkpoint_dir=tmp_path / "ckpt",
        report_dir=tmp_path / "rep",
    )
    with patch(
        "train_leaf_disease.create_leaf_disease_model",
        return_value=LeafDiseaseClassifier(
            num_classes=EXPECTED_NUM_CLASSES,
            pretrained=False,
            freeze_features=True,
        ),
    ):
        trainer = train_leaf_disease.build_trainer(
            args,
            train_loader,
            val_loader,
            class_weights,
            class_names,
            torch.device("cpu"),
        )

    assert trainer.phase_a_lr == trainer.config["phase_a_lr"] == 1e-3
    assert trainer.phase_b_backbone_lr == trainer.config["phase_b_backbone_lr"] == 3e-5
    assert trainer.phase_b_classifier_lr == trainer.config["phase_b_classifier_lr"] == 1e-4
    assert trainer.weight_decay == trainer.config["weight_decay"] == 1e-4
    assert trainer.early_stopping_patience == trainer.config["early_stopping_patience"] == 5
    assert trainer.optimizer.param_groups[0]["lr"] == 1e-3
    assert trainer.optimizer.param_groups[0]["weight_decay"] == 1e-4

    # Custom values must also flow to optimizer and survive checkpoint round-trip.
    custom = _make_trainer(
        tmp_path / "custom",
        phase_a_lr=5e-4,
        phase_b_backbone_lr=1e-5,
        phase_b_classifier_lr=2e-4,
        weight_decay=2e-4,
        early_stopping_patience=3,
    )
    assert custom.optimizer.param_groups[0]["lr"] == 5e-4
    assert custom.optimizer.param_groups[0]["weight_decay"] == 2e-4
    custom.completed_epoch = 2
    custom._switch_to_phase_b()
    assert custom.optimizer.param_groups[0]["lr"] == 1e-5
    assert custom.optimizer.param_groups[1]["lr"] == 2e-4
    custom.save_checkpoint(custom.last_path)

    reloaded = _make_trainer(
        tmp_path / "custom",
        phase_a_lr=5e-4,
        phase_b_backbone_lr=1e-5,
        phase_b_classifier_lr=2e-4,
        weight_decay=2e-4,
        early_stopping_patience=3,
    )
    reloaded.load_checkpoint(custom.last_path)
    assert reloaded.config["early_stopping_patience"] == 3
    assert reloaded.optimizer.param_groups[0]["lr"] == 1e-5
    assert reloaded.optimizer.param_groups[1]["lr"] == 2e-4


def test_smoke_test_validates_all_report_files(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path)
    smoke_dir = tmp_path / "smoke_test"
    train_leaf_disease.run_smoke_tests(
        trainer,
        trainer.train_loader,
        trainer.val_loader,
        smoke_dir,
    )

    report_dir = smoke_dir / "reports"
    for filename in (
        "history.csv",
        "classification_report.csv",
        "confusion_matrix.csv",
        "per_class_metrics.csv",
        "smoke_metrics.json",
    ):
        assert (report_dir / filename).exists(), f"Missing {filename}"
    assert not (report_dir / "test_metrics.json").exists()

    smoke_payload = json.loads((report_dir / "smoke_metrics.json").read_text(encoding="utf-8"))
    assert "validation_loss" in smoke_payload
    assert "num_validation_samples" in smoke_payload
    assert "test_loss" not in smoke_payload
    assert "num_test_samples" not in smoke_payload

    # Genuine final test report format remains intact.
    final_dir = tmp_path / "final_reports"
    trainer.report_dir = final_dir
    trainer.save_final_reports(
        [0, 1],
        [0, 1],
        0.25,
        {
            "accuracy": 1.0,
            "macro_precision": 1.0,
            "macro_recall": 1.0,
            "macro_f1": 1.0,
            "balanced_accuracy": 1.0,
        },
    )
    test_payload = json.loads((final_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert test_payload["test_loss"] == 0.25
    assert test_payload["num_test_samples"] == 2
