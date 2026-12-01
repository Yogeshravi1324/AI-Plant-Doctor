
"""Leaf disease classifier built on MobileNetV3-Small.

This module defines the Phase 1 leaf disease architecture only. It is
compatible with the 224x224 RGB tensors produced by
``src.ai.classification.dataset`` and does not perform training.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


# Matches the 38 PlantVillage color classes used by dataset.py.
NUM_CLASSES = 38


class LeafDiseaseClassifier(nn.Module):
    """Transfer-learning classifier for PlantVillage leaf diseases.

    MobileNetV3-Small is loaded with ImageNet weights. The final linear
    layer of the classifier head is replaced so the model predicts
    ``num_classes`` logits. The convolutional feature extractor can be
    frozen or unfrozen independently of the classifier head.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_features: bool = False,
    ) -> None:
        super().__init__()

        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        self.backbone = mobilenet_v3_small(weights=weights)

        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)

        self.num_classes = num_classes
        self.features_frozen = False

        if freeze_features:
            self.freeze_feature_extractor()

    def freeze_feature_extractor(self) -> None:
        """Stop gradient updates and freeze BatchNorm stats in features."""

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = False
        self.features_frozen = True
        self.backbone.features.eval()

    def unfreeze_feature_extractor(self) -> None:
        """Resume gradient updates in the convolutional feature extractor."""

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = True
        self.features_frozen = False
        self.backbone.features.train(self.training)

    def train(self, mode: bool = True) -> LeafDiseaseClassifier:
        """Set training mode while keeping frozen features in eval mode."""

        super().train(mode)
        if mode and self.features_frozen:
            self.backbone.features.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits.

        Args:
            x: Image batch with shape ``[batch_size, 3, 224, 224]``.

        Returns:
            Tensor of shape ``[batch_size, num_classes]``.
        """

        return self.backbone(x)


def create_leaf_disease_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_features: bool = False,
) -> LeafDiseaseClassifier:
    """Construct a MobileNetV3-Small leaf disease classifier.

    Args:
        num_classes: Number of output classes. Defaults to 38.
        pretrained: If True, load ImageNet pretrained weights.
        freeze_features: If True, freeze the feature extractor.

    Returns:
        An untrained ``LeafDiseaseClassifier`` ready for later training.
    """

    return LeafDiseaseClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_features=freeze_features,
    )
