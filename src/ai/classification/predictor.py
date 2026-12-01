
"""Inference utilities for the trained PlantVillage leaf disease model."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.ai.classification.model import create_leaf_disease_model


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "leaf_disease" / "best.pt"

IMAGE_SIZE = 224

# Must match the evaluation transforms used during training.
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class PlantDiseasePredictor:
    """Load the trained model and predict leaf disease from an image."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}"
            )

        # Load the trusted checkpoint created by our training script.
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
            )

        self.class_names = checkpoint["class_names"]
        self.class_to_idx = checkpoint["class_to_idx"]
        num_classes = checkpoint["num_classes"]

        if num_classes != 38 or len(self.class_names) != 38:
            raise ValueError("Expected a checkpoint with 38 classes.")

        self.model = create_leaf_disease_model(
            num_classes=num_classes,
            pretrained=False,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        """Predict the disease class for a PIL image."""

        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        image = image.convert("RGB")
        tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)
        tensor = tensor.to(self.device)

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

        confidence, predicted_index = torch.max(probabilities, dim=0)

        top_values, top_indices = torch.topk(
            probabilities,
            k=3,
        )

        top_predictions = [
            {
                "class_name": self.class_names[index],
                "confidence": float(value),
            }
            for value, index in zip(
                top_values.cpu().tolist(),
                top_indices.cpu().tolist(),
            )
        ]

        return {
            "class_name": self.class_names[predicted_index.item()],
            "confidence": float(confidence.item()),
            "top_predictions": top_predictions,
        }
