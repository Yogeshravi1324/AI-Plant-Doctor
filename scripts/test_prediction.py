
import sys
from pathlib import Path
from PIL import Image

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.classification.predictor import PlantDiseasePredictor


def main():
    # Load the trained model
    print("Loading trained model...")
    predictor = PlantDiseasePredictor()

    print("Model loaded successfully!")
    print("Device:", predictor.device)
    print("Number of classes:", len(predictor.class_names))

    # Path to the test leaf image
    image_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "plantvillage"
        / "PlantVillage-Dataset-master"
        / "data_distribution_for_SVM"
        / "test"
        / "0"
        / "013100cc-af7f-47eb-aaef-d46215549bc6.JPG"
    )

    # Check whether the image exists
    if not image_path.exists():
        raise FileNotFoundError(
            f"Test image not found: {image_path}"
        )

    # Open the image
    print("\nOpening test image...")
    image = Image.open(image_path)

    # Run prediction
    print("Predicting leaf disease...")
    result = predictor.predict(image)

    # Display results
    print("\n========== PREDICTION RESULTS ==========")
    print("Predicted class:", result["class_name"])
    print(
        "Confidence:",
        f'{result["confidence"] * 100:.2f}%'
    )

    print("\nTop 3 predictions:")

    for index, item in enumerate(
        result["top_predictions"], start=1
    ):
        print(
            f'{index}. {item["class_name"]}: '
            f'{item["confidence"] * 100:.2f}%'
        )

    print("\n========================================")


if __name__ == "__main__":
    main()
