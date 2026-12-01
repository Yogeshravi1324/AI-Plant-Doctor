
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_image(image_path):
    """Check whether the image exists and has a supported format."""

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported image format.")

    return path


def load_image(image_path):
    """Load an image and convert it from BGR to RGB."""

    path = validate_image(image_path)

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Unable to read image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def resize_image(image, size=(224, 224)):
    """Resize an image to the required dimensions."""

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Invalid image.")

    return cv2.resize(image, size)


def normalize_image(image):
    """Scale pixel values from 0-255 to 0-1."""

    return image.astype(np.float32) / 255.0


def preprocess_image(image_path, size=(224, 224)):
    """Complete image preprocessing pipeline."""

    image = load_image(image_path)
    image = resize_image(image, size)
    image = normalize_image(image)

    return image
