"""Image validation and quality checks for uploaded or captured plant photos."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.api.schemas import ImageQualityInfo

MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIMENSION = 64
MAX_IMAGE_DIMENSION = 8192
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or quality validation."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ValidatedImage:
    image: Image.Image
    quality: ImageQualityInfo


def validate_and_load_image(
    filename: str | None,
    image_bytes: bytes,
) -> ValidatedImage:
    """Validate format, size, integrity, dimensions, and basic visual quality."""

    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported image format. Upload JPG, JPEG, PNG, BMP, or WEBP.",
            status_code=400,
        )

    if not image_bytes:
        raise ImageValidationError(
            "The uploaded image is empty.",
            status_code=400,
        )

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ImageValidationError(
            "Image is too large. Maximum allowed size is 10 MB.",
            status_code=413,
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            img_format = (probe.format or suffix.lstrip(".")).upper()
            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as loaded:
            oriented = ImageOps.exif_transpose(loaded)
            rgb_image = oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Invalid or corrupted image file.",
            status_code=400,
        ) from exc

    width, height = rgb_image.size
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image resolution ({width}x{height}) is too small. "
            f"Please provide an image at least {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels.",
            status_code=400,
        )

    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image resolution ({width}x{height}) exceeds the {MAX_IMAGE_DIMENSION}px limit.",
            status_code=400,
        )

    quality_status, warnings = _assess_basic_quality(rgb_image)

    return ValidatedImage(
        image=rgb_image,
        quality=ImageQualityInfo(
            width=width,
            height=height,
            format=img_format,
            quality_status=quality_status,
            warnings=warnings,
        ),
    )


def _assess_basic_quality(image: Image.Image) -> tuple[str, list[str]]:
    """Run lightweight brightness, contrast, and sharpness checks on CPU."""

    warnings: list[str] = []
    # Downsample for fast, consistent quality estimation.
    thumb = image.copy()
    thumb.thumbnail((256, 256))
    gray = np.asarray(thumb.convert("L"), dtype=np.float32)

    mean_brightness = float(gray.mean())
    std_contrast = float(gray.std())

    if std_contrast < 5.0:
        raise ImageValidationError(
            "The image appears blank or nearly uniform. Please capture or upload a clear photo of a plant.",
            status_code=400,
        )

    if mean_brightness < 35.0:
        warnings.append("Image is very dark; natural daylight improves accuracy.")
    elif mean_brightness > 230.0:
        warnings.append("Image appears overexposed; avoid harsh direct glare.")

    # Simple 2D gradient magnitude as a fast blur proxy.
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    edge_energy = float((np.abs(dx).mean() + np.abs(dy).mean()) / 2.0)

    if edge_energy < 3.0:
        warnings.append("Image appears blurry or low-detail; hold steady and focus on the leaf.")

    if len(warnings) >= 2:
        status = "poor"
    elif len(warnings) == 1:
        status = "fair"
    else:
        status = "good"

    return status, warnings
