"""Hybrid AI routing between Gemini Vision and the 38-class PlantVillage MobileNet classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.api.schemas import (
    HybridDecision,
    ModelPredictionSection,
    TopPredictionItem,
    VisionAssessment,
)

# Exact 14 crops represented in the 38-class PlantVillage checkpoint.
SUPPORTED_CROPS: dict[str, dict[str, Any]] = {
    "apple": {
        "prefixes": ("Apple___",),
        "has_healthy_class": True,
        "aliases": ("apple", "malus domestica"),
    },
    "blueberry": {
        "prefixes": ("Blueberry___",),
        "has_healthy_class": True,
        "has_disease_classes": False,
        "aliases": ("blueberry", "vaccinium"),
    },
    "cherry": {
        "prefixes": ("Cherry_(including_sour)___",),
        "has_healthy_class": True,
        "aliases": ("cherry", "sour cherry", "sweet cherry", "prunus cerasus", "prunus avium"),
    },
    "corn": {
        "prefixes": ("Corn_(maize)___",),
        "has_healthy_class": True,
        "aliases": ("corn", "maize", "zea mays"),
    },
    "grape": {
        "prefixes": ("Grape___",),
        "has_healthy_class": True,
        "aliases": ("grape", "grapevine", "vitis vinifera"),
    },
    "orange": {
        "prefixes": ("Orange___",),
        "has_healthy_class": False,
        "aliases": ("orange", "citrus sinensis", "sweet orange"),
    },
    "peach": {
        "prefixes": ("Peach___",),
        "has_healthy_class": True,
        "aliases": ("peach", "prunus persica"),
    },
    "pepper": {
        "prefixes": ("Pepper,_bell___",),
        "has_healthy_class": True,
        "aliases": ("bell pepper", "sweet pepper", "capsicum annuum"),
    },
    "potato": {
        "prefixes": ("Potato___",),
        "has_healthy_class": True,
        "aliases": ("potato", "solanum tuberosum"),
    },
    "raspberry": {
        "prefixes": ("Raspberry___",),
        "has_healthy_class": True,
        "has_disease_classes": False,
        "aliases": ("raspberry", "rubus"),
    },
    "soybean": {
        "prefixes": ("Soybean___",),
        "has_healthy_class": True,
        "has_disease_classes": False,
        "aliases": ("soybean", "soya", "glycine max"),
    },
    "squash": {
        "prefixes": ("Squash___",),
        "has_healthy_class": False,
        "aliases": ("squash", "zucchini", "pumpkin", "cucurbita"),
    },
    "strawberry": {
        "prefixes": ("Strawberry___",),
        "has_healthy_class": True,
        "aliases": ("strawberry", "fragaria"),
    },
    "tomato": {
        "prefixes": ("Tomato___",),
        "has_healthy_class": True,
        "aliases": ("tomato", "solanum lycopersicum"),
    },
}


@dataclass
class RoutingResult:
    decision: HybridDecision
    model_prediction: ModelPredictionSection


def match_supported_crop(common_name: str, scientific_name: str) -> str | None:
    """Return the canonical PlantVillage crop key if the identified plant is supported."""
    names = (" ".join(scientific_name.casefold().split()[:2]),
             " ".join(common_name.casefold().split()))
    for name in names:
        for crop_key, info in SUPPORTED_CROPS.items():
            if name in info["aliases"]:
                return crop_key
    return None


def should_run_classifier(vision: VisionAssessment | None) -> bool:
    """Run fallback inference without vision, or classify an identified crop leaf."""
    return vision is not None and (
        vision.is_plant_image
        and vision.is_leaf
        and vision.common_name.strip().lower() not in {"", "unknown", "unknown plant", "uncertain"}
        and vision.image_quality != "poor"
        and vision.identification_certainty in {"high", "moderate"}
        and match_supported_crop(vision.common_name, vision.scientific_name) is not None
    )


def _crop_key_from_class_name(class_name: str) -> str | None:
    for crop_key, info in SUPPORTED_CROPS.items():
        for prefix in info["prefixes"]:
            if class_name.startswith(prefix):
                return crop_key
    return None


def _is_class_healthy(class_name: str) -> bool:
    return class_name.lower().endswith("___healthy")


def route_analysis(
    vision: VisionAssessment | None,
    mobilenet_raw: dict[str, Any] | None,
) -> RoutingResult:
    """Decide whether MobileNet applies and reconcile it with Gemini Vision."""

    if vision is None:
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="abstained_uncertain",
                summary="Visual plant evidence could not be verified.",
                explanation="The crop classifier requires verified plant and leaf evidence. Try again for a visual assessment.",
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason="Visual assessment was unavailable.",
                note="Please retry in a moment.",
            ),
        )

    # Stage C1: Non-plant image.
    if not vision.is_plant_image:
        reason = (
            vision.rejection_reason
            or "The image does not appear to show a plant or leaf."
        )
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="abstained_non_plant",
                conflict_detected=False,
                summary="Non-plant or unsuitable image detected.",
                explanation=reason,
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason=reason,
                note="MobileNet abstained because no plant foliage was detected.",
            ),
        )

    # Stage C2: Uncertain species identification or non-leaf/low-quality ambiguity.
    unknown_name = vision.common_name.strip().lower() in {"", "unknown", "unknown plant", "uncertain"}
    if vision.identification_certainty in {"uncertain", "low"} or vision.image_quality == "poor" or unknown_name:
        reason = (
            "Plant species identification is uncertain from this photo, so the 38-class "
            "crop disease classifier abstained to avoid a misleading prediction."
        )
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="abstained_uncertain",
                conflict_detected=False,
                summary="Uncertain identification — classifier abstained.",
                explanation=(
                    f"{reason} Please upload a sharper, well-lit close-up of a single leaf "
                    "and share the plant name if you know it."
                ),
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason=reason,
                note="Classifier abstained due to uncertain plant identification.",
            ),
        )

    # Stage C3: Unsupported plant species (outside PlantVillage 14 crops, e.g., Neem).
    supported_crop = match_supported_crop(vision.common_name, vision.scientific_name)
    if supported_crop is None:
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="general_ai_vision",
                supported_crop=None,
                conflict_detected=False,
                summary=(
                    f"Assessment based on general AI vision for {vision.common_name} "
                    "(outside the 38-class PlantVillage classifier)."
                ),
                explanation=(
                    f"{vision.common_name} is not among the 14 crop species in the trained "
                    "MobileNet dataset, so MobileNet disease predictions are intentionally "
                    "omitted to prevent false classifications."
                ),
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason=(
                    f"'{vision.common_name}' is outside the 14 crops supported by the trained MobileNet model."
                ),
                note="Assessment comes from general AI vision rather than the trained classifier.",
            ),
        )

    if not vision.is_leaf:
        reason = "The trained classifier requires a visible crop leaf."
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="general_ai_vision",
                supported_crop=supported_crop,
                conflict_detected=False,
                summary="Using general AI vision for this plant photo.",
                explanation=reason,
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason=reason,
                note="Upload a close-up of the affected leaf for classifier screening.",
            ),
        )

    # Stage C4: Supported crop — run and cross-check MobileNet against Gemini Vision.
    if mobilenet_raw is None:
        return RoutingResult(
            decision=HybridDecision(
                routing_mode="general_ai_vision",
                supported_crop=supported_crop,
                conflict_detected=False,
                summary="MobileNet classifier was unavailable; using general AI vision.",
                explanation="The trained leaf classifier did not return a result for this image.",
            ),
            model_prediction=ModelPredictionSection(
                applicable=False,
                abstained_reason="Trained classifier unavailable.",
                note="Assessment comes from general AI vision.",
            ),
        )

    pred_class = str(mobilenet_raw["class_name"])
    conf_pct = round(float(mobilenet_raw["confidence"]) * 100, 2)
    top_items = [
        TopPredictionItem(
            class_name=item["class_name"],
            confidence=round(float(item["confidence"]) * 100, 2),
        )
        for item in mobilenet_raw.get("top_predictions", [])
    ]
    pred_crop = _crop_key_from_class_name(pred_class)
    pred_healthy = _is_class_healthy(pred_class)
    crop_info = SUPPORTED_CROPS[supported_crop]

    conflicts: list[str] = []

    if not vision.is_leaf:
        conflicts.append(
            "Gemini did not see a clear isolated leaf, which reduces MobileNet reliability."
        )

    if pred_crop != supported_crop:
        conflicts.append(
            f"Gemini identified {vision.common_name}, whereas MobileNet's top class belongs to '{pred_crop or 'another crop'}'."
        )

    if vision.overall_health == "Appears healthy" and not pred_healthy:
        if not crop_info.get("has_healthy_class", True):
            conflicts.append(
                f"The trained model has no 'healthy' class for {supported_crop}, so it cannot confirm healthy foliage."
            )
        else:
            conflicts.append(
                "Gemini observed healthy-looking foliage, while MobileNet favored a disease class."
            )
    elif vision.overall_health == "Appears unhealthy" and pred_healthy:
        if not crop_info.get("has_disease_classes", True):
            conflicts.append(
                f"The trained model only includes a 'healthy' class for {supported_crop} and cannot classify its diseases."
            )
        else:
            conflicts.append(
                "Gemini observed visible stress/disease symptoms, while MobileNet predicted healthy."
            )

    if conf_pct < 65.0:
        conflicts.append(
            f"MobileNet confidence is modest ({conf_pct:.1f}%), leaving significant uncertainty."
        )

    conflict_detected = len(conflicts) > 0
    if conflict_detected:
        summary = (
            f"Supported crop ({vision.common_name}), but MobileNet and visual observations differ or show uncertainty."
        )
        explanation = " ".join(conflicts) + (
            " Remember that high softmax scores do not guarantee correctness, and supported crops "
            "can also experience nutrient, watering, or pest issues outside the 38 trained classes."
        )
    else:
        summary = (
            f"Hybrid assessment for {vision.common_name}: MobileNet and Gemini Vision are broadly aligned."
        )
        explanation = (
            "MobileNet evaluated the leaf against its 38 trained PlantVillage classes, and Gemini Vision "
            "checked species identity and broader visual symptoms. This remains a screening assessment, "
            "not a confirmed lab diagnosis."
        )

    return RoutingResult(
        decision=HybridDecision(
            routing_mode="hybrid_supported",
            supported_crop=supported_crop,
            conflict_detected=conflict_detected,
            summary=summary,
            explanation=explanation,
        ),
        model_prediction=ModelPredictionSection(
            applicable=True,
            predicted_class=pred_class,
            confidence=conf_pct,
            top_predictions=top_items,
            note=(
                "Trained 38-class PlantVillage MobileNetV3-Small prediction "
                "(not a guaranteed diagnosis)."
            ),
        ),
    )
