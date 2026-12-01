"""Reconcile independent identification evidence without combining scores."""
from src.ai.vision.plantnet import scientific_key
from src.api.schemas import PlantIdentificationSection, PlantNetEvidence, VisionAssessment


def reconcile(vision: VisionAssessment | None, plantnet: PlantNetEvidence) -> PlantIdentificationSection:
    visual = vision if vision and vision.is_plant_image else None
    visual_name = visual.scientific_name if visual else None
    contributors = ["Gemini"] if visual else []
    comparison = "unconfirmed"
    common = visual.common_name if visual else "Unknown plant"
    scientific = visual_name or "Uncertain"
    if plantnet.candidates:
        contributors.append("Pl@ntNet")
        primary = plantnet.candidates[0]
        gemini_key = scientific_key(visual_name or "")
        # This threshold gates comparisons. It does not represent a calibrated probability.
        if (visual and primary.score >= 0.5 and len(gemini_key.split()) == 2
                and visual.identification_certainty in {"high", "moderate"}):
            comparison = "agreement" if gemini_key == scientific_key(primary.scientific_name) else "disagreement"
        if visual is None or visual.identification_certainty in {"uncertain", "low"}:
            if primary.score >= 0.5:
                scientific = primary.scientific_name
                common = next(iter(primary.common_names), scientific)
    return PlantIdentificationSection(
        common_name=common, scientific_name=scientific, comparison=comparison,
        contributors=contributors, gemini_scientific_name=visual_name, plantnet=plantnet,
    )
