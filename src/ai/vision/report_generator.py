"""Unified 20-section plant health report generator (Stage F)."""

from __future__ import annotations

from src.ai.vision.hybrid_router import RoutingResult
from src.api.schemas import (
    GrowingEnvironment,
    ImageQualityInfo,
    PlantIdentificationSection,
    UnifiedHealthReport,
    VisionAssessment,
    WeatherData,
)
from src.knowledge_base.plant_care import (
    PlantCareProfile,
    evaluate_environmental_suitability,
)


def _prettify_class(class_name: str | None) -> str:
    if not class_name:
        return ""
    return class_name.replace("___", " — ").replace("_", " ").strip()


def build_unified_report(
    vision: VisionAssessment | None,
    routing: RoutingResult,
    weather: WeatherData,
    profile: PlantCareProfile,
    image_quality: ImageQualityInfo,
    growing_environment: GrowingEnvironment = "unknown",
    identity: PlantIdentificationSection | None = None,
    gemini_status: str = "unavailable",
    root_zone: str = "unknown",
) -> UnifiedHealthReport:
    """Assemble the complete 20-section UnifiedHealthReport without fabricating data."""

    common_name = vision.common_name if vision else profile.display_name
    scientific_name = vision.scientific_name if vision else "Uncertain"
    certainty = vision.identification_certainty if vision else "uncertain"

    if identity and identity.comparison == "disagreement":
        certainty = "uncertain"

    if vision is not None:
        overall_health = vision.overall_health
    else:
        overall_health = "Inconclusive"

    if vision is not None and not vision.is_plant_image:
        overall_health = "Inconclusive"

    suitability = evaluate_environmental_suitability(
        profile=profile,
        vision=vision,
        root_zone=root_zone,
        weather=weather,
        growing_environment=growing_environment,
    )

    if profile.key == "tomato":
        suitability["cultivation_reference"] = {
            "source": "University of Minnesota Extension",
            "url": "https://extension.umn.edu/vegetables/growing-tomatoes",
            "guidance": "Full sun and a frost-free season. Soil pH guide 5.5–7. Use a soil test before adjusting nutrients.",
        }
    if profile.key == "mango":
        suitability["cultivation_reference"] = {
            "source": "University of Florida IFAS Extension",
            "url": "https://ask.ifas.ufl.edu/publication/MG216",
            "guidance": "Choose full sun and free drainage. Established trees generally need less irrigation than newly planted trees, especially during the rainy season.",
        }
    visible_symptoms = vision.visible_symptoms if vision else []
    observed_evidence = vision.observed_evidence if vision else []
    suspected_causes = vision.suspected_causes if vision else []
    possible_conditions = list(vision.possible_conditions) if vision else []
    non_disease_factors = list(vision.non_disease_factors) if vision else []

    if (
        routing.model_prediction.applicable
        and not routing.decision.conflict_detected
        and routing.model_prediction.predicted_class
        and not routing.model_prediction.predicted_class.lower().endswith("___healthy")
    ):
        pretty_pred = _prettify_class(routing.model_prediction.predicted_class)
        if pretty_pred and pretty_pred not in possible_conditions:
            possible_conditions.insert(0, f"Classifier match: {pretty_pred}")

    possible_diseases_or_problems = possible_conditions + [
        f"Abiotic / non-disease factor: {item}" for item in non_disease_factors
    ]
    if not possible_diseases_or_problems and overall_health == "Appears healthy":
        possible_diseases_or_problems = ["No obvious disease or major stress pattern observed in this photo."]

    possible_causes = suspected_causes or non_disease_factors or (
        ["No active problem identified from the visible foliage."]
        if overall_health == "Appears healthy"
        else ["Exact cause cannot be confirmed from a single photograph alone."]
    )

    severity_level = vision.severity if vision else "undetermined"
    severity_note = (
        "No visible lesions or damage observed."
        if severity_level == "none"
        else "Severity reflects only the visible portion of the plant in this photo, not the whole plant."
    )

    watering_recs = [profile.watering]
    if growing_environment == "outdoor" and weather.status == "available" and weather.recent_rainfall_mm and weather.recent_rainfall_mm > 2.0:
        watering_recs.append(
            "Recent outdoor rainfall was detected; check root-zone moisture before adding water to outdoor plants."
        )
    watering_recs.append(
        "Always check soil moisture directly in the pot or root zone—weather data never measures pot moisture."
    )

    sunlight_recs = [profile.sunlight]
    if growing_environment == "outdoor" and weather.status == "available" and weather.solar_radiation_wm2 is not None and weather.solar_radiation_wm2 > 750:
        sunlight_recs.append(
            "Current solar radiation is intense; provide light afternoon shade for sensitive or recently repotted plants."
        )

    humidity_recs = [profile.humidity_note]
    if growing_environment == "outdoor" and weather.status == "available" and weather.relative_humidity_pct is not None and weather.relative_humidity_pct > 80:
        humidity_recs.append(
            "High ambient humidity slows leaf drying; improve air circulation and water early in the day."
        )

    soil_recs = [profile.soil_drainage]
    nutrient_recs = [profile.nutrients]

    treatment_recs: list[str] = []
    if overall_health == "Appears healthy":
        treatment_recs.append("No disease treatment is indicated. Continue routine care and observation.")
    elif overall_health == "Inconclusive":
        treatment_recs.append(
            "Hold off on chemical or targeted treatments until a clearer photo or species confirmation is available."
        )
    else:
        evidence_text = " ".join(visible_symptoms + observed_evidence).casefold()
        if any(word in evidence_text for word in ("spot", "lesion", "mold", "mildew")):
            treatment_recs.append("Visible marks warrant a closer inspection. Check both leaf surfaces and monitor spread before choosing a treatment.")
        elif any(word in evidence_text for word in ("insect", "pest", "mite", "webbing")):
            treatment_recs.append("Inspect the affected area with magnification and identify any pest before choosing a control.")
        else:
            treatment_recs.append("Check placement, recent care changes and root-zone moisture before treating the visible stress.")
        treatment_recs.append("Seek local diagnostic advice if damage spreads or new growth declines.")

    prevention_recs = [
        "Water at the base in the morning so foliage dries quickly.",
        "Maintain good spacing and airflow around leaves.",
        "Inspect both upper and lower leaf surfaces weekly for early spots or pests.",
        "Use clean pruning tools and well-draining soil.",
    ]

    monitoring_recs = [
        "Take a follow-up photo in 3–5 days under similar daylight to check whether spots or yellowing are spreading.",
        "Check new growth specifically—healthy new leaves indicate recovery, while symptoms on new shoots suggest ongoing stress.",
        "Inspect stems, leaf undersides, and soil surface for insects or root-zone wetness.",
    ]

    limitations: list[str] = []
    if vision and vision.uncertainty:
        limitations.append(vision.uncertainty)
    limitations.extend([
        "A single photograph cannot prove the entire plant, roots, or soil are healthy.",
        "Visual AI and the 38-class MobileNet model provide screening guidance, not a confirmed laboratory diagnosis.",
    ])
    if image_quality.warnings:
        limitations.extend(image_quality.warnings)
    if routing.decision.conflict_detected:
        limitations.append(routing.decision.explanation)

    additional_questions = (
        vision.additional_questions
        if vision and vision.additional_questions
        else [
            "How often do you water, and does the top 3 cm of soil feel dry or wet right now?",
            "Is the plant indoors, on a balcony, or outdoors in full sun?",
            "Are the symptoms on older lower leaves, new top growth, or across the whole plant?",
        ]
    )

    return UnifiedHealthReport(
        plant_identification=identity or PlantIdentificationSection(
            common_name=common_name,
            scientific_name=scientific_name,
        ),
        identification_certainty=certainty,
        overall_health_assessment=overall_health,
        model_prediction=routing.model_prediction,
        visible_symptoms_and_evidence={
            "visible_symptoms": visible_symptoms,
            "observed_evidence": observed_evidence,
        },
        possible_diseases_or_problems=possible_diseases_or_problems,
        possible_causes=possible_causes,
        severity_assessment={
            "level": severity_level,
            "note": severity_note,
        },
        current_environmental_conditions=weather,
        environmental_suitability=suitability,
        watering_recommendations=watering_recs,
        service_status={
            "Pl@ntNet": identity.plantnet.status if identity else "skipped",
            "Gemini": f"available ({vision.model_used})" if vision and vision.model_used else gemini_status,
            "MobileNet": "available" if routing.model_prediction.applicable else "abstained",
            "Open-Meteo": weather.status,
        },
        temperature_considerations=[
            f"Approximate care-profile range: {profile.temp_min_c:g}-{profile.temp_max_c:g} C." if profile.known else "Species-specific range unavailable.",
            "Measure the temperature near indoor or sheltered plants directly. Weather is an outdoor estimate.",
        ],
        sunlight_recommendations=sunlight_recs,
        humidity_considerations=humidity_recs,
        soil_and_drainage_advice=soil_recs,
        nutrient_considerations=nutrient_recs,
        treatment_recommendations=treatment_recs,
        prevention_and_maintenance=prevention_recs,
        monitoring_and_follow_up=monitoring_recs,
        limitations_and_uncertainty=limitations,
        additional_questions=additional_questions,
    )
