"""Validated Pydantic schemas for AI Plant Doctor API and internal pipeline."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


HealthCategory = Literal[
    "Appears healthy",
    "Possible stress",
    "Appears unhealthy",
    "Inconclusive",
]

CertaintyLevel = Literal["high", "moderate", "low", "uncertain"]
SeverityLevel = Literal["none", "mild", "moderate", "severe", "undetermined"]
GrowingEnvironment = Literal["outdoor", "indoor", "unknown"]
RoutingMode = Literal[
    "hybrid_supported",
    "general_ai_vision",
    "abstained_uncertain",
    "abstained_non_plant",
    "mobilenet_fallback_only",
]


class SensorReading(BaseModel):
    """Reserved schema for future physical sensor (e.g., ESP32) readings."""

    soil_moisture_pct: float | None = Field(default=None, ge=0, le=100)
    ambient_temp_c: float | None = Field(default=None, ge=-40, le=80)
    ambient_humidity_pct: float | None = Field(default=None, ge=0, le=100)
    light_lux: float | None = Field(default=None, ge=0)
    source: str | None = None


class ImageQualityInfo(BaseModel):
    width: int
    height: int
    format: str
    quality_status: Literal["good", "fair", "poor"]
    warnings: list[str] = Field(default_factory=list)


class VisionAssessment(BaseModel):
    model_used: str | None = None
    is_plant_image: bool
    is_leaf: bool
    rejection_reason: str | None = None
    image_quality: Literal["good", "fair", "poor"] = "fair"
    quality_notes: list[str] = Field(default_factory=list)
    common_name: str = "Unknown"
    scientific_name: str = "Unknown"
    identification_certainty: CertaintyLevel = "uncertain"
    overall_health: HealthCategory = "Inconclusive"
    severity: SeverityLevel = "undetermined"
    visible_symptoms: list[str] = Field(default_factory=list)
    observed_evidence: list[str] = Field(default_factory=list)
    suspected_causes: list[str] = Field(default_factory=list)
    possible_conditions: list[str] = Field(default_factory=list)
    non_disease_factors: list[str] = Field(default_factory=list)
    assessment: str = ""
    uncertainty: str = ""
    additional_questions: list[str] = Field(default_factory=list)


class TopPredictionItem(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=100.0)


class ModelPredictionSection(BaseModel):
    applicable: bool
    abstained_reason: str | None = None
    predicted_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    top_predictions: list[TopPredictionItem] = Field(default_factory=list)
    note: str


class HybridDecision(BaseModel):
    routing_mode: RoutingMode
    supported_crop: str | None = None
    conflict_detected: bool = False
    summary: str
    explanation: str


class ForecastSummary(BaseModel):
    next_24h_temp_min_c: float | None = None
    next_24h_temp_max_c: float | None = None
    next_24h_precip_prob_max_pct: float | None = None
    next_24h_precip_sum_mm: float | None = None


class WeatherData(BaseModel):
    apparent_temperature_c: float | None = None
    daily_min_c: float | None = None
    daily_max_c: float | None = None
    sunshine_hours: float | None = None
    uv_index: float | None = None
    rain_previous_24h_mm: float | None = None
    hourly_temperature: list[tuple[str, float]] = Field(default_factory=list)
    status: Literal["available", "unavailable", "skipped"] = "skipped"
    reason: str | None = None
    growing_environment: GrowingEnvironment = "unknown"
    temperature_c: float | None = None
    relative_humidity_pct: float | None = None
    recent_rainfall_mm: float | None = None
    precipitation_probability_pct: float | None = None
    wind_speed_kmh: float | None = None
    solar_radiation_wm2: float | None = None
    evapotranspiration_mm: float | None = None
    weather_summary: str | None = None
    forecast: ForecastSummary | None = None
    timestamp: str | None = None
    timezone: str | None = None
    attribution: str = "Weather data by Open-Meteo.com"


class IdentificationCandidate(BaseModel):
    scientific_name: str
    common_names: list[str] = Field(default_factory=list)
    score: float = Field(ge=0, le=1)


class PlantNetEvidence(BaseModel):
    status: Literal["available", "no_match", "unavailable", "quota_exhausted", "not_configured", "skipped"] = "skipped"
    candidates: list[IdentificationCandidate] = Field(default_factory=list)


class PlantIdentificationSection(BaseModel):
    common_name: str
    scientific_name: str


    comparison: Literal["agreement", "disagreement", "unconfirmed"] = "unconfirmed"
    contributors: list[str] = Field(default_factory=list)
    gemini_scientific_name: str | None = None
    plantnet: PlantNetEvidence = Field(default_factory=PlantNetEvidence)


class UnifiedHealthReport(BaseModel):
    """20-section structured plant health report (Stage F)."""

    plant_identification: PlantIdentificationSection
    identification_certainty: CertaintyLevel
    overall_health_assessment: HealthCategory
    model_prediction: ModelPredictionSection
    visible_symptoms_and_evidence: dict[str, list[str]]
    possible_diseases_or_problems: list[str]
    possible_causes: list[str]
    severity_assessment: dict[str, str]
    current_environmental_conditions: WeatherData
    environmental_suitability: dict[str, Any]
    watering_recommendations: list[str]
    service_status: dict[str, str] = Field(default_factory=dict)
    temperature_considerations: list[str] = Field(default_factory=list)
    sunlight_recommendations: list[str]
    humidity_considerations: list[str]
    soil_and_drainage_advice: list[str]
    nutrient_considerations: list[str]
    treatment_recommendations: list[str]
    prevention_and_maintenance: list[str]
    monitoring_and_follow_up: list[str]
    limitations_and_uncertainty: list[str]
    additional_questions: list[str]


class AnalyzeResponse(BaseModel):
    success: bool
    image_rejected: bool = False
    rejection_reason: str | None = None
    image_quality: ImageQualityInfo
    gemini_status: Literal["available", "unavailable"]
    hybrid_decision: HybridDecision
    report: UnifiedHealthReport
    # Legacy/convenience fields for existing clients
    predicted_class: str | None = None
    confidence: float | None = None
    top_predictions: list[TopPredictionItem] = Field(default_factory=list)
    comparison: str


class ChatMessageItem(BaseModel):
    role: Literal["user", "model"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    plant_context: dict[str, Any] | None = None
    history: list[ChatMessageItem] = Field(default_factory=list, max_length=10)


class ChatResponse(BaseModel):
    success: bool
    reply: str
    model_used: str | None = None


class WeatherQueryResponse(BaseModel):
    success: bool
    weather: WeatherData
