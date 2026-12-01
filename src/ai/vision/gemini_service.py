"""Gemini Vision service for intelligent plant identification and visual health assessment."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

from src.api.schemas import VisionAssessment

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_MS = 15000


def model_order(service: str) -> tuple[str, ...]:
    default = GEMINI_MODEL
    primary = os.getenv(f"GEMINI_{service}_MODEL", default).strip() or default
    fallback = os.getenv(f"GEMINI_{service}_FALLBACK", GEMINI_MODEL).strip() or GEMINI_MODEL
    return tuple(dict.fromkeys((primary, fallback)))


class GeminiUnavailable(RuntimeError):
    pass


class ModelFailover:
    def __init__(self, models):
        self.models = models
        self.cooldown = {}

    def run(self, operation):
        for model in self.models:
            if self.cooldown.get(model, 0) > time.monotonic():
                continue
            try:
                return operation(model), model
            except Exception as error:
                code = getattr(error, "code", None)
                logger.warning("Gemini %s failed (%s%s)", model, type(error).__name__,
                               f" HTTP {code}" if isinstance(code, int) else "")
                if code in (400, 401, 403, 404, 429, 502, 503, 504):
                    self.cooldown[model] = time.monotonic() + (300 if code in (401, 403, 404, 429) else 30)
        raise GeminiUnavailable("Gemini models are temporarily unavailable.")


VISION_PROMPT = """
You are an expert botanical and plant-health vision assistant inside AI Plant Doctor.

Examine the supplied image carefully and return a single valid JSON object with these exact keys:
- is_plant_image (boolean): true if the image shows a plant, leaf, stem, flower, fruit, or potted plant; false if it is a non-plant object, person, animal, text screenshot, or unidentifiable scene.
- is_leaf (boolean): true if a plant leaf is clearly visible for foliage inspection.
- rejection_reason (string or null): if is_plant_image is false or image is completely unusable, explain briefly; otherwise null.
- image_quality ("good" | "fair" | "poor"): visual clarity for plant assessment.
- quality_notes (array of strings): brief notes on lighting, blur, framing, or occlusion if any.
- common_name (string): likely common name (e.g., "Neem", "Tomato", "Rose", "Unknown plant"). Support any plant species worldwide, not only crops. If uncertain, say "Unknown plant" or give the broad group (e.g., "Citrus species").
- scientific_name (string): likely scientific name (e.g., "Azadirachta indica", "Solanum lycopersicum"), or "Uncertain" if not reliably identifiable.
- identification_certainty ("high" | "moderate" | "low" | "uncertain"): allow "uncertain" or "low" rather than forcing a species name.
- overall_health ("Appears healthy" | "Possible stress" | "Appears unhealthy" | "Inconclusive"):
  - "Appears healthy": foliage looks vibrant and free of notable lesions, pests, or stress signs.
  - "Possible stress": mild discoloration, slight curling, dry tips, or environmental stress signs without clear severe disease.
  - "Appears unhealthy": clear spots, lesions, wilting, mold/mildew, pest damage, or significant decline.
  - "Inconclusive": non-plant image, too blurry/dark, or insufficient visual detail.
- severity ("none" | "mild" | "moderate" | "severe" | "undetermined"): use "none" if appears healthy, "undetermined" if inconclusive.
- visible_symptoms (array of strings): check specifically for yellowing, brown or black spots, wilting, curling, holes, discoloration, dry edges, possible pest damage, visible fungal or bacterial symptoms, and possible nutrient-related symptoms. Only list symptoms actually visible in the image.
- observed_evidence (array of strings): objective visual details (color, pattern, margin vs interveinal, upper/lower surface).
- suspected_causes (array of strings): tentative explanations separated clearly from observed evidence.
- possible_conditions (array of strings): possible diseases, pests, or abiotic conditions if any; empty list if healthy.
- non_disease_factors (array of strings): e.g., sunburn, underwatering, overwatering, nutrient deficiency, wind/mechanical damage, aging leaf.
- assessment (string): concise plain-language summary of what is visible and what it suggests.
- uncertainty (string): honest explanation of what cannot be confirmed from a single photo (e.g., root health, soil moisture, microscopic pathogens, whole-plant state).
- additional_questions (array of strings): 2-4 helpful follow-up questions about watering, light, soil, or symptom spread.

Strict rules:
- Never invent symptoms that are not visible.
- Never force a species name when uncertain.
- Never claim a photograph proves the entire plant is healthy or confirms a laboratory diagnosis.
- Return valid JSON only, with no markdown fences or extra text.
"""


def _extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _normalize_vision_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor LLM formatting variations before Pydantic validation."""
    data = dict(raw)
    certainty = str(data.get("identification_certainty", "uncertain")).lower().strip()
    if certainty not in {"high", "moderate", "low", "uncertain"}:
        certainty = "uncertain"
    data["identification_certainty"] = certainty

    quality = str(data.get("image_quality", "fair")).lower().strip()
    if quality not in {"good", "fair", "poor"}:
        quality = "fair"
    data["image_quality"] = quality

    health = str(data.get("overall_health", "Inconclusive")).strip()
    health_map = {
        "appears healthy": "Appears healthy",
        "healthy": "Appears healthy",
        "possible stress": "Possible stress",
        "stressed": "Possible stress",
        "appears unhealthy": "Appears unhealthy",
        "unhealthy": "Appears unhealthy",
        "inconclusive": "Inconclusive",
    }
    data["overall_health"] = health_map.get(health.lower(), "Inconclusive")

    severity = str(data.get("severity", "undetermined")).lower().strip()
    if severity not in {"none", "mild", "moderate", "severe", "undetermined"}:
        severity = "undetermined"
    data["severity"] = severity

    list_fields = (
        "quality_notes",
        "visible_symptoms",
        "observed_evidence",
        "suspected_causes",
        "possible_conditions",
        "non_disease_factors",
        "additional_questions",
    )
    for field in list_fields:
        val = data.get(field)
        if val is None:
            data[field] = []
        elif isinstance(val, str):
            data[field] = [val] if val.strip() else []
        elif isinstance(val, list):
            data[field] = [str(item).strip() for item in val if str(item).strip()]
        else:
            data[field] = []

    for str_field, default in (
        ("common_name", "Unknown plant"),
        ("scientific_name", "Uncertain"),
        ("assessment", ""),
        ("uncertainty", ""),
    ):
        val = data.get(str_field)
        data[str_field] = str(val).strip() if val is not None else default

    data.setdefault("is_leaf", False)
    data.setdefault("is_plant_image", data["is_leaf"])
    return data


class GeminiVisionService:
    """Supporting plant identification and visual health assessment using Gemini."""

    def __init__(self, models: tuple[str, ...] | None = None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY was not found in the environment.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.failover = ModelFailover(models or model_order("VISION"))

    def analyze(self, image: Image.Image) -> VisionAssessment:
        """Analyze a plant image and return a validated VisionAssessment."""
        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        rgb_image = image.convert("RGB")
        # Resize very large images before sending to Gemini to keep latency and payload low.
        rgb_image.thumbnail((1280, 1280))

        def assess(model):
            response = self.client.models.generate_content(
                model=model,
                contents=[VISION_PROMPT, rgb_image],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=VisionAssessment.model_json_schema(),
                    temperature=0.2,
                    max_output_tokens=4096,
                ),
            )
            parsed = json.loads(_extract_json_text(response.text or ""))
            if not isinstance(parsed, dict) or "is_plant_image" not in parsed or "is_leaf" not in parsed:
                raise ValueError("Gemini returned an incomplete visual assessment.")
            return VisionAssessment.model_validate(_normalize_vision_payload(parsed))

        assessment, model = self.failover.run(assess)
        return assessment.model_copy(update={"model_used": model})
