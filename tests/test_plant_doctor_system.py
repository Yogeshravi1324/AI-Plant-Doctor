"""Comprehensive automated test suite for AI Plant Doctor v2.0."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest
import requests

from src.ai.classification import predictor

# Startup is exercised without the private production checkpoint.
with (Path(__file__).resolve().parents[1] / "reports/leaf_disease/confusion_matrix.csv").open(
    encoding="utf-8", newline=""
) as metrics:
    class_names = next(csv.reader(metrics))[1:]
with patch.object(predictor, "PlantDiseasePredictor", return_value=MagicMock(class_names=class_names)):
    import src.api.main as api_main
from src.api.schemas import AnalyzeResponse, VisionAssessment, WeatherData


def _make_leaf_image_bytes(color=(45, 130, 55), size=(256, 256), fmt="JPEG") -> bytes:
    """Generate a non-uniform synthetic plant-like image for deterministic testing."""
    img = Image.new("RGB", size, (220, 220, 210))
    draw = ImageDraw.Draw(img)
    pad = max(2, min(size) // 8)
    draw.ellipse([pad, pad, size[0] - pad, size[1] - pad], fill=color)
    draw.line([size[0] // 2, pad + 2, size[0] // 2, size[1] - pad - 2], fill=(30, 80, 35), width=max(1, min(size) // 64))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def reset_rate_limiters():
    api_main.predict_limiter._hits.clear()
    api_main.chat_limiter._hits.clear()
    api_main.weather_limiter._hits.clear()


@pytest.fixture
def client(monkeypatch):
    # Route tests must remain deterministic when a real key is configured.
    monkeypatch.setattr(api_main.plantnet_service, "key", "")
    return TestClient(api_main.app)


def _mock_weather_available(*args, **kwargs) -> WeatherData:
    growing_env = args[2] if len(args) > 2 else kwargs.get("growing_environment", "outdoor")
    return WeatherData(
        status="available",
        growing_environment=growing_env,
        temperature_c=26.5,
        relative_humidity_pct=62.0,
        recent_rainfall_mm=0.0,
        precipitation_probability_pct=15.0,
        wind_speed_kmh=9.5,
        solar_radiation_wm2=540.0,
        evapotranspiration_mm=3.8,
        weather_summary="Mainly clear",
        timestamp="2026-11-29T14:00",
        timezone="Asia/Kolkata",
    )


def test_health_and_classes_endpoints(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["number_of_classes"] == 38

    cls_res = client.get("/classes")
    assert cls_res.status_code == 200
    assert cls_res.json()["total_classes"] == 38


def test_known_healthy_plant_hybrid_flow(client):
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Tomato",
        scientific_name="Solanum lycopersicum",
        identification_certainty="high",
        overall_health="Appears healthy",
        severity="none",
        visible_symptoms=[],
        observed_evidence=["Uniform green lamina without lesions."],
        assessment="Healthy-appearing tomato leaf.",
        uncertainty="Single leaf photo cannot confirm whole-plant or root health.",
    )
    mobilenet = {
        "class_name": "Tomato___healthy",
        "confidence": 0.96,
        "top_predictions": [
            {"class_name": "Tomato___healthy", "confidence": 0.96},
            {"class_name": "Tomato___Bacterial_spot", "confidence": 0.03},
            {"class_name": "Tomato___Early_blight", "confidence": 0.01},
        ],
    }

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict", return_value=mobilenet),
        patch.object(api_main.weather_service, "fetch_weather", side_effect=_mock_weather_available),
    ):
        res = client.post(
            "/predict",
            files={"file": ("tomato.jpg", _make_leaf_image_bytes(), "image/jpeg")},
            data={"latitude": "12.97", "longitude": "77.59", "growing_environment": "outdoor"},
        )

    assert res.status_code == 200
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "hybrid_supported"
    assert parsed.hybrid_decision.conflict_detected is False
    assert parsed.report.overall_health_assessment == "Appears healthy"
    assert parsed.report.model_prediction.applicable is True
    assert parsed.report.model_prediction.predicted_class == "Tomato___healthy"
    assert parsed.report.current_environmental_conditions.status == "available"


def test_known_diseased_plant_hybrid_flow(client):
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Tomato",
        scientific_name="Solanum lycopersicum",
        identification_certainty="high",
        overall_health="Appears unhealthy",
        severity="moderate",
        visible_symptoms=["Brown spots with concentric rings", "Yellowing halo"],
        observed_evidence=["Dark necrotic spots on older leaf blade."],
        suspected_causes=["Fungal leaf spot such as early blight"],
        possible_conditions=["Early blight"],
        assessment="Visible spotting consistent with fungal blight.",
        uncertainty="Lab confirmation is needed to confirm exact pathogen.",
    )
    mobilenet = {
        "class_name": "Tomato___Early_blight",
        "confidence": 0.91,
        "top_predictions": [
            {"class_name": "Tomato___Early_blight", "confidence": 0.91},
            {"class_name": "Tomato___Septoria_leaf_spot", "confidence": 0.06},
            {"class_name": "Tomato___Target_Spot", "confidence": 0.03},
        ],
    }

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict", return_value=mobilenet),
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("tomato_blight.jpg", _make_leaf_image_bytes((120, 95, 45)), "image/jpeg")},
        )

    assert res.status_code == 200
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "hybrid_supported"
    assert parsed.report.overall_health_assessment == "Appears unhealthy"
    assert parsed.report.severity_assessment["level"] == "moderate"
    assert parsed.report.model_prediction.predicted_class == "Tomato___Early_blight"


def test_unsupported_healthy_neem_abstains_from_mobilenet(client):
    """Critical regression test: healthy Neem must NOT be classified as Orange Huanglongbing."""
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Neem",
        scientific_name="Azadirachta indica",
        identification_certainty="high",
        overall_health="Appears healthy",
        severity="none",
        visible_symptoms=[],
        observed_evidence=["Serrated compound leaflets with healthy green color."],
        assessment="Healthy-appearing neem foliage.",
        uncertainty="Single photo cannot confirm root or whole-tree health.",
    )

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict") as mock_predict,
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("neem.jpg", _make_leaf_image_bytes(), "image/jpeg")},
        )

    assert res.status_code == 200
    mock_predict.assert_not_called()
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "general_ai_vision"
    assert parsed.report.model_prediction.applicable is False
    assert parsed.predicted_class is None
    assert "Haunglongbing" not in str(parsed.model_dump())
    assert parsed.report.plant_identification.common_name == "Neem"
    assert parsed.report.overall_health_assessment == "Appears healthy"


def test_unsupported_unhealthy_plant_uses_general_ai_vision(client):
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Rose",
        scientific_name="Rosa",
        identification_certainty="high",
        overall_health="Appears unhealthy",
        severity="moderate",
        visible_symptoms=["Black circular spots", "Yellowing around margins"],
        observed_evidence=["Dark spots on upper leaf surface."],
        possible_conditions=["Black spot (Diplocarpon rosae)"],
        assessment="Rose leaf shows black spots and surrounding yellowing.",
        uncertainty="Requires inspection of lower canopy and stems.",
    )

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict") as mock_predict,
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("rose.jpg", _make_leaf_image_bytes((90, 90, 40)), "image/jpeg")},
        )

    assert res.status_code == 200
    mock_predict.assert_not_called()
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "general_ai_vision"
    assert parsed.report.model_prediction.applicable is False
    assert parsed.report.overall_health_assessment == "Appears unhealthy"


def test_uncertain_identification_abstains_from_disease_prediction(client):
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="poor",
        common_name="Unknown plant",
        scientific_name="Uncertain",
        identification_certainty="uncertain",
        overall_health="Inconclusive",
        severity="undetermined",
        visible_symptoms=["Slight edge browning"],
        assessment="Leaf is too shadowed to identify species reliably.",
        uncertainty="Species and cause cannot be determined from this image.",
    )

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict") as mock_predict,
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("uncertain.jpg", _make_leaf_image_bytes(), "image/jpeg")},
        )

    assert res.status_code == 200
    mock_predict.assert_not_called()
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "abstained_uncertain"
    assert parsed.report.model_prediction.applicable is False
    assert parsed.report.overall_health_assessment == "Inconclusive"


def test_conflicting_mobilenet_and_gemini_results(client):
    """Healthy Orange has no healthy class in PlantVillage, so conflict must be flagged."""
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Orange",
        scientific_name="Citrus sinensis",
        identification_certainty="high",
        overall_health="Appears healthy",
        severity="none",
        visible_symptoms=[],
        observed_evidence=["Deep green glossy citrus leaf."],
        assessment="Citrus leaf appears healthy.",
        uncertainty="Cannot rule out early internal nutrient or root issues.",
    )
    mobilenet = {
        "class_name": "Orange___Haunglongbing_(Citrus_greening)",
        "confidence": 0.985,
        "top_predictions": [
            {"class_name": "Orange___Haunglongbing_(Citrus_greening)", "confidence": 0.985},
            {"class_name": "Peach___healthy", "confidence": 0.01},
            {"class_name": "Apple___healthy", "confidence": 0.005},
        ],
    }

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict", return_value=mobilenet),
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("orange.jpg", _make_leaf_image_bytes(), "image/jpeg")},
        )

    assert res.status_code == 200
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.hybrid_decision.routing_mode == "hybrid_supported"
    assert parsed.hybrid_decision.conflict_detected is True
    assert "no 'healthy' class for orange" in parsed.hybrid_decision.explanation.lower()


def test_non_plant_image_rejected_gracefully(client):
    vision = VisionAssessment(
        is_plant_image=False,
        is_leaf=False,
        rejection_reason="Image shows a coffee mug on a desk, not a plant.",
        image_quality="good",
        common_name="Not a plant",
        scientific_name="N/A",
        identification_certainty="uncertain",
        overall_health="Inconclusive",
        severity="undetermined",
        assessment="No plant foliage detected.",
        uncertainty="Not a plant image.",
    )

    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(api_main.predictor, "predict") as mock_predict,
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("mug.jpg", _make_leaf_image_bytes((180, 120, 90)), "image/jpeg")},
        )

    assert res.status_code == 200
    mock_predict.assert_not_called()
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.image_rejected is True
    assert parsed.hybrid_decision.routing_mode == "abstained_non_plant"
    assert parsed.report.overall_health_assessment == "Inconclusive"


@pytest.mark.parametrize(
    "filename,content,expected_status",
    [
        ("doc.txt", b"hello", 400),
        ("empty.jpg", b"", 400),
        ("corrupt.jpg", b"not-a-real-jpeg", 400),
        ("tiny.png", _make_leaf_image_bytes(size=(32, 32), fmt="PNG"), 400),
    ],
)
def test_invalid_images_rejected(client, filename, content, expected_status):
    res = client.post("/predict", files={"file": (filename, content, "application/octet-stream")})
    assert res.status_code == expected_status


def test_blank_uniform_image_rejected(client):
    blank = Image.new("RGB", (128, 128), (10, 10, 10))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    res = client.post("/predict", files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")})
    assert res.status_code == 400


def test_gps_denied_and_weather_api_failure_still_succeed(client):
    vision = VisionAssessment(
        is_plant_image=True,
        is_leaf=True,
        image_quality="good",
        common_name="Neem",
        scientific_name="Azadirachta indica",
        identification_certainty="high",
        overall_health="Appears healthy",
        severity="none",
    )

    # 1. GPS denied (no coordinates)
    with patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))):
        res_no_gps = client.post(
            "/predict",
            files={"file": ("neem.jpg", _make_leaf_image_bytes(), "image/jpeg")},
        )
    assert res_no_gps.status_code == 200
    assert res_no_gps.json()["report"]["current_environmental_conditions"]["status"] == "skipped"

    # 2. Weather API timeout/failure
    with (
        patch.object(api_main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=vision))),
        patch.object(
            api_main.weather_service.session,
            "get",
            side_effect=requests.Timeout("Open-Meteo timed out"),
        ),
    ):
        res_weather_fail = client.post(
            "/predict",
            files={"file": ("neem.jpg", _make_leaf_image_bytes(), "image/jpeg")},
            data={"latitude": "12.97", "longitude": "77.59", "growing_environment": "indoor"},
        )
    assert res_weather_fail.status_code == 200
    weather_block = res_weather_fail.json()["report"]["current_environmental_conditions"]
    assert weather_block["status"] == "unavailable"
    assert weather_block["growing_environment"] == "indoor"


def test_gemini_api_failure_abstains_from_mobilenet(client):
    failing_vision = MagicMock()
    failing_vision.analyze.side_effect = RuntimeError("Gemini quota exceeded")

    with (
        patch.object(api_main, "gemini_vision", failing_vision),
        patch.object(api_main.weather_service, "fetch_weather", return_value=WeatherData(status="skipped")),
    ):
        res = client.post(
            "/predict",
            files={"file": ("leaf.jpg", _make_leaf_image_bytes(), "image/jpeg")},
        )

    assert res.status_code == 200
    parsed = AnalyzeResponse.model_validate(res.json())
    assert parsed.gemini_status == "unavailable"
    assert parsed.hybrid_decision.routing_mode == "abstained_uncertain"
    assert parsed.report.model_prediction.applicable is False
    assert parsed.predicted_class is None


def test_chatbot_context_and_error_handling(client):
    mock_chat = MagicMock()
    mock_chat.model_name = "gemini-3.5-flash-lite"
    mock_chat.reply_with_model.return_value = ("Your neem leaf looks healthy. Water only when top soil dries.", mock_chat.model_name)

    plant_ctx = {"report": {"plant_identification": {"common_name": "Neem"}}}
    history = [{"role": "user", "content": "Hi"}, {"role": "model", "content": "Hello!"}]

    with patch.object(api_main, "gemini_chat", mock_chat):
        res = client.post(
            "/chat",
            json={
                "message": "How often should I water this?",
                "plant_context": plant_ctx,
                "history": history,
            },
        )

    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert "neem" in body["reply"].lower()
    mock_chat.reply_with_model.assert_called_once_with(
        "How often should I water this?",
        plant_ctx,
        history,
    )

    # Empty message rejected by Pydantic validation
    bad_res = client.post("/chat", json={"message": ""})
    assert bad_res.status_code == 422



@pytest.mark.parametrize("name,scientific_name,expected", [
    ("Pineapple", "Ananas comosus", None),
    ("Cape gooseberry", "Physalis peruviana", None),
    ("Potato vine", "Solanum jasminoides", None),
    ("Garden tomato", "Solanum lycopersicum L.", "tomato"),
    ("Sweet corn", "Zea mays", "corn"),
])
def test_crop_aliases_only_match_supported_identifiers(name, scientific_name, expected):
    from src.ai.vision.hybrid_router import match_supported_crop

    assert match_supported_crop(name, scientific_name) == expected


def test_open_meteo_uses_next_24_hours_for_forecast():
    from src.weather.open_meteo import OpenMeteoService

    service = OpenMeteoService()
    service.session.get = MagicMock()
    service.session.get.return_value.json.return_value = {
        "current": {"temperature_2m": 26},
        "hourly": {
            "temperature_2m": [-99, *range(10, 34)],
            "precipitation_probability": [99, *range(24)],
            "precipitation": [99, *([0.5] * 24)],
            "et0_fao_evapotranspiration": [99, *([0.25] * 24)],
        },
    }

    weather = service.fetch_weather(12.97, 77.59, "outdoor")

    assert service.session.get.call_args.kwargs["params"]["forecast_days"] == 3
    assert weather.status == "available"
    assert weather.precipitation_probability_pct == 99
    assert weather.evapotranspiration_mm == 6
    assert weather.forecast.next_24h_temp_min_c == 10
    assert weather.forecast.next_24h_temp_max_c == 33
    assert weather.forecast.next_24h_precip_prob_max_pct == 23
    assert weather.forecast.next_24h_precip_sum_mm == 12



def test_gemini_string_false_is_not_treated_as_plant():
    from src.ai.vision.gemini_service import _normalize_vision_payload

    assessment = VisionAssessment.model_validate(
        _normalize_vision_payload({"is_plant_image": "false", "is_leaf": "false"})
    )
    assert assessment.is_plant_image is False
    assert assessment.is_leaf is False


def test_weather_overlaps_vision_and_stream_matches_json(client, monkeypatch):
    import json
    from threading import Event
    from types import SimpleNamespace

    weather_started = Event()

    def vision(_image):
        assert weather_started.wait(2), "Weather lookup did not overlap vision"
        return None

    def weather(*_args):
        weather_started.set()
        return WeatherData(status="skipped")

    analyze = MagicMock(side_effect=vision)
    monkeypatch.setattr(api_main, "gemini_vision", SimpleNamespace(analyze=analyze))
    monkeypatch.setattr(api_main.weather_service, "fetch_weather", weather)
    files = {"file": ("tomato.jpg", _make_leaf_image_bytes(), "image/jpeg")}
    standard = client.post("/predict", files=files)
    assert standard.status_code == 200
    assert standard.json()["gemini_status"] == "available"
    analyze.assert_called_once()
    weather_started.clear()
    stream = client.post("/predict", files=files, headers={"Accept": "application/x-ndjson"})
    assert stream.status_code == 200
    events = [json.loads(line) for line in stream.iter_lines()]
    assert events[0]["stage"] == "Validating image…"
    assert events[-2]["stage"] == "Preparing health report…"
    assert events[-1]["result"] == standard.json()
    assert analyze.call_count == 2
