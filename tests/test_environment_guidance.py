import pytest
from src.api.schemas import WeatherData, VisionAssessment
from src.knowledge_base.plant_care import evaluate_environmental_suitability, get_plant_care_profile


@pytest.mark.parametrize("changes, expected", [
    ({"temperature_c": 39}, "heat stress"),
    ({"temperature_c": 4}, "cold stress"),
    ({"relative_humidity_pct": 15}, "Dry air"),
    ({"rain_previous_24h_mm": 18}, "waterlogged"),
    ({"evapotranspiration_mm": 6}, "drying demand"),
    ({"relative_humidity_pct": 96}, "fungal stress"),
    ({"sunshine_hours": 1}, "Direct light"),
])
def test_environmental_actions(changes, expected):
    values = dict(status="available", temperature_c=25, relative_humidity_pct=60)
    values.update(changes)
    weather = WeatherData(**values)
    vision = VisionAssessment(is_plant_image=True, is_leaf=True, visible_symptoms=["brown spots"])
    report = evaluate_environmental_suitability(get_plant_care_profile("Tomato"), weather, "outdoor", vision=vision)
    action = next(a for a in report["actions"] if expected in a["possibility"])
    assert action["evidence"] and action["observation"] == "brown spots"
    if expected == "Dry air":
        assert "soil moisture separately" in action["action"]


@pytest.mark.parametrize("name,location,status", [
    ("Pineapple", "outdoor", "insufficient_information"),
    ("Tomato", "indoor", "indoor_context_only"),
    ("Tomato", "unknown", "insufficient_information"),
])
def test_comparisons_require_site_and_species(name, location, status):
    w = WeatherData(status="available", temperature_c=40, relative_humidity_pct=88)
    report = evaluate_environmental_suitability(get_plant_care_profile(name), w, location)
    assert report["status"] == status
    assert report["comparisons"][0]["assessment"] == "Insufficient information"
    if name == "Pineapple":
        assert report["comparisons"][0]["low"] is None


def test_wet_soil_report_and_forecast():
    from src.api.schemas import ForecastSummary
    weather = WeatherData(status="available", temperature_c=26, relative_humidity_pct=60,
                          forecast=ForecastSummary(next_24h_temp_min_c=8))
    report = evaluate_environmental_suitability(get_plant_care_profile("Tomato"), weather, "outdoor", root_zone="wet")
    assert "You reported wet soil" in report["actions"][0]["evidence"]
    assert any("Forecast low 8" in item["evidence"] for item in report["actions"])
