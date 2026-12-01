"""Species-specific plant-care knowledge base and environmental suitability evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.api.schemas import GrowingEnvironment, SensorReading, WeatherData


@dataclass(frozen=True)
class PlantCareProfile:
    key: str
    display_name: str
    temp_min_c: float
    temp_max_c: float
    humidity_min_pct: float
    humidity_max_pct: float
    sunlight: str
    watering: str
    soil_drainage: str
    nutrients: str
    humidity_note: str
    known: bool = True


PLANT_CARE_PROFILES: dict[str, PlantCareProfile] = {
    "tomato": PlantCareProfile(
        key="tomato",
        display_name="Tomato",
        temp_min_c=18.0,
        temp_max_c=30.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8+ hours of direct sunlight daily); shade slightly during extreme heatwaves.",
        watering="Water deeply at the base when the top 2-3 cm of soil dries; avoid wetting foliage late in the day.",
        soil_drainage="Well-draining, fertile loamy soil (pH 6.0-6.8) with organic compost and drainage holes in pots.",
        nutrients="Balanced NPK early, shifting to higher potassium and phosphorus at flowering; calcium prevents blossom-end rot.",
        humidity_note="Sustained humidity above 80% with poor airflow favors blight and leaf mold.",
    ),
    "potato": PlantCareProfile(
        key="potato",
        display_name="Potato",
        temp_min_c=15.0,
        temp_max_c=25.0,
        humidity_min_pct=50.0,
        humidity_max_pct=80.0,
        sunlight="Full sun (at least 6 hours daily).",
        watering="Keep soil evenly moist but never waterlogged; water at soil level.",
        soil_drainage="Loose, well-aerated, slightly acidic soil (pH 5.5-6.5) to prevent tuber rot.",
        nutrients="Moderate nitrogen, higher potassium and phosphorus; avoid excess nitrogen late in growth.",
        humidity_note="Cool, damp nights and high humidity strongly favor early and late blight.",
    ),
    "pepper": PlantCareProfile(
        key="pepper",
        display_name="Bell Pepper / Chili",
        temp_min_c=18.0,
        temp_max_c=32.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8 hours daily).",
        watering="Consistent moisture at the root zone; allow the top 2 cm of soil to dry slightly between waterings.",
        soil_drainage="Well-draining, rich loamy mix (pH 6.0-6.8); standing water causes root stress and leaf drop.",
        nutrients="Balanced fertilizer with adequate magnesium and calcium during fruiting.",
        humidity_note="Very dry hot air can cause flower drop; prolonged wet foliage encourages bacterial spot.",
    ),
    "apple": PlantCareProfile(
        key="apple",
        display_name="Apple",
        temp_min_c=10.0,
        temp_max_c=28.0,
        humidity_min_pct=40.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8 hours daily) with good air circulation through the canopy.",
        watering="Deep weekly watering during dry spells for young trees; established trees need watering mainly in drought.",
        soil_drainage="Deep, well-draining loamy soil (pH 6.0-7.0); avoid heavy waterlogged clay.",
        nutrients="Annual spring compost or balanced orchard fertilizer based on shoot growth.",
        humidity_note="Spring rain and prolonged leaf wetness elevate apple scab and rust risk.",
    ),
    "grape": PlantCareProfile(
        key="grape",
        display_name="Grape",
        temp_min_c=15.0,
        temp_max_c=32.0,
        humidity_min_pct=40.0,
        humidity_max_pct=70.0,
        sunlight="Full sun (7-8+ hours daily) with open trellis airflow.",
        watering="Deep, infrequent watering; established vines tolerate moderate dryness better than soggy roots.",
        soil_drainage="Fast-draining sandy or gravelly loam (pH 5.5-6.8).",
        nutrients="Light feeding; excess nitrogen creates dense shaded foliage prone to mildew and black rot.",
        humidity_note="Warm, humid, stagnant air increases powdery/downy mildew and black rot pressure.",
    ),
    "corn": PlantCareProfile(
        key="corn",
        display_name="Corn (Maize)",
        temp_min_c=18.0,
        temp_max_c=32.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (8+ hours daily).",
        watering="Regular deep watering especially during tasseling and silking; avoid drought stress.",
        soil_drainage="Fertile, well-drained loam (pH 6.0-6.8).",
        nutrients="High nitrogen demand; side-dress when knee-high if lower leaves show pale yellowing.",
        humidity_note="Warm humid weather with morning dew favors rust and northern leaf blight.",
    ),
    "orange": PlantCareProfile(
        key="orange",
        display_name="Citrus / Orange",
        temp_min_c=15.0,
        temp_max_c=34.0,
        humidity_min_pct=40.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8 hours daily); protect young potted citrus from harsh afternoon frost.",
        watering="Water deeply when top 3-5 cm of soil feels dry; never let pots sit in saucer water.",
        soil_drainage="Coarse, fast-draining citrus mix (pH 6.0-7.0).",
        nutrients="Citrus-specific fertilizer with iron, zinc, and magnesium to prevent interveinal chlorosis.",
        humidity_note="Dry indoor winter air can encourage spider mites; ensure gentle airflow.",
    ),
    "strawberry": PlantCareProfile(
        key="strawberry",
        display_name="Strawberry",
        temp_min_c=14.0,
        temp_max_c=26.0,
        humidity_min_pct=50.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6+ hours daily); light afternoon shade in hot climates.",
        watering="Keep soil evenly moist at the crown/root zone; avoid splashing soil onto leaves.",
        soil_drainage="Rich, well-draining slightly acidic soil (pH 5.5-6.5) with straw mulch.",
        nutrients="Balanced berry fertilizer in spring; avoid over-fertilizing with nitrogen.",
        humidity_note="Wet crowns and high humidity promote leaf scorch and gray mold.",
    ),
    "squash": PlantCareProfile(
        key="squash",
        display_name="Squash / Cucurbit",
        temp_min_c=18.0,
        temp_max_c=32.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8 hours daily).",
        watering="Deep watering at the base in the morning; wilting in midday heat can be temporary if soil is moist.",
        soil_drainage="Rich, well-draining soil with compost (pH 6.0-6.8).",
        nutrients="Balanced feeding at planting and again at flowering.",
        humidity_note="Warm days with humid nights and crowded leaves strongly favor powdery mildew.",
    ),
    "peach": PlantCareProfile(
        key="peach",
        display_name="Peach",
        temp_min_c=12.0,
        temp_max_c=30.0,
        humidity_min_pct=40.0,
        humidity_max_pct=70.0,
        sunlight="Full sun (6-8 hours daily).",
        watering="Deep watering during fruit development and dry weather.",
        soil_drainage="Well-draining sandy loam (pH 6.0-6.8); sensitive to wet roots.",
        nutrients="Moderate nitrogen in spring based on annual twig growth.",
        humidity_note="Wind-driven rain and high humidity increase bacterial spot risk.",
    ),
    "cherry": PlantCareProfile(
        key="cherry",
        display_name="Cherry",
        temp_min_c=12.0,
        temp_max_c=28.0,
        humidity_min_pct=40.0,
        humidity_max_pct=70.0,
        sunlight="Full sun (6-8 hours daily).",
        watering="Consistent deep watering during dry periods; avoid sudden heavy watering near ripening.",
        soil_drainage="Well-draining loamy soil (pH 6.0-7.0).",
        nutrients="Light balanced spring feeding.",
        humidity_note="Poor airflow and high humidity encourage powdery mildew.",
    ),
    "blueberry": PlantCareProfile(
        key="blueberry",
        display_name="Blueberry",
        temp_min_c=12.0,
        temp_max_c=28.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun to light afternoon shade.",
        watering="Shallow roots need consistent moisture; mulch with pine bark.",
        soil_drainage="Acidic, well-draining peat/pine-bark mix (pH 4.5-5.5).",
        nutrients="Acid-loving plant fertilizer (ammonium sulfate); avoid lime or high-pH water.",
        humidity_note="Moderate humidity is well tolerated with good spacing.",
    ),
    "raspberry": PlantCareProfile(
        key="raspberry",
        display_name="Raspberry",
        temp_min_c=12.0,
        temp_max_c=26.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6+ hours daily).",
        watering="Regular moisture at the base; avoid overhead evening irrigation.",
        soil_drainage="Well-draining, humus-rich soil (pH 5.5-6.5).",
        nutrients="Compost and balanced spring fertilizer.",
        humidity_note="Thin canes to keep air moving and reduce fungal cane/leaf issues.",
    ),
    "soybean": PlantCareProfile(
        key="soybean",
        display_name="Soybean",
        temp_min_c=18.0,
        temp_max_c=32.0,
        humidity_min_pct=45.0,
        humidity_max_pct=75.0,
        sunlight="Full sun.",
        watering="Consistent moisture during flowering and pod fill.",
        soil_drainage="Well-drained loam (pH 6.0-6.8).",
        nutrients="Fixes much of its own nitrogen; ensure adequate phosphorus and potassium.",
        humidity_note="Prolonged canopy wetness increases foliar fungal risk.",
    ),
    "neem": PlantCareProfile(
        key="neem",
        display_name="Neem (Azadirachta indica)",
        temp_min_c=20.0,
        temp_max_c=38.0,
        humidity_min_pct=30.0,
        humidity_max_pct=70.0,
        sunlight="Full sun (6+ hours daily); bright indoor light if grown in a pot.",
        watering="Drought-tolerant once established. Water only when the top 4-5 cm of soil is dry; overwatering causes yellowing and root rot.",
        soil_drainage="Very well-draining sandy or loamy soil; potted neem needs gritty mix and open drainage holes.",
        nutrients="Low to moderate feeder; light compost or balanced slow-release fertilizer in spring/monsoon.",
        humidity_note="Prefers warm, airy conditions; cold drafts (<12°C) and soggy airless corners stress neem.",
    ),
    "rose": PlantCareProfile(
        key="rose",
        display_name="Rose",
        temp_min_c=15.0,
        temp_max_c=28.0,
        humidity_min_pct=40.0,
        humidity_max_pct=70.0,
        sunlight="Full sun (at least 6 hours of morning-to-midday sun).",
        watering="Deep watering at the base 2-3 times a week depending on heat; keep leaves dry.",
        soil_drainage="Rich, well-draining loamy soil (pH 6.0-6.5).",
        nutrients="Regular rose fertilizer during active blooming; magnesium helps leaf color.",
        humidity_note="High humidity and wet leaves trigger black spot and powdery mildew.",
    ),
    "mango": PlantCareProfile(
        key="mango",
        display_name="Mango",
        temp_min_c=20.0,
        temp_max_c=36.0,
        humidity_min_pct=40.0,
        humidity_max_pct=75.0,
        sunlight="Full sun (6-8+ hours daily).",
        watering="Regular watering for young trees; mature trees prefer drier spells before flowering.",
        soil_drainage="Deep, well-draining soil; intolerant of standing water.",
        nutrients="Balanced tropical fruit fertilizer with micronutrients (zinc, boron).",
        humidity_note="High humidity during flowering/flush can increase anthracnose and powdery mildew.",
    ),
    "basil": PlantCareProfile(
        key="basil",
        display_name="Basil",
        temp_min_c=18.0,
        temp_max_c=30.0,
        humidity_min_pct=45.0,
        humidity_max_pct=70.0,
        sunlight="Bright sun (5-6 hours daily) or bright sunny windowsill.",
        watering="Water when the top 2 cm of soil feels dry; avoid soggy soil or cold water.",
        soil_drainage="Light, well-draining potting mix with drainage holes.",
        nutrients="Light liquid balanced fertilizer every 3-4 weeks if in pots.",
        humidity_note="Good airflow prevents downy mildew on basil leaves.",
    ),
    "pothos": PlantCareProfile(
        key="pothos",
        display_name="Pothos / Money Plant",
        temp_min_c=16.0,
        temp_max_c=30.0,
        humidity_min_pct=40.0,
        humidity_max_pct=75.0,
        sunlight="Bright indirect light; tolerates moderate shade, avoid harsh direct midday sun.",
        watering="Allow the top 3-5 cm of potting mix to dry before watering; yellowing often signals overwatering.",
        soil_drainage="Airy, well-draining indoor potting mix with perlite.",
        nutrients="Half-strength balanced houseplant fertilizer once a month during active growth.",
        humidity_note="Adapts well to normal indoor humidity; brown crispy tips can indicate dry air or salt buildup.",
    ),
    "aloe": PlantCareProfile(
        key="aloe",
        display_name="Aloe Vera",
        temp_min_c=15.0,
        temp_max_c=34.0,
        humidity_min_pct=25.0,
        humidity_max_pct=55.0,
        sunlight="Bright indirect to gentle direct sun; sudden intense sun causes reddish-brown sunstress.",
        watering="Water deeply but infrequently—only after the soil dries out completely.",
        soil_drainage="Fast-draining cactus/succulent mix with coarse sand or perlite.",
        nutrients="Very light feeding once or twice in spring/summer.",
        humidity_note="Prefers dry, airy conditions; high humidity + wet soil causes soft rot.",
    ),
}

GENERAL_FALLBACK_PROFILE = PlantCareProfile(
    key="general",
    display_name="General Plant",
    temp_min_c=15.0,
    temp_max_c=30.0,
    humidity_min_pct=40.0,
    humidity_max_pct=75.0,
    sunlight="Match light to leaf type: bright indirect light is safest until exact species light needs are confirmed.",
    watering="Check the top 2-4 cm of soil with your finger before watering; avoid both bone-dry wilt and soggy standing water.",
    soil_drainage="Use a well-draining mix appropriate for the plant type and ensure containers have open drainage holes.",
    nutrients="Avoid heavy fertilizing while a plant is stressed; use a gentle balanced feed only during active growth.",
    humidity_note="Species-specific humidity requirements are unavailable; check local airflow and placement.",
    known=False,
)

ALIAS_MAP: dict[str, str] = {
    "apple": "apple",
    "malus": "apple",
    "blueberry": "blueberry",
    "vaccinium": "blueberry",
    "cherry": "cherry",
    "prunus cerasus": "cherry",
    "prunus avium": "cherry",
    "corn": "corn",
    "maize": "corn",
    "zea mays": "corn",
    "grape": "grape",
    "vitis": "grape",
    "orange": "orange",
    "citrus": "orange",
    "peach": "peach",
    "prunus persica": "peach",
    "pepper": "pepper",
    "bell pepper": "pepper",
    "capsicum": "pepper",
    "chili": "pepper",
    "potato": "potato",
    "solanum tuberosum": "potato",
    "raspberry": "raspberry",
    "rubus": "raspberry",
    "soybean": "soybean",
    "glycine max": "soybean",
    "squash": "squash",
    "cucurbita": "squash",
    "pumpkin": "squash",
    "zucchini": "squash",
    "tomato": "tomato",
    "solanum lycopersicum": "tomato",
    "neem": "neem",
    "azadirachta": "neem",
    "rose": "rose",
    "rosa": "rose",
    "mango": "mango",
    "mangifera": "mango",
    "basil": "basil",
    "ocimum": "basil",
    "pothos": "pothos",
    "epipremnum": "pothos",
    "money plant": "pothos",
    "aloe": "aloe",
}


def get_plant_care_profile(
    common_name: str | None,
    scientific_name: str | None = None,
) -> PlantCareProfile:
    """Look up a species-specific care profile, or return a safe general fallback."""
    for name in (scientific_name, common_name):
        key = ALIAS_MAP.get(" ".join((name or "").lower().split()))
        if key:
            return PLANT_CARE_PROFILES[key]
    return GENERAL_FALLBACK_PROFILE


def evaluate_environmental_suitability(profile, weather, growing_environment="unknown", *, vision=None, root_zone="unknown"):
    """Compare outdoor estimates with approximate profiles and visible evidence."""
    available = weather.status == "available"
    usable = available and growing_environment == "outdoor" and profile.known
    observed = "; ".join(vision.visible_symptoms[:3]) if vision and vision.visible_symptoms else "No specific visual symptom reported"
    comparisons = []
    actions = []
    def advise(evidence, possibility, check):
        actions.append({"observation": observed, "evidence": evidence, "possibility": possibility, "action": check})

    if root_zone in {"dry", "wet"}:
        advise(f"You reported {root_zone} soil at root depth.",
               "Saturated soil can limit root aeration." if root_zone == "wet" else "Dry soil could contribute to moisture stress.",
               "Check drainage and postpone irrigation while soil is wet." if root_zone == "wet"
               else "Recheck moisture in a second spot and use the plant’s watering guide.")
    for label, value, low, high, unit in (
        ("Temperature", weather.temperature_c, profile.temp_min_c, profile.temp_max_c, "°C"),
        ("Relative humidity", weather.relative_humidity_pct, profile.humidity_min_pct, profile.humidity_max_pct, "%"),
    ):
        state = "Insufficient information"
        if usable and value is not None:
            state = "Within guide range" if low <= value <= high else "Outside guide range"
        comparisons.append(dict(label=label, current=value, low=low if profile.known else None,
                                high=high if profile.known else None, unit=unit, assessment=state))
        if state != "Outside guide range":
            continue
        evidence = f"{label} {value:g}{unit} compared with the approximate {low:g}–{high:g}{unit} guide."
        if label == "Temperature":
            advise(evidence, "Possible heat stress." if value > high else "Possible cold stress.",
                   "Check midday exposure and root-zone moisture; shelter from extreme afternoon heat." if value > high
                   else "Check the overnight minimum and protect tender growth if the site is exposed.")
        elif value < low:
            advise(evidence, "Dry air may contribute to dry edges.", "Check wind exposure and actual soil moisture separately before changing irrigation.")
        else:
            spots = any(word in observed.lower() for word in ("spot", "lesion"))
            advise(evidence, "Spots and slow leaf drying can be consistent with fungal stress." if spots else "Foliage may dry slowly.",
                   "Inspect leaf undersides and spacing; monitor spread before treating.")
    if available and growing_environment == "outdoor":
        if (weather.rain_previous_24h_mm or 0) >= 10 or (weather.recent_rainfall_mm or 0) > 2:
            advise("Recent outdoor rain or precipitation is elevated.", "Poor drainage could leave roots waterlogged.",
                   "Check standing water, pot outlets and soil wetness before watering.")
        if (weather.evapotranspiration_mm or 0) >= 4.5:
            advise(f"Next-day reference ET₀ is {weather.evapotranspiration_mm:g} mm.", "Outdoor drying demand may increase.",
                   "Check moisture at root depth before deciding whether irrigation is needed.")
        if weather.forecast and profile.known:
            low = weather.forecast.next_24h_temp_min_c
            high = weather.forecast.next_24h_temp_max_c
            if low is not None and low < profile.temp_min_c:
                advise(f"Forecast low {low:g}°C is below the approximate {profile.temp_min_c:g}°C guide.",
                       "Cool exposure may stress sensitive growth.", "Check the overnight forecast at the plant and shelter tender containers if needed.")
            if high is not None and high > profile.temp_max_c:
                advise(f"Forecast high {high:g}°C exceeds the approximate {profile.temp_max_c:g}°C guide.",
                       "Heat exposure may intensify.", "Check afternoon sun and soil moisture before the hottest hours.")
        if weather.forecast and (weather.forecast.next_24h_precip_prob_max_pct or 0) >= 60:
            advise("The next 24 hours include an elevated chance of rain.", "Water demand could change.",
                   "Recheck the forecast and root zone before scheduled irrigation.")
        if weather.sunshine_hours is not None and weather.sunshine_hours < 4 and "full sun" in profile.sunlight.lower():
            advise(f"Today’s outdoor sunshine forecast is {weather.sunshine_hours:g} hours.", "Direct light may be limited today.",
                   "Check hours of direct light at the actual planting position over several days.")
    if not actions:
        advise("Outdoor comparisons are within guide ranges." if usable and all(c["assessment"]=="Within guide range" for c in comparisons)
               else "Site-specific exposure has limited evidence.",
               "No obvious visual stress reported." if vision and vision.overall_health=="Appears healthy" else "The cause remains uncertain.",
               "Maintain current care and monitor new growth." if vision and vision.overall_health=="Appears healthy"
               else "Inspect new growth, leaf undersides and root-zone moisture.")
    status = ("weather_unavailable" if not available else "indoor_context_only" if growing_environment=="indoor" else
              "insufficient_information" if not usable or any(c["current"] is None for c in comparisons) else
              "stress_risk" if any(c["assessment"]=="Outside guide range" for c in comparisons) else "within_range")
    summaries = {"weather_unavailable":"Weather unavailable", "indoor_context_only":"Outdoor reference only",
                 "insufficient_information":"More site information needed", "stress_risk":"Possible environmental stress",
                 "within_range":"Temperature and humidity within guide ranges"}
    return dict(status=status, summary=summaries[status], comparisons=comparisons, actions=actions,
                findings=[a["evidence"]+" "+a["action"] for a in actions], species_profile_known=profile.known,
                caveats=["Outdoor estimates cannot measure indoor conditions, soil moisture, nutrients or root health.",
                         "Guide ranges are approximate and vary with cultivar and growth stage."])
