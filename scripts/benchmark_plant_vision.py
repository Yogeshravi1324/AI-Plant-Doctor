"""Small live comparison using PlantVillage and iNaturalist fixtures."""
import io
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from src.ai.vision.gemini_service import GeminiUnavailable, GeminiVisionService
from src.ai.vision.plantnet import scientific_key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/plantvillage/PlantVillage-Dataset-master/raw/color"
MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")
OBSERVATIONS = {
    "Azadirachta indica": "416083279",
    "Mangifera indica": None,
    "Ocimum tenuiflorum": None,
    "Tradescantia zebrina": None,
}


def fixtures():
    for cultivar, species, health in (
        ("Tomato___healthy", "Solanum lycopersicum", "Appears healthy"),
        ("Tomato___Early_blight", "Solanum lycopersicum", "Appears unhealthy"),
        ("Potato___healthy", "Solanum tuberosum", "Appears healthy"),
    ):
        path = next(iter(sorted((DATA / cultivar).glob("*.JPG"))), None)
        if path:
            yield cultivar, species, health, Image.open(path).convert("RGB")
        else:
            print(f"SKIP {cultivar}: no local photo")
    for species, observation in OBSERVATIONS.items():
        try:
            endpoint = "https://api.inaturalist.org/v1/observations"
            if observation:
                endpoint += "/" + observation
            result = requests.get(endpoint, params={} if observation else {
                "taxon_name": species, "quality_grade": "research", "per_page": 12,
                "photo_license": "cc0,cc-by",
            }, timeout=12)
            result.raise_for_status()
            for record in result.json()["results"]:
                if not record["photos"]:
                    continue
                photo = requests.get(record["photos"][0]["url"].replace("/square.", "/medium."), timeout=12)
                if photo.ok:
                    yield record["uri"], species, None, Image.open(io.BytesIO(photo.content)).convert("RGB")
                    break
            else:
                print(f"SKIP {species}: no accessible photo")
        except (requests.RequestException, OSError, ValueError, KeyError) as error:
            print(f"SKIP {species}: {type(error).__name__}")
    image = Image.new("RGB", (512, 384), "#c7d5df")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((70, 110, 445, 300), 24, fill="#262635")
    for row in range(4):
        for column in range(10):
            x, y = 90 + column * 34, 134 + row * 34
            draw.rectangle((x, y, x + 22, y + 20), fill="#eeeeee")
    yield "Synthetic keyboard illustration", None, "Inconclusive", image


def main():
    services = {model: GeminiVisionService((model,)) for model in MODELS}
    for label, species, health, image in fixtures():
        print(f"Fixture {label}: expected {species or 'non-plant'}; health {health or 'unlabeled'}", flush=True)
        for model, service in services.items():
            started = time.monotonic()
            try:
                result = service.analyze(image)
                identified = scientific_key(result.scientific_name) == scientific_key(species) if species else not result.is_plant_image
                print(f"  {model}: {result.scientific_name}, {result.overall_health}, "
                      f"species_match={identified}, health_match={result.overall_health == health if health else 'n/a'}, "
                      f"{time.monotonic() - started:.1f}s", flush=True)
            except GeminiUnavailable:
                print(f"  {model}: unavailable ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
