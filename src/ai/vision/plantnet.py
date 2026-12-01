"""Optional Pl@ntNet single-species identification."""
import hashlib
import io
import logging
import os
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from collections.abc import Sequence
from threading import Lock

import requests
from PIL import Image

from src.api.schemas import IdentificationCandidate, PlantNetEvidence

logger = logging.getLogger(__name__)
ENDPOINT = "https://my-api.plantnet.org/v2/identify/all"


def scientific_key(name: str) -> str:
    return " ".join(token.strip(".,") for token in name.casefold().split()[:2])


class PlantNetService:
    """Cache candidate metadata only. Never retain photos or response URLs."""

    def __init__(self, api_key: str | None = None):
        self.key = api_key if api_key is not None else os.getenv("PLANTNET_API_KEY", "").strip()
        self.cache = OrderedDict()
        self.lock = Lock()
        self.quota_until = 0.0

    def identify(self, images: Sequence[Image.Image]) -> PlantNetEvidence:
        if not self.key:
            return PlantNetEvidence(status="not_configured")
        if not 1 <= len(images) <= 5:
            raise ValueError("Provide one to five photos of the same plant.")
        files = []
        digest = hashlib.sha256()
        for image in images:
            photo = image.convert("RGB")
            photo.thumbnail((1600, 1600))
            with io.BytesIO() as buffer:
                photo.save(buffer, "JPEG", quality=90)
                data = buffer.getvalue()
            digest.update(hashlib.sha256(data).digest())
            files.append(("images", ("plant.jpg", data, "image/jpeg")))
        key = digest.digest()
        now = time.monotonic()
        with self.lock:
            cached = self.cache.get(key)
            if cached and cached[0] > now:
                self.cache.move_to_end(key)
                return cached[1].model_copy(deep=True)
            if now < self.quota_until:
                return PlantNetEvidence(status="quota_exhausted")
        evidence = self._lookup(files)
        if evidence.status in {"available", "no_match"}:
            with self.lock:
                self.cache[key] = (time.monotonic() + 3600, evidence.model_copy(deep=True))
                self.cache.move_to_end(key)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
        return evidence

    def _lookup(self, files) -> PlantNetEvidence:
        for attempt in range(2):
            try:
                with requests.post(
                    ENDPOINT, params={"api-key": self.key, "nb-results": 4, "lang": "en"},
                    files=files, timeout=(3, 6), allow_redirects=False,
                ) as response:
                    if response.status_code == 404:
                        return PlantNetEvidence(status="no_match")
                    if response.status_code == 429:
                        self._cooldown(response.headers.get("Retry-After"))
                        return PlantNetEvidence(status="quota_exhausted")
                    if response.status_code in (502, 503, 504) and attempt == 0:
                        continue
                    if response.status_code != 200:
                        logger.warning("Pl@ntNet returned HTTP %s", response.status_code)
                        break
                    data = response.json()
                candidates = []
                seen = set()
                for result in data["results"][:4]:
                    species = result["species"]
                    name = " ".join(species["scientificNameWithoutAuthor"].split())
                    normalized = scientific_key(name)
                    if len(normalized.split()) != 2 or normalized in seen:
                        continue
                    seen.add(normalized)
                    candidates.append(IdentificationCandidate(
                        scientific_name=name,
                        common_names=[str(item)[:100] for item in species.get("commonNames", [])[:5]],
                        score=result["score"],
                    ))
                if data.get("remainingIdentificationRequests") == 0:
                    self._cooldown(None)
                return PlantNetEvidence(status="available" if candidates else "no_match", candidates=candidates)
            except (requests.RequestException, ValueError, TypeError, AttributeError, KeyError) as exc:
                logger.warning("Pl@ntNet lookup failed (%s)", type(exc).__name__)
                if not isinstance(exc, requests.ConnectTimeout):
                    break
        return PlantNetEvidence(status="unavailable")

    def _cooldown(self, retry_after: str | None) -> None:
        now = datetime.now(timezone.utc)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        seconds = (midnight - now).total_seconds()
        if retry_after and retry_after.isdecimal() and len(retry_after) < 9:
            seconds = int(retry_after)
        with self.lock:
            self.quota_until = time.monotonic() + max(60, min(seconds, 86400))
