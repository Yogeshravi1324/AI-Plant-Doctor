"""Open-Meteo weather integration for environmental plant health context."""

from __future__ import annotations

import logging
from typing import Any

import requests

from src.api.schemas import ForecastSummary, GrowingEnvironment, WeatherData

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_TIMEOUT_SECONDS = 6.0

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class OpenMeteoService:
    """Transient, privacy-preserving weather lookup via Open-Meteo APIs."""

    def __init__(self, timeout: float = WEATHER_TIMEOUT_SECONDS):
        self.timeout = timeout
        self.session = requests.Session()

    def fetch_weather(
        self,
        latitude: float | None,
        longitude: float | None,
        growing_environment: GrowingEnvironment = "unknown",
    ) -> WeatherData:
        """Fetch current conditions and 24-48h forecast without storing coordinates."""
        if latitude is None or longitude is None:
            return WeatherData(
                status="skipped",
                reason="Location permission was not provided; continuing with visual plant analysis only.",
                growing_environment=growing_environment,
            )

        if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
            return WeatherData(
                status="unavailable",
                reason="Invalid coordinates supplied; continuing without weather data.",
                growing_environment=growing_environment,
            )

        params = {
            "latitude": round(float(latitude), 4),
            "longitude": round(float(longitude), 4),
            "current": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,weather_code,shortwave_radiation,apparent_temperature"
            ),
            "hourly": (
                "temperature_2m,precipitation,precipitation_probability,"
                "et0_fao_evapotranspiration,uv_index,rain"
            ),
            "daily": "temperature_2m_min,temperature_2m_max,sunshine_duration",
            "past_days": 1,
            "forecast_days": 3,
            "timezone": "auto",
        }

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = self.session.get(
                    OPEN_METEO_URL,
                    params=params,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json()
                return self._parse_payload(payload, growing_environment)
            except (requests.RequestException, ValueError, AttributeError, TypeError) as exc:
                last_exc = exc
                logger.warning("Open-Meteo lookup attempt %d failed: %s", attempt + 1, type(exc).__name__)

        return WeatherData(
            status="unavailable",
            reason=f"Weather service is temporarily unavailable ({type(last_exc).__name__}). Continuing without weather.",
            growing_environment=growing_environment,
        )

    def _parse_payload(
        self,
        payload: dict[str, Any],
        growing_environment: GrowingEnvironment,
    ) -> WeatherData:
        current = payload.get("current") or {}
        hourly = payload.get("hourly") or {}
        if self._opt_float(current.get("temperature_2m")) is None:
            raise ValueError("Open-Meteo response lacks current temperature.")

        weather_code = current.get("weather_code")
        weather_summary = WMO_WEATHER_CODES.get(
            int(weather_code) if weather_code is not None else -1,
            "Current conditions reported",
        )

        precip_probs = hourly.get("precipitation_probability") or []
        times = hourly.get("time") or []
        timestamp = str(current.get("time") or "")
        index = next((i for i, t in enumerate(times) if t[:13] == timestamp[:13]), 0)
        def at(values, i):
            return self._opt_float(values[i]) if 0 <= i < len(values) else None

        current_precip_prob = at(precip_probs, index)
        daily = payload.get("daily") or {}
        day = next((i for i, t in enumerate(daily.get("time", [])) if t == timestamp[:10]), -1)
        sunshine = at(daily.get("sunshine_duration", []), day)
        past = (hourly.get("rain") or [])[max(0, index-23):index+1]
        chart = [(t, float(v)) for t,v in zip(times, hourly.get("temperature_2m", []))
                 if t > timestamp and v is not None][:24]

        def next_24_hours(field: str) -> list[float]:
            # Hourly accumulations describe the preceding hour. Skip the current
            # hour's sample so that totals cover the 24 following hours.
            values = (hourly.get(field) or [])[index+1:index+25]
            if len(values) != 24 or any(value is None for value in values):
                return []
            return [float(value) for value in values]

        temperatures = next_24_hours("temperature_2m")
        probabilities = next_24_hours("precipitation_probability")
        precipitation = next_24_hours("precipitation")
        et0 = next_24_hours("et0_fao_evapotranspiration")
        forecast = ForecastSummary(
            next_24h_temp_min_c=min(temperatures, default=None),
            next_24h_temp_max_c=max(temperatures, default=None),
            next_24h_precip_prob_max_pct=max(probabilities, default=None),
            next_24h_precip_sum_mm=round(sum(precipitation), 2) if precipitation else None,
        )

        timestamp = current.get("time")

        return WeatherData(
            status="available",
            reason=None,
            growing_environment=growing_environment,
            apparent_temperature_c=self._opt_float(current.get("apparent_temperature")),
            uv_index=at(hourly.get("uv_index", []), index),
            daily_min_c=at(daily.get("temperature_2m_min", []), day),
            daily_max_c=at(daily.get("temperature_2m_max", []), day),
            sunshine_hours=round(sunshine/3600, 1) if sunshine is not None else None,
            rain_previous_24h_mm=round(sum(past), 2) if len(past)==24 and None not in past else None,
            hourly_temperature=chart,
            temperature_c=self._opt_float(current.get("temperature_2m")),
            relative_humidity_pct=self._opt_float(current.get("relative_humidity_2m")),
            recent_rainfall_mm=self._opt_float(current.get("precipitation")),
            precipitation_probability_pct=current_precip_prob,
            wind_speed_kmh=self._opt_float(current.get("wind_speed_10m")),
            solar_radiation_wm2=self._opt_float(current.get("shortwave_radiation")),
            evapotranspiration_mm=round(sum(et0), 2) if et0 else None,
            weather_summary=weather_summary,
            forecast=forecast,
            timestamp=timestamp,
            timezone=str(payload.get("timezone") or "auto"),
            attribution="Weather data by Open-Meteo.com",
        )

    @staticmethod
    def _opt_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
