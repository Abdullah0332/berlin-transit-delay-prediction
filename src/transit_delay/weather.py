"""Weather hook for the feature builder, with an Open-Meteo implementation."""

from __future__ import annotations

from typing import Protocol

import httpx
import pandas as pd

WEATHER_COLUMNS = ["temperature_c", "precipitation_mm", "wind_speed_kmh"]

# Berlin city centre; one point is used for the whole city.
BERLIN_LAT = 52.52
BERLIN_LON = 13.405

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# The forecast endpoint serves roughly the last three months; older dates need the archive.
FORECAST_HISTORY_DAYS = 90


class WeatherProvider(Protocol):
    def hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return columns `hour_utc` (tz-aware, floored to the hour) and WEATHER_COLUMNS."""
        ...


class OpenMeteoWeather:
    def __init__(
        self,
        latitude: float = BERLIN_LAT,
        longitude: float = BERLIN_LON,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._latitude = latitude
        self._longitude = longitude
        self._transport = transport

    def hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        age_days = (pd.Timestamp.now(tz="UTC") - start).days
        url = ARCHIVE_URL if age_days > FORECAST_HISTORY_DAYS else FORECAST_URL
        params = {
            "latitude": self._latitude,
            "longitude": self._longitude,
            "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
            "timezone": "GMT",
        }
        # retries=2 covers failed connection attempts such as a transient DNS error.
        transport = self._transport or httpx.HTTPTransport(retries=2)
        with httpx.Client(timeout=30.0, transport=transport) as http:
            response = http.get(url, params=params)
            response.raise_for_status()
        return parse_open_meteo(response.json())


def parse_open_meteo(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    return pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(hourly["time"], utc=True),
            "temperature_c": hourly["temperature_2m"],
            "precipitation_mm": hourly["precipitation"],
            "wind_speed_kmh": hourly["wind_speed_10m"],
        }
    )
