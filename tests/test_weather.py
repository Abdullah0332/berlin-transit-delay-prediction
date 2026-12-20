import httpx
import pandas as pd

from transit_delay import weather

PAYLOAD = {
    "hourly": {
        "time": ["2026-03-02T08:00", "2026-03-02T09:00"],
        "temperature_2m": [4.5, 5.0],
        "precipitation": [0.0, 1.2],
        "wind_speed_10m": [12.0, 14.5],
    }
}


def test_parse_open_meteo_returns_utc_hours():
    table = weather.parse_open_meteo(PAYLOAD)

    assert list(table.columns) == ["hour_utc", *weather.WEATHER_COLUMNS]
    assert table["hour_utc"].iloc[1] == pd.Timestamp("2026-03-02T09:00:00Z")
    assert table["precipitation_mm"].iloc[1] == 1.2


def fetch_with_recorded_request(start: pd.Timestamp, end: pd.Timestamp) -> httpx.Request:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=PAYLOAD)

    provider = weather.OpenMeteoWeather(transport=httpx.MockTransport(handler))
    provider.hourly(start, end)
    return requests[0]


def test_recent_dates_use_forecast_endpoint():
    now = pd.Timestamp.now(tz="UTC")

    request = fetch_with_recorded_request(now - pd.Timedelta(days=2), now)

    assert request.url.host == "api.open-meteo.com"
    assert request.url.params["timezone"] == "GMT"
    assert request.url.params["start_date"] == (now - pd.Timedelta(days=2)).strftime("%Y-%m-%d")


def test_old_dates_use_archive_endpoint():
    start = pd.Timestamp("2020-01-01", tz="UTC")

    request = fetch_with_recorded_request(start, start + pd.Timedelta(days=1))

    assert request.url.host == "archive-api.open-meteo.com"
