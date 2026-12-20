import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def api_response() -> dict:
    """A real response from /stops/900013102/departures, trimmed to three departures."""
    return json.loads((FIXTURES / "departures_response.json").read_text(encoding="utf-8"))


def make_observation(**overrides) -> dict:
    """One raw observation row with string values, as read back from the CSV store."""
    row = {
        "observed_at": "2026-03-02T07:59:00+00:00",
        "trip_id": "trip-1",
        "station_id": "900013102",
        "stop_id": "300013102",
        "stop_name": "U Kottbusser Tor (Berlin)",
        "line_name": "U8",
        "product": "subway",
        "operator": "berliner-verkehrsbetriebe",
        "direction": "S+U Wittenau",
        "planned_when": "2026-03-02T09:00:00+01:00",
        "when": "2026-03-02T09:02:00+01:00",
        "delay_seconds": "120",
        "cancelled": "False",
        "prognosis_type": "prognosed",
    }
    row.update({key: str(value) for key, value in overrides.items()})
    return row


@pytest.fixture
def synthetic_dataset() -> pd.DataFrame:
    """SYNTHETIC feature table, not real transit data: delay depends on line and rush hour."""
    rng = np.random.default_rng(0)
    n = 3000
    planned = pd.Timestamp("2026-03-02 05:00", tz="UTC") + pd.to_timedelta(
        np.sort(rng.integers(0, 21 * 24 * 60, n)), unit="min"
    )
    local = planned.tz_convert("Europe/Berlin")
    line = rng.choice(["X1", "X2", "X3"], n)
    line_effect = pd.Series(line).map({"X1": 0.0, "X2": 2.0, "X3": 5.0}).to_numpy()
    rush = np.isin(local.hour, [7, 8, 16, 17]) * 3.0
    return pd.DataFrame(
        {
            "planned_when": planned,
            "station_id": "900000001",
            "line_name": line,
            "product": "bus",
            "stop_id": rng.choice(["s1", "s2"], n),
            "direction": rng.choice(["north", "south"], n),
            "hour": local.hour,
            "minute_of_day": local.hour * 60 + local.minute,
            "weekday": local.day_of_week,
            "is_weekend": (local.day_of_week >= 5).astype(int),
            "temperature_c": np.nan,
            "precipitation_mm": np.nan,
            "wind_speed_kmh": np.nan,
            "delay_minutes": line_effect + rush + rng.normal(0, 0.5, n),
        }
    )
