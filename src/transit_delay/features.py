"""Turn raw poll observations into one labelled row per departure."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from transit_delay.weather import WEATHER_COLUMNS, WeatherProvider

log = logging.getLogger(__name__)

LOCAL_TZ = "Europe/Berlin"

DEPARTURE_KEY = ["trip_id", "stop_id", "planned_when"]

# A last observation older than this is still a forecast that could change, so it is not a label.
DEFAULT_MAX_LABEL_GAP_SECONDS = 180

CATEGORICAL_FEATURES = ["line_name", "product", "stop_id", "direction"]
NUMERIC_FEATURES = ["hour", "minute_of_day", "weekday", "is_weekend", *WEATHER_COLUMNS]
TARGET = "delay_minutes"


def label_departures(
    raw: pd.DataFrame, max_label_gap_seconds: int = DEFAULT_MAX_LABEL_GAP_SECONDS
) -> pd.DataFrame:
    """Reduce repeated observations to one row per departure with a final delay."""
    df = raw.copy()
    df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True)
    df["planned_when"] = pd.to_datetime(df["planned_when"], utc=True)
    df["when"] = pd.to_datetime(df["when"].replace("", None), utc=True)
    df["delay_seconds"] = pd.to_numeric(df["delay_seconds"], errors="coerce")
    df["cancelled"] = df["cancelled"].astype(str).str.lower().eq("true")

    df = df.sort_values("observed_at").drop_duplicates(DEPARTURE_KEY, keep="last")

    n_departures = len(df)

    n_cancelled = int(df["cancelled"].sum())
    df = df[~df["cancelled"] & df["delay_seconds"].notna() & df["when"].notna()]
    n_with_delay = len(df)

    seconds_before_departure = (df["when"] - df["observed_at"]).dt.total_seconds()
    df = df[seconds_before_departure <= max_label_gap_seconds]
    log.info(
        "%d departures: %d cancelled, %d without realtime data, %d not yet departed, %d labelled",
        n_departures,
        n_cancelled,
        n_departures - n_cancelled - n_with_delay,
        n_with_delay - len(df),
        len(df),
    )

    df[TARGET] = df["delay_seconds"] / 60.0
    return df.reset_index(drop=True)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features from the scheduled departure time in Berlin local time."""
    local = df["planned_when"].dt.tz_convert(LOCAL_TZ)
    out = df.copy()
    out["hour"] = local.dt.hour
    out["minute_of_day"] = local.dt.hour * 60 + local.dt.minute
    out["weekday"] = local.dt.day_of_week  # Monday = 0
    out["is_weekend"] = (local.dt.day_of_week >= 5).astype(int)
    return out


def add_weather(df: pd.DataFrame, weather: WeatherProvider | None) -> pd.DataFrame:
    """Join hourly weather on the scheduled hour. Without a provider the columns are NaN."""
    out = df.copy()
    if weather is None or out.empty:
        for column in WEATHER_COLUMNS:
            out[column] = np.nan
        return out

    out["hour_utc"] = out["planned_when"].dt.floor("h")
    table = weather.hourly(out["hour_utc"].min(), out["hour_utc"].max())
    table = table[["hour_utc", *WEATHER_COLUMNS]].drop_duplicates("hour_utc")
    # Both sides must use the same datetime resolution for the merge key.
    table["hour_utc"] = table["hour_utc"].astype(out["hour_utc"].dtype)
    out = out.merge(table, on="hour_utc", how="left")
    return out.drop(columns="hour_utc")


def build_dataset(
    raw: pd.DataFrame,
    *,
    weather: WeatherProvider | None = None,
    max_label_gap_seconds: int = DEFAULT_MAX_LABEL_GAP_SECONDS,
) -> pd.DataFrame:
    df = label_departures(raw, max_label_gap_seconds)
    df = add_time_features(df)
    df = add_weather(df, weather)
    columns = ["planned_when", "station_id", *CATEGORICAL_FEATURES, *NUMERIC_FEATURES, TARGET]
    return df[columns].sort_values("planned_when").reset_index(drop=True)


def write_dataset(dataset: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(path, index=False)
