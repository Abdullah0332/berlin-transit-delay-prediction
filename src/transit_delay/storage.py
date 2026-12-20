"""Raw observation storage: one append-only CSV file per UTC day."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "observed_at",
    "trip_id",
    "station_id",  # the station that was polled
    "stop_id",  # the platform-level stop the vehicle leaves from
    "stop_name",
    "line_name",
    "product",
    "operator",
    "direction",
    "planned_when",
    "when",  # empty if cancelled
    "delay_seconds",  # empty if the API has no realtime data for the trip
    "cancelled",
    "prognosis_type",
]


def append_observations(rows: list[dict], raw_dir: str | Path, day: str) -> Path:
    """Append rows to the CSV for `day` (YYYY-MM-DD), creating it with a header if new."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"departures_{day}.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
    return path


def read_observations(path: str | Path) -> pd.DataFrame:
    """Read raw observations from a CSV file (optionally gzipped) or a directory of them."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("departures_*.csv*"))
        if not files:
            raise FileNotFoundError(f"no departures_*.csv files in {path}")
    else:
        files = [path]

    frames = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in files]
    df = pd.concat(frames, ignore_index=True)

    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"raw data is missing columns: {sorted(missing)}")
    return df[RAW_COLUMNS]
