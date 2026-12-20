"""Poll departures for a list of stations and append them to the raw store."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from transit_delay.client import TransitApiError, TransitClient
from transit_delay.config import Station
from transit_delay.storage import append_observations

log = logging.getLogger(__name__)


def flatten_departure(dep: dict[str, Any], station_id: str, observed_at: datetime) -> dict | None:
    """Return a flat row, or None if the departure has no trip id or scheduled time."""
    trip_id = dep.get("tripId")
    planned_when = dep.get("plannedWhen")
    if not trip_id or not planned_when:
        return None

    stop = dep.get("stop") or {}
    line = dep.get("line") or {}
    operator = line.get("operator") or {}
    delay = dep.get("delay")

    return {
        "observed_at": observed_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "trip_id": trip_id,
        "station_id": station_id,
        "stop_id": stop.get("id", ""),
        "stop_name": stop.get("name", ""),
        "line_name": line.get("name", ""),
        "product": line.get("product", ""),
        "operator": operator.get("id", ""),
        "direction": dep.get("direction") or "",
        "planned_when": planned_when,
        "when": dep.get("when") or "",
        "delay_seconds": "" if delay is None else int(delay),
        "cancelled": bool(dep.get("cancelled", False)),
        "prognosis_type": dep.get("prognosisType") or "",
    }


def poll_once(
    client: TransitClient,
    stations: list[Station],
    raw_dir: str | Path,
    *,
    duration_minutes: int = 20,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> int:
    """Fetch every station once and append the rows; a failing station is logged and skipped."""
    rows: list[dict] = []
    poll_started = now()
    for station in stations:
        # Stamp each station separately: a poll of many stations takes several seconds.
        observed_at = now()
        try:
            departures = client.departures(station.id, duration_minutes=duration_minutes)
        except TransitApiError as exc:
            log.warning("skipping %s (%s): %s", station.name, station.id, exc)
            continue
        for dep in departures:
            row = flatten_departure(dep, station.id, observed_at)
            if row is not None:
                rows.append(row)

    if rows:
        append_observations(rows, raw_dir, day=poll_started.astimezone(timezone.utc).strftime("%Y-%m-%d"))
    return len(rows)


def run(
    client: TransitClient,
    stations: list[Station],
    raw_dir: str | Path,
    *,
    interval_seconds: float = 60.0,
    max_polls: int | None = None,
    duration_minutes: int = 20,
) -> int:
    total = 0
    polls = 0
    try:
        while max_polls is None or polls < max_polls:
            started = time.monotonic()
            written = poll_once(client, stations, raw_dir, duration_minutes=duration_minutes)
            polls += 1
            total += written
            log.info("poll %d: %d rows (total %d)", polls, written, total)
            if max_polls is not None and polls >= max_polls:
                break
            # Sleep for what is left of the interval so polls stay evenly spaced.
            time.sleep(max(0.0, interval_seconds - (time.monotonic() - started)))
    except KeyboardInterrupt:
        log.info("interrupted after %d polls", polls)
    return total
