"""Station list and environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_BASE_URL = "https://v6.vbb.transport.rest"
DEFAULT_USER_AGENT = "berlin-transit-delay-prediction"


@dataclass(frozen=True)
class Station:
    id: str
    name: str


def load_stations(path: str | Path) -> list[Station]:
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}

    entries = doc.get("stations")
    if not entries:
        raise ValueError(f"{path}: no stations listed")

    stations = []
    for entry in entries:
        if not isinstance(entry, dict) or "id" not in entry or "name" not in entry:
            raise ValueError(f"{path}: each station needs an id and a name, got {entry!r}")
        stations.append(Station(id=str(entry["id"]), name=str(entry["name"])))

    ids = [s.id for s in stations]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate station ids")
    return stations


def base_url() -> str:
    return os.environ.get("TRANSIT_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def user_agent() -> str:
    return os.environ.get("TRANSIT_USER_AGENT", DEFAULT_USER_AGENT)
