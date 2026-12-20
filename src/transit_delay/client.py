"""HTTP client for the VBB/BVG transport.rest departures endpoint."""

from __future__ import annotations

import time
from typing import Any

import httpx

RETRY_STATUS = {429, 500, 502, 503, 504}


class TransitApiError(RuntimeError):
    """The API did not return usable data after all retries."""


class TransitClient:
    def __init__(
        self,
        base_url: str,
        user_agent: str,
        *,
        timeout: float = 20.0,
        max_retries: int = 3,
        backoff_seconds: float = 2.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "TransitClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def departures(self, station_id: str, *, duration_minutes: int = 20) -> list[dict[str, Any]]:
        params = {
            "duration": duration_minutes,
            "results": 500,  # effectively "everything in the time window"
            "remarks": "false",
        }
        payload = self._get_json(f"/stops/{station_id}/departures", params)
        # v6 wraps the list in an object; v5 returned the bare list.
        departures = payload.get("departures") if isinstance(payload, dict) else payload
        if not isinstance(departures, list):
            raise TransitApiError(f"unexpected response shape for station {station_id}")
        return departures

    def _get_json(self, path: str, params: dict[str, Any]) -> Any:
        last_error = "no attempt made"
        for attempt in range(self._max_retries + 1):
            if attempt:
                time.sleep(self._backoff_seconds * 2 ** (attempt - 1))
            try:
                response = self._http.get(path, params=params)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code in RETRY_STATUS:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.status_code != 200:
                raise TransitApiError(f"GET {path} returned HTTP {response.status_code}")
            try:
                return response.json()
            except ValueError:
                last_error = "response was not JSON"
        raise TransitApiError(f"GET {path} failed after {self._max_retries + 1} attempts: {last_error}")
