from datetime import datetime, timezone

import httpx

from transit_delay import collector
from transit_delay.client import TransitClient
from transit_delay.config import Station
from transit_delay.storage import RAW_COLUMNS, read_observations

OBSERVED = datetime(2026, 3, 2, 8, 0, 0, tzinfo=timezone.utc)


def test_flatten_departure_maps_api_fields(api_response):
    dep = api_response["departures"][0]

    row = collector.flatten_departure(dep, "900013102", OBSERVED)

    assert list(row) == RAW_COLUMNS
    assert row["observed_at"] == "2026-03-02T08:00:00+00:00"
    assert row["trip_id"] == dep["tripId"]
    assert row["line_name"] == dep["line"]["name"]
    assert row["product"] == dep["line"]["product"]
    assert row["stop_id"] == dep["stop"]["id"]
    assert row["planned_when"] == dep["plannedWhen"]
    assert row["cancelled"] is False


def test_flatten_departure_keeps_cancelled_trip_without_times():
    dep = {
        "tripId": "t1",
        "plannedWhen": "2026-03-02T09:00:00+01:00",
        "when": None,
        "delay": None,
        "cancelled": True,
        "line": {"name": "S5", "product": "suburban"},
        "stop": {"id": "s"},
    }

    row = collector.flatten_departure(dep, "900", OBSERVED)

    assert row["cancelled"] is True
    assert row["when"] == ""
    assert row["delay_seconds"] == ""


def test_flatten_departure_keeps_zero_delay_distinct_from_missing():
    dep = {"tripId": "t1", "plannedWhen": "2026-03-02T09:00:00+01:00", "delay": 0}
    assert collector.flatten_departure(dep, "900", OBSERVED)["delay_seconds"] == 0


def test_flatten_departure_skips_rows_without_key():
    assert collector.flatten_departure({"plannedWhen": "x"}, "900", OBSERVED) is None
    assert collector.flatten_departure({"tripId": "t"}, "900", OBSERVED) is None


def test_poll_once_writes_rows_and_skips_failing_station(api_response, tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/stops/bad/" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, json=api_response)

    client = TransitClient("https://api.test", "t", transport=httpx.MockTransport(handler))
    stations = [Station("bad", "Broken"), Station("900013102", "Kottbusser Tor")]

    written = collector.poll_once(client, stations, tmp_path, now=lambda: OBSERVED)

    assert written == 3
    stored = read_observations(tmp_path / "departures_2026-03-02.csv")
    assert len(stored) == 3
    assert set(stored["station_id"]) == {"900013102"}


def test_run_stops_after_max_polls_and_appends(api_response, tmp_path):
    client = TransitClient(
        "https://api.test",
        "t",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=api_response)),
    )

    total = collector.run(
        client, [Station("900013102", "Kottbusser Tor")], tmp_path, interval_seconds=0, max_polls=2
    )

    assert total == 6
    assert len(read_observations(tmp_path)) == 6
