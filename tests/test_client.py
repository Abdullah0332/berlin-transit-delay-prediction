import httpx
import pytest

from transit_delay.client import TransitApiError, TransitClient


def make_client(handler) -> TransitClient:
    return TransitClient(
        "https://api.test",
        "test-agent",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        backoff_seconds=0,
    )


def test_departures_unwraps_v6_response_and_sends_user_agent(api_response):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["duration"] = request.url.params["duration"]
        seen["agent"] = request.headers["user-agent"]
        return httpx.Response(200, json=api_response)

    with make_client(handler) as client:
        departures = client.departures("900013102", duration_minutes=15)

    assert len(departures) == 3
    assert seen == {"path": "/stops/900013102/departures", "duration": "15", "agent": "test-agent"}


def test_departures_accepts_bare_list():
    with make_client(lambda request: httpx.Response(200, json=[{"tripId": "t"}])) as client:
        assert client.departures("1") == [{"tripId": "t"}]


def test_retries_on_server_error_then_succeeds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"departures": []})

    with make_client(handler) as client:
        assert client.departures("1") == []
    assert len(calls) == 3


def test_gives_up_after_max_retries():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("no route")

    with make_client(handler) as client, pytest.raises(TransitApiError, match="3 attempts"):
        client.departures("1")
    assert len(calls) == 3


def test_client_error_is_not_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    with make_client(handler) as client, pytest.raises(TransitApiError, match="404"):
        client.departures("nope")
    assert len(calls) == 1


def test_unexpected_shape_raises():
    with make_client(lambda request: httpx.Response(200, json={"error": "x"})) as client:
        with pytest.raises(TransitApiError, match="unexpected response shape"):
            client.departures("1")
