import numpy as np
import pandas as pd

from tests.conftest import make_observation
from transit_delay import features
from transit_delay.weather import WEATHER_COLUMNS


def raw_frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_label_uses_last_observation_of_each_departure():
    raw = raw_frame(
        make_observation(observed_at="2026-03-02T07:50:00+00:00", delay_seconds=0,
                         when="2026-03-02T09:00:00+01:00"),
        make_observation(observed_at="2026-03-02T08:01:00+00:00", delay_seconds=120),
        make_observation(observed_at="2026-03-02T07:55:00+00:00", delay_seconds=60,
                         when="2026-03-02T09:01:00+01:00"),
    )

    labelled = features.label_departures(raw)

    assert len(labelled) == 1
    assert labelled["delay_minutes"].iloc[0] == 2.0


def test_same_trip_at_two_stops_is_two_departures():
    raw = raw_frame(
        make_observation(observed_at="2026-03-02T08:01:00+00:00"),
        make_observation(observed_at="2026-03-02T08:01:00+00:00", stop_id="other-stop"),
    )

    assert len(features.label_departures(raw)) == 2


def test_label_drops_departures_last_seen_long_before_leaving():
    # Last seen 10 minutes before the predicted departure: still only a forecast.
    raw = raw_frame(make_observation(observed_at="2026-03-02T07:52:00+00:00"))

    assert features.label_departures(raw).empty
    assert len(features.label_departures(raw, max_label_gap_seconds=900)) == 1


def test_label_drops_cancelled_and_trips_without_realtime_data():
    raw = raw_frame(
        make_observation(trip_id="cancelled", observed_at="2026-03-02T08:01:00+00:00",
                         cancelled="True", when="", delay_seconds=""),
        make_observation(trip_id="no-realtime", observed_at="2026-03-02T08:01:00+00:00",
                         delay_seconds=""),
        make_observation(trip_id="ok", observed_at="2026-03-02T08:01:00+00:00"),
    )

    labelled = features.label_departures(raw)

    assert list(labelled["trip_id"]) == ["ok"]


def test_early_departure_gives_negative_delay():
    raw = raw_frame(
        make_observation(observed_at="2026-03-02T07:58:30+00:00", delay_seconds=-60,
                         when="2026-03-02T08:59:00+01:00")
    )

    assert features.label_departures(raw)["delay_minutes"].iloc[0] == -1.0


def test_time_features_use_berlin_local_time():
    # 23:30 UTC on a Friday in summer is 01:30 on Saturday in Berlin (UTC+2).
    df = pd.DataFrame({"planned_when": pd.to_datetime(["2026-07-03T23:30:00Z"], utc=True)})

    out = features.add_time_features(df).iloc[0]

    assert (out["hour"], out["minute_of_day"], out["weekday"], out["is_weekend"]) == (1, 90, 5, 1)


class FakeWeather:
    def __init__(self):
        self.requested = None

    def hourly(self, start, end):
        self.requested = (start, end)
        return pd.DataFrame(
            {
                "hour_utc": pd.to_datetime(["2026-03-02T08:00:00Z"], utc=True),
                "temperature_c": [4.5],
                "precipitation_mm": [1.2],
                "wind_speed_kmh": [20.0],
            }
        )


def test_build_dataset_joins_weather_on_scheduled_hour():
    raw = raw_frame(
        make_observation(observed_at="2026-03-02T08:01:00+00:00"),
        # Scheduled 10:05 local = 09:05 UTC, an hour the fake provider has no row for.
        make_observation(trip_id="later", observed_at="2026-03-02T09:04:00+00:00",
                         planned_when="2026-03-02T10:05:00+01:00", when="2026-03-02T10:05:00+01:00",
                         delay_seconds=0),
    )
    weather = FakeWeather()

    dataset = features.build_dataset(raw, weather=weather)

    assert weather.requested[0] == pd.Timestamp("2026-03-02T08:00:00Z")
    assert dataset["temperature_c"].iloc[0] == 4.5
    assert dataset["precipitation_mm"].iloc[0] == 1.2
    assert np.isnan(dataset["temperature_c"].iloc[1])


def test_build_dataset_without_weather_has_stable_schema():
    raw = raw_frame(make_observation(observed_at="2026-03-02T08:01:00+00:00"))

    dataset = features.build_dataset(raw)

    expected = ["planned_when", "station_id", *features.CATEGORICAL_FEATURES,
                *features.NUMERIC_FEATURES, features.TARGET]
    assert list(dataset.columns) == expected
    assert dataset[WEATHER_COLUMNS].isna().all().all()
    assert dataset["hour"].iloc[0] == 9


def test_write_dataset_round_trips_through_parquet(tmp_path):
    dataset = features.build_dataset(raw_frame(make_observation(observed_at="2026-03-02T08:01:00+00:00")))
    path = tmp_path / "nested" / "dataset.parquet"

    features.write_dataset(dataset, path)

    restored = pd.read_parquet(path)
    assert restored["delay_minutes"].iloc[0] == 2.0
    assert str(restored["planned_when"].dt.tz) == "UTC"
