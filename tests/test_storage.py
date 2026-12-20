import pytest

from tests.conftest import make_observation
from transit_delay.storage import RAW_COLUMNS, append_observations, read_observations


def test_append_writes_header_once(tmp_path):
    append_observations([make_observation()], tmp_path, "2026-03-02")
    path = append_observations([make_observation(trip_id="trip-2")], tmp_path, "2026-03-02")

    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(RAW_COLUMNS)
    assert len(lines) == 3


def test_read_directory_concatenates_days(tmp_path):
    append_observations([make_observation()], tmp_path, "2026-03-02")
    append_observations([make_observation(trip_id="trip-2")], tmp_path, "2026-03-03")

    df = read_observations(tmp_path)

    assert list(df["trip_id"]) == ["trip-1", "trip-2"]
    # Everything stays a string so ids such as "0123" are not mangled.
    assert df["station_id"].iloc[0] == "900013102"


def test_read_empty_directory_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_observations(tmp_path)


def test_read_rejects_file_with_missing_columns(tmp_path):
    path = tmp_path / "departures_x.csv"
    path.write_text("observed_at,trip_id\n2026-03-02T08:00:00+00:00,t\n")

    with pytest.raises(ValueError, match="missing columns"):
        read_observations(path)
