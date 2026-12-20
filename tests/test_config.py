from pathlib import Path

import pytest

from transit_delay import config


def test_load_stations_reads_ids_as_strings(tmp_path):
    path = tmp_path / "stations.yaml"
    path.write_text("stations:\n  - {id: 900100003, name: Alexanderplatz}\n")

    stations = config.load_stations(path)

    assert stations == [config.Station(id="900100003", name="Alexanderplatz")]


def test_repository_station_file_is_valid():
    assert len(config.load_stations(Path(__file__).parents[1] / "config" / "stations.yaml")) >= 1


@pytest.mark.parametrize(
    "content",
    [
        "stations: []\n",
        "stations:\n  - {name: no id}\n",
        "stations:\n  - {id: 1, name: a}\n  - {id: 1, name: b}\n",
    ],
)
def test_load_stations_rejects_bad_files(tmp_path, content):
    path = tmp_path / "stations.yaml"
    path.write_text(content)

    with pytest.raises(ValueError):
        config.load_stations(path)


def test_base_url_can_be_overridden(monkeypatch):
    monkeypatch.setenv("TRANSIT_API_BASE_URL", "https://v6.bvg.transport.rest/")
    assert config.base_url() == "https://v6.bvg.transport.rest"
