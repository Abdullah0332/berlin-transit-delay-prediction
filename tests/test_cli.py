import json
from pathlib import Path

import pandas as pd

from transit_delay import cli

SAMPLE = Path(__file__).parents[1] / "data" / "sample" / "departures_sample.csv.gz"


def test_build_then_train_on_committed_sample(tmp_path, capsys):
    dataset_path = tmp_path / "dataset.parquet"

    assert cli.main(["build", "--input", str(SAMPLE), "--output", str(dataset_path)]) == 0
    dataset = pd.read_parquet(dataset_path)
    assert len(dataset) > 100
    assert dataset["delay_minutes"].notna().all()

    code = cli.main(
        [
            "train",
            "--dataset", str(dataset_path),
            "--model", str(tmp_path / "model.joblib"),
            "--report-dir", str(tmp_path / "reports"),
        ]
    )

    assert code == 0
    metrics = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert set(metrics["models"]) == {"always_on_time", "line_median", "gradient_boosting"}
    # The sample covers well under a day, so the run must say so.
    assert "warning" in metrics
    assert "WARNING" in capsys.readouterr().out
