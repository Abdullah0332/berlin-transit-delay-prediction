import json

import joblib
import numpy as np
import pandas as pd
import pytest

from transit_delay import model
from transit_delay.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def test_time_split_puts_latest_rows_in_test(synthetic_dataset):
    shuffled = synthetic_dataset.sample(frac=1.0, random_state=1)

    train, test = model.time_split(shuffled, test_fraction=0.25)

    assert len(test) == 750
    assert train["planned_when"].max() <= test["planned_when"].min()


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_time_split_rejects_bad_fraction(synthetic_dataset, fraction):
    with pytest.raises(ValueError):
        model.time_split(synthetic_dataset, fraction)


def test_line_median_baseline_falls_back_for_unseen_line():
    train = pd.DataFrame({"line_name": ["A", "A", "A", "B"], "delay_minutes": [1.0, 2.0, 9.0, 4.0]})
    test = pd.DataFrame({"line_name": ["A", "B", "NEW"]})

    predicted = model.line_median_baseline(train, test)

    assert list(predicted) == [2.0, 4.0, 3.0]


def test_score_values():
    scores = model.score(np.array([0.0, 2.0, 4.0]), np.array([0.0, 0.0, 0.0]))

    assert scores["mae_minutes"] == pytest.approx(2.0)
    assert scores["rmse_minutes"] == pytest.approx(np.sqrt(20 / 3))
    assert scores["share_within_1_min"] == pytest.approx(1 / 3)


def test_model_beats_baselines_on_synthetic_data(synthetic_dataset):
    result = model.train_and_evaluate(synthetic_dataset)
    scores = result.metrics["models"]

    # The synthetic delay depends on line and hour; the line median knows only the line.
    assert scores["gradient_boosting"]["mae_minutes"] < scores["line_median"]["mae_minutes"]
    assert scores["line_median"]["mae_minutes"] < scores["always_on_time"]["mae_minutes"]
    assert result.metrics["n_train"] + result.metrics["n_test"] == len(synthetic_dataset)
    assert "warning" not in result.metrics


def test_reports_cover_every_test_row(synthetic_dataset):
    result = model.train_and_evaluate(synthetic_dataset)

    assert result.by_line["n"].sum() == result.metrics["n_test"]
    assert result.by_hour["n"].sum() == result.metrics["n_test"]
    assert set(result.by_line["line_name"]) == {"X1", "X2", "X3"}
    assert list(result.by_hour["hour"]) == sorted(result.by_hour["hour"])


def test_short_data_span_adds_warning(synthetic_dataset):
    first_days = synthetic_dataset[
        synthetic_dataset["planned_when"] < pd.Timestamp("2026-03-05", tz="UTC")
    ]

    result = model.train_and_evaluate(first_days)

    assert "warning" in result.metrics


def test_too_few_rows_raises(synthetic_dataset):
    with pytest.raises(ValueError, match="at least"):
        model.train_and_evaluate(synthetic_dataset.head(10))


def test_pipeline_predicts_for_unseen_categories_and_missing_weather(synthetic_dataset):
    pipeline = model.build_pipeline()
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
    pipeline.fit(synthetic_dataset[features], synthetic_dataset["delay_minutes"])

    unseen = synthetic_dataset[features].head(5).copy()
    unseen["line_name"] = "NEVER-SEEN"
    unseen["direction"] = "nowhere"

    assert np.isfinite(pipeline.predict(unseen)).all()


def test_save_outputs_writes_model_and_reports(synthetic_dataset, tmp_path):
    result = model.train_and_evaluate(synthetic_dataset)

    model.save_outputs(result, model_path=tmp_path / "m" / "model.joblib", report_dir=tmp_path / "r")

    metrics = json.loads((tmp_path / "r" / "metrics.json").read_text())
    assert metrics["n_test"] == result.metrics["n_test"]
    assert list(pd.read_csv(tmp_path / "r" / "by_line.csv").columns) == [
        "line_name", "n", "mean_delay_minutes", "mae_model", "mae_line_median"
    ]
    assert (tmp_path / "r" / "by_hour.csv").exists()
    restored = joblib.load(tmp_path / "m" / "model.joblib")
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
    assert len(restored.predict(synthetic_dataset[features].head(3))) == 3
