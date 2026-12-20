"""Gradient-boosting delay model, naive baselines and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from transit_delay.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

MIN_ROWS = 50
# Below this span the test set cannot cover every weekday and hour.
RECOMMENDED_SPAN_DAYS = 14
ON_TIME_TOLERANCE_MINUTES = 1.0


@dataclass
class TrainingResult:
    pipeline: Pipeline
    metrics: dict
    by_line: pd.DataFrame
    by_hour: pd.DataFrame


def time_split(dataset: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by scheduled time; a random split would leak the same minutes into both sides."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = dataset.sort_values("planned_when").reset_index(drop=True)
    cut = int(len(ordered) * (1.0 - test_fraction))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def _observed_numeric(frame: pd.DataFrame) -> list[str]:
    # scikit-learn 1.9 cannot bin a column with no values, which is every weather column
    # when the dataset was built without --weather.
    return [column for column in NUMERIC_FEATURES if frame[column].notna().any()]


def build_pipeline(random_state: int = 0) -> Pipeline:
    # Unseen categories become NaN, which the model treats as missing.
    # max_categories keeps each column under the model's limit of 255 categories.
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=250
    )
    columns = ColumnTransformer(
        [("categorical", encoder, CATEGORICAL_FEATURES), ("numeric", "passthrough", _observed_numeric)]
    )
    regressor = HistGradientBoostingRegressor(
        # Absolute error keeps a few very late trips from dominating the fit.
        loss="absolute_error",
        categorical_features=list(range(len(CATEGORICAL_FEATURES))),
        learning_rate=0.1,
        max_iter=300,
        early_stopping=True,
        random_state=random_state,
    )
    return Pipeline([("columns", columns), ("regressor", regressor)])


def line_median_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Predict each line's median training delay; unseen lines get the overall median."""
    overall = train[TARGET].median()
    per_line = train.groupby("line_name")[TARGET].median()
    return test["line_name"].map(per_line).fillna(overall).to_numpy()


def score(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    return {
        "mae_minutes": float(np.mean(np.abs(error))),
        "rmse_minutes": float(np.sqrt(np.mean(error**2))),
        "share_within_1_min": float(np.mean(np.abs(error) <= ON_TIME_TOLERANCE_MINUTES)),
    }


def _grouped_report(test: pd.DataFrame, group: str) -> pd.DataFrame:
    frame = test.assign(
        abs_err_model=(test["pred_model"] - test[TARGET]).abs(),
        abs_err_baseline=(test["pred_line_median"] - test[TARGET]).abs(),
    )
    report = frame.groupby(group).agg(
        n=(TARGET, "size"),
        mean_delay_minutes=(TARGET, "mean"),
        mae_model=("abs_err_model", "mean"),
        mae_line_median=("abs_err_baseline", "mean"),
    )
    return report.reset_index()


def train_and_evaluate(
    dataset: pd.DataFrame, *, test_fraction: float = 0.2, random_state: int = 0
) -> TrainingResult:
    if len(dataset) < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} labelled departures, got {len(dataset)}")

    train, test = time_split(dataset, test_fraction)
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]

    pipeline = build_pipeline(random_state)
    pipeline.fit(train[features], train[TARGET])

    test = test.copy()
    test["pred_model"] = pipeline.predict(test[features])
    test["pred_line_median"] = line_median_baseline(train, test)
    actual = test[TARGET].to_numpy()

    span = dataset["planned_when"].max() - dataset["planned_when"].min()
    span_days = span.total_seconds() / 86400
    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "data_span_days": round(span_days, 3),
        "test_starts_at": test["planned_when"].min().isoformat(),
        "models": {
            "always_on_time": score(actual, np.zeros(len(test))),
            "line_median": score(actual, test["pred_line_median"].to_numpy()),
            "gradient_boosting": score(actual, test["pred_model"].to_numpy()),
        },
    }
    if span_days < RECOMMENDED_SPAN_DAYS:
        metrics["warning"] = (
            f"data covers {span_days:.2f} days; scores from less than "
            f"{RECOMMENDED_SPAN_DAYS} days do not say how the model generalises"
        )

    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        by_line=_grouped_report(test, "line_name").sort_values("n", ascending=False),
        by_hour=_grouped_report(test, "hour").sort_values("hour"),
    )


def save_outputs(result: TrainingResult, *, model_path: str | Path, report_dir: str | Path) -> None:
    model_path = Path(model_path)
    report_dir = Path(report_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.pipeline, model_path)
    (report_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2) + "\n")
    result.by_line.to_csv(report_dir / "by_line.csv", index=False, float_format="%.3f")
    result.by_hour.to_csv(report_dir / "by_hour.csv", index=False, float_format="%.3f")


def format_summary(result: TrainingResult) -> str:
    m = result.metrics
    lines = [
        f"train rows: {m['n_train']}  test rows: {m['n_test']}  span: {m['data_span_days']} days",
        f"{'model':<20}{'MAE min':>10}{'RMSE min':>10}{'within 1 min':>14}",
    ]
    for name, s in m["models"].items():
        lines.append(
            f"{name:<20}{s['mae_minutes']:>10.3f}{s['rmse_minutes']:>10.3f}{s['share_within_1_min']:>14.3f}"
        )
    if "warning" in m:
        lines.append(f"WARNING: {m['warning']}")
    return "\n".join(lines)
