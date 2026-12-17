"""Machine-learning pipeline for 7-day milk production forecasting."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from modules.config import (
    FORECAST_HORIZON_DAYS,
    MILK_FILE,
    MILK_MODEL_FILE,
    MIN_FARMER_HISTORY_FOR_FORECAST,
    MIN_MILK_LAG_ROWS_FOR_TRAINING,
    MIN_MILK_RECORDS_FOR_TRAINING,
)
from modules.data_processing import ensure_directories, load_milk_records
from modules.milk_management import get_farmer_milk_history


def prepare_milk_training_data(milk_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate daily milk per farmer and build lag features without future leakage."""
    if milk_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = milk_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Litres"] = pd.to_numeric(df["Litres"], errors="coerce")
    df = df.dropna(subset=["Farmer ID", "Date", "Litres"])
    df = df[df["Litres"] > 0]

    # Aggregate multiple recordings on the same day for a farmer into daily yield
    daily_milk = (
        df.groupby(["Farmer ID", "Date"], as_index=False)["Litres"]
        .sum()
        .sort_values(["Farmer ID", "Date"])
        .reset_index(drop=True)
    )

    daily_milk["Previous_Day"] = daily_milk.groupby("Farmer ID")["Litres"].shift(1)
    daily_milk["Two_Days_Before"] = daily_milk.groupby("Farmer ID")["Litres"].shift(2)

    lagged = daily_milk.dropna(subset=["Previous_Day", "Two_Days_Before"]).copy()
    lagged = lagged.sort_values(["Date", "Farmer ID"]).reset_index(drop=True)
    return daily_milk, lagged


def train_milk_model(
    milk_file: Path = MILK_FILE,
    model_file: Path = MILK_MODEL_FILE,
) -> dict[str, Any]:
    """Train, chronologically evaluate, and persist the Linear Regression milk model."""
    milk_df = load_milk_records(milk_file)
    daily_milk, lagged = prepare_milk_training_data(milk_df)

    if len(daily_milk) < MIN_MILK_RECORDS_FOR_TRAINING:
        raise ValueError(
            f"At least {MIN_MILK_RECORDS_FOR_TRAINING} daily milk records are required to train "
            f"(currently {len(daily_milk)})."
        )

    if len(lagged) < MIN_MILK_LAG_ROWS_FOR_TRAINING:
        raise ValueError(
            f"Not enough historical lag records to train the model: need at least "
            f"{MIN_MILK_LAG_ROWS_FOR_TRAINING} lagged rows (at least 3 sequential days per farmer), "
            f"currently {len(lagged)}."
        )

    feature_cols = ["Previous_Day", "Two_Days_Before"]
    X = lagged[feature_cols]
    y = lagged["Litres"]

    # Chronological holdout split prevents future-to-past data leakage
    n_rows = len(lagged)
    split_idx = max(2, min(n_rows - 1, int(n_rows * 0.75)))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    eval_model = LinearRegression()
    eval_model.fit(X_train, y_train)
    test_preds = eval_model.predict(X_test)

    mae = float(mean_absolute_error(y_test, test_preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    r2: float | None = None
    if len(y_test) >= 2 and float(np.var(y_test)) > 0:
        r2 = float(r2_score(y_test, test_preds))

    final_model = LinearRegression()
    final_model.fit(X, y)

    artifact: dict[str, Any] = {
        "model": final_model,
        "algorithm": "LinearRegression",
        "feature_names": feature_cols,
        "metrics": {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4) if r2 is not None else None,
            "n_daily_records": int(len(daily_milk)),
            "n_feature_rows": int(n_rows),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    ensure_directories()
    joblib.dump(artifact, model_file)
    return artifact


def load_milk_model(model_file: Path = MILK_MODEL_FILE) -> tuple[dict[str, Any] | None, str | None]:
    """Load the saved milk prediction model artifact safely."""
    if not model_file.exists():
        return None, "Milk prediction model file not found. Train the model first."

    try:
        loaded = joblib.load(model_file)
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not load milk model: {exc}"

    # Normalize legacy raw LinearRegression pickles if present
    if hasattr(loaded, "predict"):
        return {
            "model": loaded,
            "algorithm": type(loaded).__name__,
            "feature_names": ["Previous_Day", "Two_Days_Before"],
            "metrics": None,
            "trained_at": "Unknown",
        }, None

    if isinstance(loaded, dict) and "model" in loaded:
        return loaded, None

    return None, "Saved milk model format is unrecognized. Please retrain the model."


def forecast_farmer_milk(
    farmer_id: str,
    milk_df: pd.DataFrame,
    model_artifact: dict[str, Any],
    horizon_days: int = FORECAST_HORIZON_DAYS,
) -> tuple[pd.DataFrame | None, str | None]:
    """Generate an iterative multi-day forecast for one registered farmer."""
    if not model_artifact or "model" not in model_artifact:
        return None, "Milk prediction model is not loaded."

    history = get_farmer_milk_history(farmer_id, milk_df)
    if len(history) < MIN_FARMER_HISTORY_FOR_FORECAST:
        return (
            None,
            f"Farmer {farmer_id} currently has {len(history)} daily milk record(s). "
            f"At least {MIN_FARMER_HISTORY_FOR_FORECAST} daily records are required before generating a 7-day forecast.",
        )

    model = model_artifact["model"]
    previous = history["Litres"].astype(float).tolist()
    last_date = pd.to_datetime(history["Date"]).max()

    forecast_rows = []
    for day_offset in range(1, horizon_days + 1):
        features = pd.DataFrame(
            [
                {
                    "Previous_Day": previous[-1],
                    "Two_Days_Before": previous[-2],
                }
            ]
        )
        raw_pred = float(model.predict(features)[0])
        pred_litres = max(0.0, raw_pred)
        future_date = last_date + pd.Timedelta(days=day_offset)

        forecast_rows.append(
            {
                "Day": f"Day +{day_offset}",
                "Day_Number": day_offset,
                "Date": future_date.strftime("%Y-%m-%d"),
                "Predicted Milk (Litres)": round(pred_litres, 2),
            }
        )
        previous.append(pred_litres)

    return pd.DataFrame(forecast_rows), None
