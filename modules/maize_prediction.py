"""Machine-learning pipeline for 7-day maize market price forecasting."""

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
    MAIZE_FILE,
    MAIZE_MODEL_FILE,
    MIN_MAIZE_RECORDS_PER_MARKET,
    SUPPORTED_MARKETS,
)
from modules.data_processing import ensure_directories, load_maize_prices
from modules.maize_management import get_available_markets


def train_maize_models(
    maize_file: Path = MAIZE_FILE,
    model_file: Path = MAIZE_MODEL_FILE,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Train and chronologically evaluate separate Linear Regression models per market."""
    maize_df = load_maize_prices(maize_file)
    if maize_df.empty:
        raise ValueError("No maize price records found. Record or load maize prices before training.")

    maize_df = maize_df.copy()
    maize_df["Date"] = pd.to_datetime(maize_df["Date"])

    models: dict[str, Any] = {}
    skipped: dict[str, str] = {}

    markets_to_train = get_available_markets(maize_df)
    for market in markets_to_train:
        market_data = maize_df[maize_df["Market"] == market].sort_values("Date").copy()
        if len(market_data) < MIN_MAIZE_RECORDS_PER_MARKET:
            skipped[market] = (
                f"Needs at least {MIN_MAIZE_RECORDS_PER_MARKET} historical records "
                f"(currently {len(market_data)})."
            )
            continue

        start_date = market_data["Date"].min()
        last_date = market_data["Date"].max()
        market_data["Day"] = (market_data["Date"] - start_date).dt.days

        X = market_data[["Day"]]
        y = market_data["Price"].astype(float)

        # Chronological train/test split (earlier records -> train, latest -> test)
        n_rows = len(market_data)
        split_idx = n_rows - 2 if n_rows < 8 else max(3, int(n_rows * 0.75))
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

        # Retrain final model on full available history for the market
        final_model = LinearRegression()
        final_model.fit(X, y)

        models[market] = {
            "model": final_model,
            "algorithm": "LinearRegression",
            "start_date": start_date.strftime("%Y-%m-%d"),
            "last_date": last_date.strftime("%Y-%m-%d"),
            "n_records": int(n_rows),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "metrics": {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4) if r2 is not None else None,
            },
            "slope_per_day": round(float(final_model.coef_[0]), 2),
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    if not models:
        details = "; ".join(f"{k}: {v}" for k, v in skipped.items()) or "Insufficient records."
        raise ValueError(f"Could not train any maize market model. {details}")

    ensure_directories()
    joblib.dump(models, model_file)
    return models, skipped


def load_maize_models(model_file: Path = MAIZE_MODEL_FILE) -> tuple[dict[str, Any] | None, str | None]:
    """Load saved per-market maize prediction models safely."""
    if not model_file.exists():
        return None, "Maize prediction models file not found. Train the models first."

    try:
        loaded = joblib.load(model_file)
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not load maize models: {exc}"

    if not isinstance(loaded, dict) or not loaded:
        return None, "Saved maize models file is empty or invalid."

    return loaded, None


def forecast_maize_prices(
    maize_df: pd.DataFrame,
    models: dict[str, Any],
    horizon_days: int = FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    """Generate 7-day maize price predictions for every trained market."""
    if not models:
        return pd.DataFrame(columns=["Market", "Day_Number", "Date", "Predicted Price (KSh)"])

    df = maize_df.copy()
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])

    ordered_markets = [m for m in SUPPORTED_MARKETS if m in models] + sorted(
        m for m in models if m not in SUPPORTED_MARKETS
    )

    predictions = []
    for market in ordered_markets:
        details = models[market]
        model = details["model"]
        start_date = pd.to_datetime(details["start_date"])

        if not df.empty and (df["Market"] == market).any():
            last_date = df.loc[df["Market"] == market, "Date"].max()
        else:
            last_date = pd.to_datetime(details.get("last_date", details["start_date"]))

        for day_offset in range(1, horizon_days + 1):
            future_date = last_date + pd.Timedelta(days=day_offset)
            day_number = int((future_date - start_date).days)
            raw_pred = float(model.predict(pd.DataFrame({"Day": [day_number]}))[0])
            pred_price = max(0.0, raw_pred)

            predictions.append(
                {
                    "Market": market,
                    "Day_Number": day_offset,
                    "Date": future_date.strftime("%Y-%m-%d"),
                    "Predicted Price (KSh)": round(pred_price, 2),
                }
            )

    return pd.DataFrame(predictions)


def get_maize_evaluation_summary(models: dict[str, Any]) -> pd.DataFrame:
    """Return a formatted evaluation table across trained maize market models."""
    columns = [
        "Market",
        "Algorithm",
        "Records",
        "Train / Test Split",
        "MAE (KSh)",
        "RMSE (KSh)",
        "R² Score",
        "Daily Trend (KSh/day)",
        "Trained At",
    ]
    if not models:
        return pd.DataFrame(columns=columns)

    rows = []
    for market, details in models.items():
        metrics = details.get("metrics", {}) or {}
        r2_val = metrics.get("r2")
        rows.append(
            {
                "Market": market,
                "Algorithm": details.get("algorithm", "LinearRegression"),
                "Records": details.get("n_records", "N/A"),
                "Train / Test Split": f"{details.get('n_train', '?')} / {details.get('n_test', '?')}",
                "MAE (KSh)": metrics.get("mae", "N/A"),
                "RMSE (KSh)": metrics.get("rmse", "N/A"),
                "R² Score": f"{r2_val:.4f}" if r2_val is not None else "N/A",
                "Daily Trend (KSh/day)": details.get("slope_per_day", "N/A"),
                "Trained At": details.get("trained_at", "Unknown"),
            }
        )
    return pd.DataFrame(rows, columns=columns)
