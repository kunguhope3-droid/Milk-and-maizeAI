"""Maize market price recording, comparison, and analysis across Kenyan markets."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from modules.config import MAIZE_COLUMNS, MAIZE_FILE, SUPPORTED_MARKETS
from modules.data_processing import atomic_save_csv, load_maize_prices


def validate_maize_price(
    market: str, price_date: date | datetime | str, price: float
) -> tuple[bool, str, str, str, float]:
    """Validate market name, recording date, and positive KSh price."""
    clean_market = (market or "").strip().title()
    if not clean_market:
        return False, "Please select or enter a market name.", "", "", 0.0

    parsed_date = pd.to_datetime(price_date, errors="coerce")
    if pd.isna(parsed_date):
        return False, "Please enter a valid price date.", "", "", 0.0

    try:
        numeric_price = float(price)
    except (TypeError, ValueError):
        return False, "Maize price must be a numeric value in KSh.", "", "", 0.0

    if numeric_price <= 0:
        return False, "Maize price must be greater than KSh 0.", "", "", 0.0

    return (
        True,
        "Valid maize price record.",
        clean_market,
        parsed_date.strftime("%Y-%m-%d"),
        round(numeric_price, 2),
    )


def record_maize_price(
    market: str,
    price_date: date | datetime | str,
    price: float,
    file_path: Path = MAIZE_FILE,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and save a maize market price record persistently."""
    is_valid, message, clean_market, date_str, clean_price = validate_maize_price(
        market, price_date, price
    )
    if not is_valid:
        return False, message, None

    maize_df = load_maize_prices(file_path)
    record = {"Market": clean_market, "Date": date_str, "Price": clean_price}

    # Replace existing entry if same Market + Date, otherwise append
    mask = (maize_df["Market"] == clean_market) & (maize_df["Date"] == date_str)
    action = "updated" if mask.any() else "recorded"
    maize_df = maize_df.loc[~mask]
    updated = pd.concat([maize_df, pd.DataFrame([record])], ignore_index=True)
    updated = updated.sort_values(["Market", "Date"]).reset_index(drop=True)
    atomic_save_csv(updated, file_path, MAIZE_COLUMNS)

    return (
        True,
        f"Maize price {action}: {clean_market} on {date_str} at KSh {clean_price:,.2f}.",
        record,
    )


def get_available_markets(maize_df: pd.DataFrame) -> list[str]:
    """Return ordered markets prioritizing Eldoret, Kitale, and Nakuru."""
    present = list(maize_df["Market"].unique()) if not maize_df.empty else []
    ordered = [m for m in SUPPORTED_MARKETS if m in present or not present]
    extras = sorted(m for m in present if m not in SUPPORTED_MARKETS)
    return ordered + extras


def get_latest_market_prices(maize_df: pd.DataFrame) -> pd.DataFrame:
    """Return the most recent price record for each market."""
    if maize_df.empty:
        return pd.DataFrame(columns=MAIZE_COLUMNS)

    df = maize_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    latest = (
        df.sort_values("Date")
        .groupby("Market", as_index=False)
        .tail(1)
        .sort_values("Price", ascending=False)
        .reset_index(drop=True)
    )
    latest["Date"] = latest["Date"].dt.strftime("%Y-%m-%d")
    return latest[["Market", "Date", "Price"]]


def get_highest_selling_market(maize_df: pd.DataFrame) -> dict[str, Any] | None:
    """Identify the market with the highest latest selling price."""
    latest = get_latest_market_prices(maize_df)
    if latest.empty:
        return None
    top_row = latest.loc[latest["Price"].idxmax()]
    return {
        "Market": str(top_row["Market"]),
        "Date": str(top_row["Date"]),
        "Price": float(top_row["Price"]),
    }


def get_comparative_market_analysis(maize_df: pd.DataFrame) -> pd.DataFrame:
    """Build a comparative statistical table across all recorded maize markets."""
    columns = [
        "Market",
        "Records",
        "Latest Date",
        "Latest Price (KSh)",
        "Previous Price (KSh)",
        "Change (KSh)",
        "Change (%)",
        "Average Price (KSh)",
        "Min Price (KSh)",
        "Max Price (KSh)",
    ]
    if maize_df.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for market in get_available_markets(maize_df):
        m_df = maize_df[maize_df["Market"] == market].sort_values("Date")
        if m_df.empty:
            continue
        latest_price = float(m_df["Price"].iloc[-1])
        prev_price = float(m_df["Price"].iloc[-2]) if len(m_df) >= 2 else latest_price
        delta = latest_price - prev_price
        pct = (delta / prev_price * 100.0) if prev_price > 0 and len(m_df) >= 2 else 0.0

        rows.append(
            {
                "Market": market,
                "Records": int(len(m_df)),
                "Latest Date": str(m_df["Date"].iloc[-1]),
                "Latest Price (KSh)": round(latest_price, 2),
                "Previous Price (KSh)": round(prev_price, 2),
                "Change (KSh)": round(delta, 2),
                "Change (%)": round(pct, 2),
                "Average Price (KSh)": round(float(m_df["Price"].mean()), 2),
                "Min Price (KSh)": round(float(m_df["Price"].min()), 2),
                "Max Price (KSh)": round(float(m_df["Price"].max()), 2),
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(rows)
        .sort_values("Latest Price (KSh)", ascending=False)
        .reset_index(drop=True)
    )


def calculate_net_market_returns(
    latest_prices_df: pd.DataFrame, transport_costs: dict[str, float]
) -> pd.DataFrame:
    """Estimate net selling price per unit after subtracting user-supplied transport/selling costs."""
    if latest_prices_df.empty:
        return pd.DataFrame(
            columns=["Market", "Gross Price (KSh)", "Selling & Transport Cost (KSh)", "Estimated Net Return (KSh)"]
        )

    rows = []
    for _, row in latest_prices_df.iterrows():
        market = str(row["Market"])
        gross = float(row["Price"])
        cost = max(0.0, float(transport_costs.get(market, 0.0)))
        rows.append(
            {
                "Market": market,
                "Gross Price (KSh)": round(gross, 2),
                "Selling & Transport Cost (KSh)": round(cost, 2),
                "Estimated Net Return (KSh)": round(gross - cost, 2),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("Estimated Net Return (KSh)", ascending=False)
        .reset_index(drop=True)
    )
