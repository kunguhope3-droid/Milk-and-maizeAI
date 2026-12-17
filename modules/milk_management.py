"""Milk production recording, validation, aggregation, and trend helpers."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from modules.config import FARMERS_FILE, MILK_COLUMNS, MILK_FILE
from modules.data_processing import atomic_save_csv, load_farmers, load_milk_records


def validate_milk_record(
    farmer_id: str,
    record_date: date | datetime | str,
    litres: float,
    farmers_df: pd.DataFrame,
) -> tuple[bool, str, str, float]:
    """Validate farmer existence, date format, and positive milk litres."""
    clean_id = (farmer_id or "").strip()
    if not clean_id:
        return False, "Please select a registered farmer.", "", 0.0

    if farmers_df.empty or clean_id not in set(farmers_df["Farmer ID"].astype(str)):
        return False, f"Farmer ID '{clean_id}' is not registered.", "", 0.0

    parsed_date = pd.to_datetime(record_date, errors="coerce")
    if pd.isna(parsed_date):
        return False, "Please provide a valid recording date.", "", 0.0

    try:
        numeric_litres = float(litres)
    except (TypeError, ValueError):
        return False, "Milk production must be a numeric value in litres.", "", 0.0

    if numeric_litres <= 0:
        return False, "Milk production must be greater than 0 litres.", "", 0.0

    return True, "Valid milk record.", parsed_date.strftime("%Y-%m-%d"), round(numeric_litres, 2)


def record_milk_production(
    farmer_id: str,
    record_date: date | datetime | str,
    litres: float,
    farmers_file: Path = FARMERS_FILE,
    milk_file: Path = MILK_FILE,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and append a daily milk production record persistently."""
    farmers_df = load_farmers(farmers_file)
    is_valid, message, date_str, clean_litres = validate_milk_record(
        farmer_id, record_date, litres, farmers_df
    )
    if not is_valid:
        return False, message, None

    milk_df = load_milk_records(milk_file)
    record = {
        "Farmer ID": farmer_id.strip(),
        "Date": date_str,
        "Litres": clean_litres,
    }
    updated = pd.concat([milk_df, pd.DataFrame([record])], ignore_index=True)
    updated = updated.sort_values(["Date", "Farmer ID"]).reset_index(drop=True)
    atomic_save_csv(updated, milk_file, MILK_COLUMNS)
    return True, f"Milk production record saved ({clean_litres:.2f} L on {date_str}).", record


def get_enriched_milk_records(
    milk_df: pd.DataFrame, farmers_df: pd.DataFrame
) -> pd.DataFrame:
    """Join milk records with farmer Name and Location for display and filtering."""
    if milk_df.empty:
        return pd.DataFrame(columns=["Farmer ID", "Name", "Location", "Date", "Litres"])

    merged = milk_df.merge(
        farmers_df[["Farmer ID", "Name", "Location"]],
        on="Farmer ID",
        how="left",
    )
    merged["Name"] = merged["Name"].fillna("Unknown Farmer")
    merged["Location"] = merged["Location"].fillna("Unknown")
    merged = merged.sort_values(["Date", "Farmer ID"], ascending=[False, True])
    return merged[["Farmer ID", "Name", "Location", "Date", "Litres"]].reset_index(drop=True)


def get_farmer_milk_history(farmer_id: str, milk_df: pd.DataFrame) -> pd.DataFrame:
    """Return chronologically sorted daily milk totals for an individual farmer."""
    if milk_df.empty or not farmer_id:
        return pd.DataFrame(columns=["Farmer ID", "Date", "Litres"])

    subset = milk_df[milk_df["Farmer ID"] == farmer_id].copy()
    if subset.empty:
        return pd.DataFrame(columns=["Farmer ID", "Date", "Litres"])

    subset["Date"] = pd.to_datetime(subset["Date"])
    daily = (
        subset.groupby("Date", as_index=False)["Litres"]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )
    daily["Farmer ID"] = farmer_id
    return daily[["Farmer ID", "Date", "Litres"]]


def get_daily_milk_totals(milk_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total milk production across all farmers by date."""
    if milk_df.empty:
        return pd.DataFrame(columns=["Date", "Litres"])

    df = milk_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    return (
        df.groupby("Date", as_index=False)["Litres"]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )


def get_farmer_production_summary(
    milk_df: pd.DataFrame, farmers_df: pd.DataFrame
) -> pd.DataFrame:
    """Summarize total, average, min, max, and record counts per farmer."""
    columns = [
        "Farmer ID",
        "Name",
        "Location",
        "Records",
        "Total Litres",
        "Average (L)",
        "Min (L)",
        "Max (L)",
        "Latest Date",
    ]
    if milk_df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        milk_df.groupby("Farmer ID", as_index=False)
        .agg(
            Records=("Litres", "count"),
            Total_Litres=("Litres", "sum"),
            Average_L=("Litres", "mean"),
            Min_L=("Litres", "min"),
            Max_L=("Litres", "max"),
            Latest_Date=("Date", "max"),
        )
    )
    merged = grouped.merge(farmers_df, on="Farmer ID", how="left")
    merged["Name"] = merged["Name"].fillna("Unknown Farmer")
    merged["Location"] = merged["Location"].fillna("Unknown")
    merged = merged.rename(
        columns={
            "Total_Litres": "Total Litres",
            "Average_L": "Average (L)",
            "Min_L": "Min (L)",
            "Max_L": "Max (L)",
            "Latest_Date": "Latest Date",
        }
    )
    for num_col in ["Total Litres", "Average (L)", "Min (L)", "Max (L)"]:
        merged[num_col] = merged[num_col].round(2)

    return merged[columns].sort_values("Total Litres", ascending=False).reset_index(drop=True)


def get_milk_kpis(milk_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute top-level milk production KPIs safely for empty or populated data."""
    if milk_df.empty:
        return {
            "total_litres": 0.0,
            "record_count": 0,
            "average_per_record": 0.0,
            "average_daily_total": 0.0,
        }

    daily = get_daily_milk_totals(milk_df)
    return {
        "total_litres": round(float(milk_df["Litres"].sum()), 2),
        "record_count": int(len(milk_df)),
        "average_per_record": round(float(milk_df["Litres"].mean()), 2),
        "average_daily_total": round(float(daily["Litres"].mean()), 2) if not daily.empty else 0.0,
    }
