"""Data initialization, validation, cleaning, and sample data management."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd

from modules.config import (
    DATA_DIR,
    FARMER_COLUMNS,
    FARMERS_FILE,
    MAIZE_COLUMNS,
    MAIZE_FILE,
    MILK_COLUMNS,
    MILK_FILE,
    MODELS_DIR,
)


def ensure_directories() -> None:
    """Create data and model directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_csv_file(file_path: Path, columns: list[str]) -> None:
    """Create an empty CSV with expected columns when missing or zero-byte."""
    ensure_directories()
    if not file_path.exists() or file_path.stat().st_size == 0:
        pd.DataFrame(columns=columns).to_csv(file_path, index=False)


def initialize_data_files() -> None:
    """Ensure all required CSV datasets exist with valid headers."""
    ensure_csv_file(FARMERS_FILE, FARMER_COLUMNS)
    ensure_csv_file(MILK_FILE, MILK_COLUMNS)
    ensure_csv_file(MAIZE_FILE, MAIZE_COLUMNS)


def atomic_save_csv(df: pd.DataFrame, file_path: Path, columns: list[str]) -> None:
    """Safely write a DataFrame to CSV using a temporary file replacement."""
    ensure_directories()
    out_df = df.copy()
    for col in columns:
        if col not in out_df.columns:
            out_df[col] = pd.NA
    out_df = out_df[columns]

    temp_path = file_path.with_suffix(".tmp")
    out_df.to_csv(temp_path, index=False)
    os.replace(temp_path, file_path)


def _read_csv_safe(file_path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a CSV safely, returning an empty DataFrame on empty or malformed files."""
    ensure_csv_file(file_path, columns)
    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)

    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df[columns].copy()


def clean_farmers_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, trim, and deduplicate farmer records."""
    if df.empty:
        return pd.DataFrame(columns=FARMER_COLUMNS)

    cleaned = df[FARMER_COLUMNS].copy()
    for col in FARMER_COLUMNS:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    cleaned = cleaned.dropna(subset=FARMER_COLUMNS)
    cleaned = cleaned[
        (cleaned["Farmer ID"] != "")
        & (cleaned["Name"] != "")
        & (cleaned["Location"] != "")
    ]
    cleaned = cleaned.drop_duplicates(subset=["Farmer ID"], keep="first")
    return cleaned.reset_index(drop=True)


def clean_milk_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate dates, positive litres, and drop malformed milk production rows."""
    if df.empty:
        return pd.DataFrame(columns=MILK_COLUMNS)

    cleaned = df[MILK_COLUMNS].copy()
    cleaned["Farmer ID"] = cleaned["Farmer ID"].astype("string").str.strip()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Litres"] = pd.to_numeric(cleaned["Litres"], errors="coerce")

    cleaned = cleaned.dropna(subset=["Farmer ID", "Date", "Litres"])
    cleaned = cleaned[(cleaned["Farmer ID"] != "") & (cleaned["Litres"] > 0)]
    cleaned["Date"] = cleaned["Date"].dt.strftime("%Y-%m-%d")
    cleaned["Litres"] = cleaned["Litres"].round(2)
    cleaned = cleaned.sort_values(["Date", "Farmer ID"]).reset_index(drop=True)
    return cleaned


def clean_maize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate market names, dates, and positive KSh prices."""
    if df.empty:
        return pd.DataFrame(columns=MAIZE_COLUMNS)

    cleaned = df[MAIZE_COLUMNS].copy()
    cleaned["Market"] = cleaned["Market"].astype("string").str.strip().str.title()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Price"] = pd.to_numeric(cleaned["Price"], errors="coerce")

    cleaned = cleaned.dropna(subset=["Market", "Date", "Price"])
    cleaned = cleaned[(cleaned["Market"] != "") & (cleaned["Price"] > 0)]
    cleaned["Date"] = cleaned["Date"].dt.strftime("%Y-%m-%d")
    cleaned["Price"] = cleaned["Price"].round(2)
    # Keep latest entry when duplicate Market + Date rows exist
    cleaned = cleaned.drop_duplicates(subset=["Market", "Date"], keep="last")
    cleaned = cleaned.sort_values(["Market", "Date"]).reset_index(drop=True)
    return cleaned


def load_farmers(file_path: Path = FARMERS_FILE) -> pd.DataFrame:
    """Load and clean registered farmers."""
    return clean_farmers_df(_read_csv_safe(file_path, FARMER_COLUMNS))


def load_milk_records(file_path: Path = MILK_FILE) -> pd.DataFrame:
    """Load and clean daily milk production records."""
    return clean_milk_df(_read_csv_safe(file_path, MILK_COLUMNS))


def load_maize_prices(file_path: Path = MAIZE_FILE) -> pd.DataFrame:
    """Load and clean maize market price records."""
    return clean_maize_df(_read_csv_safe(file_path, MAIZE_COLUMNS))


def get_illustrative_sample_farmers() -> pd.DataFrame:
    """Return illustrative demonstration farmers (clearly non-production)."""
    return pd.DataFrame(
        [
            {"Farmer ID": "F004", "Name": "John Kamau", "Location": "Eldoret"},
            {"Farmer ID": "F005", "Name": "Mary Wanjiku", "Location": "Kitale"},
            {"Farmer ID": "F006", "Name": "Peter Kiprop", "Location": "Nakuru"},
        ]
    )


def get_illustrative_sample_milk() -> pd.DataFrame:
    """Return 14 days of illustrative milk records per sample farmer."""
    dates = pd.date_range("2026-11-02", periods=14, freq="D").strftime("%Y-%m-%d")
    profiles = {
        "F004": [11.5, 12.0, 11.8, 12.4, 12.7, 12.5, 13.0, 13.2, 12.9, 13.5, 13.8, 13.6, 14.0, 14.2],
        "F005": [15.0, 14.8, 15.3, 15.6, 15.4, 15.9, 16.2, 16.0, 16.4, 16.7, 16.5, 16.9, 17.1, 17.3],
        "F006": [9.2, 9.5, 9.4, 9.8, 10.0, 9.9, 10.2, 10.5, 10.3, 10.6, 10.8, 10.7, 11.0, 11.2],
    }
    rows = []
    for farmer_id, series in profiles.items():
        for dt, litres in zip(dates, series):
            rows.append({"Farmer ID": farmer_id, "Date": dt, "Litres": litres})
    return pd.DataFrame(rows)


def get_illustrative_sample_maize() -> pd.DataFrame:
    """Return illustrative maize prices for Eldoret, Kitale, and Nakuru (not verified quotations)."""
    # Includes 7 prior illustrative days plus the exact 7-day sample window from the project guide.
    rows = [
        # Eldoret
        ("Eldoret", "2026-11-02", 3380),
        ("Eldoret", "2026-11-03", 3410),
        ("Eldoret", "2026-11-04", 3400),
        ("Eldoret", "2026-11-05", 3440),
        ("Eldoret", "2026-11-06", 3470),
        ("Eldoret", "2026-11-07", 3460),
        ("Eldoret", "2026-11-08", 3490),
        ("Eldoret", "2026-11-09", 3500),
        ("Eldoret", "2026-11-10", 3550),
        ("Eldoret", "2026-11-11", 3520),
        ("Eldoret", "2026-11-12", 3600),
        ("Eldoret", "2026-11-13", 3650),
        ("Eldoret", "2026-11-14", 3620),
        ("Eldoret", "2026-11-15", 3700),
        # Kitale
        ("Kitale", "2026-11-02", 3180),
        ("Kitale", "2026-11-03", 3210),
        ("Kitale", "2026-11-04", 3200),
        ("Kitale", "2026-11-05", 3240),
        ("Kitale", "2026-11-06", 3260),
        ("Kitale", "2026-11-07", 3280),
        ("Kitale", "2026-11-08", 3290),
        ("Kitale", "2026-11-09", 3300),
        ("Kitale", "2026-11-10", 3350),
        ("Kitale", "2026-11-11", 3400),
        ("Kitale", "2026-11-12", 3380),
        ("Kitale", "2026-11-13", 3450),
        ("Kitale", "2026-11-14", 3500),
        ("Kitale", "2026-11-15", 3480),
        # Nakuru
        ("Nakuru", "2026-11-02", 3560),
        ("Nakuru", "2026-11-03", 3590),
        ("Nakuru", "2026-11-04", 3610),
        ("Nakuru", "2026-11-05", 3630),
        ("Nakuru", "2026-11-06", 3650),
        ("Nakuru", "2026-11-07", 3680),
        ("Nakuru", "2026-11-08", 3690),
        ("Nakuru", "2026-11-09", 3700),
        ("Nakuru", "2026-11-10", 3750),
        ("Nakuru", "2026-11-11", 3800),
        ("Nakuru", "2026-11-12", 3780),
        ("Nakuru", "2026-11-13", 3850),
        ("Nakuru", "2026-11-14", 3900),
        ("Nakuru", "2026-11-15", 3950),
    ]
    return pd.DataFrame(rows, columns=MAIZE_COLUMNS)


def merge_sample_datasets(
    farmers_file: Path = FARMERS_FILE,
    milk_file: Path = MILK_FILE,
    maize_file: Path = MAIZE_FILE,
) -> dict[str, int]:
    """Append illustrative sample records without overwriting existing user records."""
    existing_farmers = load_farmers(farmers_file)
    sample_farmers = get_illustrative_sample_farmers()
    combined_farmers = clean_farmers_df(
        pd.concat([existing_farmers, sample_farmers], ignore_index=True)
    )
    atomic_save_csv(combined_farmers, farmers_file, FARMER_COLUMNS)

    existing_milk = load_milk_records(milk_file)
    sample_milk = get_illustrative_sample_milk()
    combined_milk = pd.concat([existing_milk, sample_milk], ignore_index=True)
    combined_milk = combined_milk.drop_duplicates(
        subset=["Farmer ID", "Date", "Litres"], keep="first"
    )
    combined_milk = clean_milk_df(combined_milk)
    atomic_save_csv(combined_milk, milk_file, MILK_COLUMNS)

    existing_maize = load_maize_prices(maize_file)
    sample_maize = get_illustrative_sample_maize()
    combined_maize = clean_maize_df(
        pd.concat([sample_maize, existing_maize], ignore_index=True)
    )
    atomic_save_csv(combined_maize, maize_file, MAIZE_COLUMNS)

    return {
        "farmers": len(combined_farmers),
        "milk_records": len(combined_milk),
        "maize_prices": len(combined_maize),
    }


def validate_required_columns(df: pd.DataFrame, required: Iterable[str]) -> bool:
    """Return True if all required columns exist in the DataFrame."""
    return all(col in df.columns for col in required)
