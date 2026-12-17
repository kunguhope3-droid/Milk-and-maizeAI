"""Farmer registration, validation, search, and lookup utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from modules.config import FARMER_COLUMNS, FARMERS_FILE
from modules.data_processing import atomic_save_csv, load_farmers

_ID_PATTERN = re.compile(r"^F(\d+)$", re.IGNORECASE)


def generate_unique_farmer_id(farmers_df: pd.DataFrame) -> str:
    """Generate the next sequential unique Farmer ID (e.g., F001, F002)."""
    if farmers_df.empty or "Farmer ID" not in farmers_df.columns:
        return "F001"

    max_num = 0
    existing_ids = set(farmers_df["Farmer ID"].astype(str).str.strip().str.upper())
    for fid in existing_ids:
        match = _ID_PATTERN.match(fid)
        if match:
            max_num = max(max_num, int(match.group(1)))

    next_num = max_num + 1
    candidate = f"F{next_num:03d}"
    while candidate in existing_ids:
        next_num += 1
        candidate = f"F{next_num:03d}"
    return candidate


def validate_farmer_input(name: str, location: str) -> tuple[bool, str]:
    """Validate farmer full name and location before registration."""
    clean_name = (name or "").strip()
    clean_location = (location or "").strip()

    if not clean_name or not clean_location:
        return False, "Please enter both the farmer's full name and location."
    if len(clean_name) < 2:
        return False, "Farmer's full name must be at least 2 characters long."
    if len(clean_location) < 2:
        return False, "Farmer's location must be at least 2 characters long."
    if clean_name.isdigit():
        return False, "Farmer's name cannot consist solely of numbers."
    if clean_location.isdigit():
        return False, "Farmer's location cannot consist solely of numbers."

    return True, "Valid input."


def register_farmer(
    name: str,
    location: str,
    file_path: Path = FARMERS_FILE,
    allow_duplicate_name_location: bool = False,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate, assign a unique ID, and persist a new farmer record."""
    is_valid, message = validate_farmer_input(name, location)
    if not is_valid:
        return False, message, None

    clean_name = " ".join(name.strip().split())
    clean_location = " ".join(location.strip().split())

    farmers = load_farmers(file_path)

    if not allow_duplicate_name_location and not farmers.empty:
        dup_mask = (
            farmers["Name"].str.lower() == clean_name.lower()
        ) & (farmers["Location"].str.lower() == clean_location.lower())
        if dup_mask.any():
            existing_id = farmers.loc[dup_mask, "Farmer ID"].iloc[0]
            return (
                False,
                f"Farmer '{clean_name}' in '{clean_location}' is already registered ({existing_id}).",
                None,
            )

    farmer_id = generate_unique_farmer_id(farmers)
    record = {
        "Farmer ID": farmer_id,
        "Name": clean_name,
        "Location": clean_location,
    }
    updated = pd.concat([farmers, pd.DataFrame([record])], ignore_index=True)
    atomic_save_csv(updated, file_path, FARMER_COLUMNS)
    return True, f"Farmer registered successfully! Assigned ID: {farmer_id}", record


def search_farmers(query: str, farmers_df: pd.DataFrame) -> pd.DataFrame:
    """Filter registered farmers by Farmer ID, Name, or Location."""
    if farmers_df.empty:
        return farmers_df.copy()

    term = (query or "").strip().lower()
    if not term:
        return farmers_df.copy()

    mask = (
        farmers_df["Farmer ID"].astype(str).str.lower().str.contains(term, na=False)
        | farmers_df["Name"].astype(str).str.lower().str.contains(term, na=False)
        | farmers_df["Location"].astype(str).str.lower().str.contains(term, na=False)
    )
    return farmers_df.loc[mask].reset_index(drop=True)


def get_farmer_display_map(farmers_df: pd.DataFrame) -> dict[str, str]:
    """Return a mapping of Farmer ID -> readable label 'Name (ID - Location)'."""
    if farmers_df.empty:
        return {}
    return {
        row["Farmer ID"]: f"{row['Name']} ({row['Farmer ID']} · {row['Location']})"
        for _, row in farmers_df.iterrows()
    }
