"""Unit and integration tests for milk production recording and analytics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from modules.data_processing import clean_milk_df, load_milk_records
from modules.farmer_management import register_farmer
from modules.milk_management import (
    get_daily_milk_totals,
    get_enriched_milk_records,
    get_farmer_milk_history,
    get_farmer_production_summary,
    get_milk_kpis,
    record_milk_production,
)


class TestMilkManagement(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.farmers_path = Path(self.tmp.name) / "farmers.csv"
        self.milk_path = Path(self.tmp.name) / "milk_records.csv"
        register_farmer("John Kamau", "Eldoret", file_path=self.farmers_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_record_positive_milk_and_kpis(self) -> None:
        ok1, msg1, _ = record_milk_production(
            "F001", "2026-11-10", 12.0, farmers_file=self.farmers_path, milk_file=self.milk_path
        )
        ok2, msg2, _ = record_milk_production(
            "F001", "2026-11-11", 14.0, farmers_file=self.farmers_path, milk_file=self.milk_path
        )
        self.assertTrue(ok1, msg1)
        self.assertTrue(ok2, msg2)

        milk_df = load_milk_records(self.milk_path)
        self.assertEqual(len(milk_df), 2)

        kpis = get_milk_kpis(milk_df)
        self.assertEqual(kpis["total_litres"], 26.0)
        self.assertEqual(kpis["average_per_record"], 13.0)
        self.assertEqual(kpis["record_count"], 2)

    def test_reject_non_positive_milk_or_unknown_farmer(self) -> None:
        ok_zero, _, _ = record_milk_production(
            "F001", "2026-11-10", 0.0, farmers_file=self.farmers_path, milk_file=self.milk_path
        )
        self.assertFalse(ok_zero)

        ok_neg, _, _ = record_milk_production(
            "F001", "2026-11-10", -5.0, farmers_file=self.farmers_path, milk_file=self.milk_path
        )
        self.assertFalse(ok_neg)

        ok_unknown, _, _ = record_milk_production(
            "F999", "2026-11-10", 10.0, farmers_file=self.farmers_path, milk_file=self.milk_path
        )
        self.assertFalse(ok_unknown)

    def test_missing_and_malformed_milk_data_cleaned(self) -> None:
        raw = pd.DataFrame(
            [
                {"Farmer ID": "F001", "Date": "2026-11-10", "Litres": 12.5},
                {"Farmer ID": "F001", "Date": "invalid-date", "Litres": 10.0},
                {"Farmer ID": "F001", "Date": "2026-11-11", "Litres": -3.0},
                {"Farmer ID": "", "Date": "2026-11-12", "Litres": 8.0},
            ]
        )
        cleaned = clean_milk_df(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["Litres"], 12.5)

    def test_history_daily_totals_and_summary(self) -> None:
        record_milk_production("F001", "2026-11-10", 6.0, self.farmers_path, self.milk_path)
        record_milk_production("F001", "2026-11-10", 6.5, self.farmers_path, self.milk_path)
        record_milk_production("F001", "2026-11-11", 13.5, self.farmers_path, self.milk_path)

        milk_df = load_milk_records(self.milk_path)
        farmers_df = pd.read_csv(self.farmers_path)

        history = get_farmer_milk_history("F001", milk_df)
        self.assertEqual(len(history), 2)
        self.assertEqual(history.iloc[0]["Litres"], 12.5)

        daily = get_daily_milk_totals(milk_df)
        self.assertEqual(daily["Litres"].sum(), 26.0)

        enriched = get_enriched_milk_records(milk_df, farmers_df)
        self.assertIn("Name", enriched.columns)
        summary = get_farmer_production_summary(milk_df, farmers_df)
        self.assertEqual(summary.iloc[0]["Total Litres"], 26.0)


if __name__ == "__main__":
    unittest.main()
