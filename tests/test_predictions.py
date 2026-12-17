"""Unit and integration tests for milk and maize AI training, evaluation, and 7-day forecasts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from modules.data_processing import (
    atomic_save_csv,
    get_illustrative_sample_farmers,
    get_illustrative_sample_maize,
    get_illustrative_sample_milk,
    load_maize_prices,
    load_milk_records,
)
from modules.config import FARMER_COLUMNS, MAIZE_COLUMNS, MILK_COLUMNS
from modules.maize_prediction import (
    forecast_maize_prices,
    get_maize_evaluation_summary,
    load_maize_models,
    train_maize_models,
)
from modules.milk_prediction import (
    forecast_farmer_milk,
    load_milk_model,
    train_milk_model,
)


class TestPredictions(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.farmers_path = self.tmp_dir / "farmers.csv"
        self.milk_path = self.tmp_dir / "milk_records.csv"
        self.maize_path = self.tmp_dir / "maize_prices.csv"
        self.milk_model_path = self.tmp_dir / "milk_model.pkl"
        self.maize_model_path = self.tmp_dir / "maize_models.pkl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_milk_insufficient_data_handled_gracefully(self) -> None:
        with self.assertRaises(ValueError):
            train_milk_model(milk_file=self.milk_path, model_file=self.milk_model_path)

    def test_milk_train_reload_evaluate_and_7day_forecast(self) -> None:
        atomic_save_csv(get_illustrative_sample_farmers(), self.farmers_path, FARMER_COLUMNS)
        atomic_save_csv(get_illustrative_sample_milk(), self.milk_path, MILK_COLUMNS)

        artifact = train_milk_model(milk_file=self.milk_path, model_file=self.milk_model_path)
        self.assertTrue(self.milk_model_path.exists())
        self.assertIn("mae", artifact["metrics"])
        self.assertGreaterEqual(artifact["metrics"]["mae"], 0.0)

        reloaded, err = load_milk_model(self.milk_model_path)
        self.assertIsNone(err)
        self.assertIsNotNone(reloaded)

        milk_df = load_milk_records(self.milk_path)
        forecast_df, f_err = forecast_farmer_milk("F004", milk_df, reloaded, horizon_days=7)
        self.assertIsNone(f_err)
        self.assertEqual(len(forecast_df), 7)
        self.assertTrue((forecast_df["Predicted Milk (Litres)"] >= 0).all())

        # Farmer with < 2 records returns helpful error instead of crashing
        short_df = milk_df[milk_df["Farmer ID"] == "F004"].head(1)
        no_forecast, warn_msg = forecast_farmer_milk("F004", short_df, reloaded)
        self.assertIsNone(no_forecast)
        self.assertIn("At least 2 daily records", warn_msg)

    def test_maize_train_reload_evaluate_and_7day_forecast(self) -> None:
        atomic_save_csv(get_illustrative_sample_maize(), self.maize_path, MAIZE_COLUMNS)

        models, skipped = train_maize_models(
            maize_file=self.maize_path, model_file=self.maize_model_path
        )
        self.assertEqual(skipped, {})
        self.assertEqual(set(models.keys()), {"Eldoret", "Kitale", "Nakuru"})
        self.assertTrue(self.maize_model_path.exists())

        reloaded, err = load_maize_models(self.maize_model_path)
        self.assertIsNone(err)

        eval_df = get_maize_evaluation_summary(reloaded)
        self.assertEqual(len(eval_df), 3)

        maize_df = load_maize_prices(self.maize_path)
        forecast_df = forecast_maize_prices(maize_df, reloaded, horizon_days=7)
        self.assertEqual(len(forecast_df), 21)
        self.assertEqual(set(forecast_df["Market"]), {"Eldoret", "Kitale", "Nakuru"})
        self.assertTrue((forecast_df["Predicted Price (KSh)"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
