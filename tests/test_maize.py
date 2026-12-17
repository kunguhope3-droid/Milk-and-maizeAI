"""Unit and integration tests for maize market price management and comparison."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from modules.data_processing import get_illustrative_sample_maize, load_maize_prices
from modules.maize_management import (
    calculate_net_market_returns,
    get_comparative_market_analysis,
    get_highest_selling_market,
    get_latest_market_prices,
    record_maize_price,
)


class TestMaizeManagement(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.maize_path = Path(self.tmp.name) / "maize_prices.csv"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_empty_dataset_handling(self) -> None:
        df = load_maize_prices(self.maize_path)
        self.assertTrue(df.empty)
        self.assertIsNone(get_highest_selling_market(df))
        self.assertTrue(get_comparative_market_analysis(df).empty)

    def test_three_markets_comparison_and_net_return(self) -> None:
        sample = get_illustrative_sample_maize()
        sample.to_csv(self.maize_path, index=False)

        df = load_maize_prices(self.maize_path)
        latest = get_latest_market_prices(df)
        self.assertEqual(set(latest["Market"]), {"Eldoret", "Kitale", "Nakuru"})

        highest = get_highest_selling_market(df)
        self.assertIsNotNone(highest)
        self.assertEqual(highest["Market"], "Nakuru")
        self.assertEqual(highest["Price"], 3950.0)

        # Demonstrate transport cost difference can make another market more profitable net of cost
        net = calculate_net_market_returns(
            latest,
            {"Eldoret": 50.0, "Kitale": 100.0, "Nakuru": 500.0},
        )
        self.assertEqual(net.iloc[0]["Market"], "Eldoret")
        self.assertEqual(net.iloc[0]["Estimated Net Return (KSh)"], 3650.0)

    def test_record_maize_price_validation(self) -> None:
        ok, _, _ = record_maize_price("Eldoret", "2026-11-20", 3720, file_path=self.maize_path)
        self.assertTrue(ok)
        ok_bad, _, _ = record_maize_price("Eldoret", "2026-11-20", -100, file_path=self.maize_path)
        self.assertFalse(ok_bad)


if __name__ == "__main__":
    unittest.main()
