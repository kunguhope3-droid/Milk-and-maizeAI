"""Unit and integration tests for farmer registration, validation, and search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from modules.data_processing import initialize_data_files, load_farmers
from modules.farmer_management import (
    generate_unique_farmer_id,
    register_farmer,
    search_farmers,
    validate_farmer_input,
)


class TestFarmerManagement(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.farmers_path = Path(self.tmp.name) / "farmers.csv"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_register_and_persistence(self) -> None:
        ok, msg, rec = register_farmer("John Kamau", "Eldoret", file_path=self.farmers_path)
        self.assertTrue(ok, msg)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["Farmer ID"], "F001")

        # Reload from disk to simulate app restart
        reloaded = load_farmers(self.farmers_path)
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded.iloc[0]["Name"], "John Kamau")
        self.assertEqual(reloaded.iloc[0]["Location"], "Eldoret")

    def test_unique_farmer_ids_and_duplicate_guard(self) -> None:
        ok1, _, r1 = register_farmer("Mary Wanjiku", "Kitale", file_path=self.farmers_path)
        ok2, _, r2 = register_farmer("Peter Kiprop", "Nakuru", file_path=self.farmers_path)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertNotEqual(r1["Farmer ID"], r2["Farmer ID"])
        self.assertEqual(r2["Farmer ID"], "F002")

        # Duplicate name + location rejected
        ok_dup, msg_dup, _ = register_farmer("mary wanjiku", "kitale", file_path=self.farmers_path)
        self.assertFalse(ok_dup)
        self.assertIn("already registered", msg_dup)

    def test_validation_rejects_incomplete_or_numeric_inputs(self) -> None:
        valid, _ = validate_farmer_input("", "Eldoret")
        self.assertFalse(valid)
        valid, _ = validate_farmer_input("John", "")
        self.assertFalse(valid)
        valid, _ = validate_farmer_input("12345", "Eldoret")
        self.assertFalse(valid)

    def test_search_farmers_and_empty_handling(self) -> None:
        empty_df = load_farmers(self.farmers_path)
        self.assertTrue(empty_df.empty)
        self.assertEqual(generate_unique_farmer_id(empty_df), "F001")

        register_farmer("Alice Mutua", "Eldoret", file_path=self.farmers_path)
        register_farmer("Brian Ochieng", "Kitale", file_path=self.farmers_path)
        df = load_farmers(self.farmers_path)

        res_name = search_farmers("alice", df)
        self.assertEqual(len(res_name), 1)
        res_loc = search_farmers("kitale", df)
        self.assertEqual(len(res_loc), 1)
        res_id = search_farmers("F002", df)
        self.assertEqual(res_id.iloc[0]["Name"], "Brian Ochieng")


if __name__ == "__main__":
    unittest.main()
