"""Unit tests for data generation, CSV loading, and validation."""

import io
import unittest

import pandas as pd

from modules.data_handler import (
    REQUIRED_COLUMNS,
    DataValidationError,
    dataframe_to_csv_bytes,
    generate_sample_sales_data,
    get_product_options,
    load_and_validate_csv,
    prepare_product_daily_series,
)


class TestDataHandler(unittest.TestCase):
    """Tests for modules.data_handler."""

    def test_generate_sample_sales_data_schema_and_values(self) -> None:
        df = generate_sample_sales_data(num_days=30, seed=42, end_date="2026-06-30")
        self.assertEqual(list(df.columns), REQUIRED_COLUMNS)
        self.assertEqual(df["Product_ID"].nunique(), 3)
        self.assertEqual(len(df), 90)
        self.assertTrue((df["Sales"] >= 0).all())
        self.assertTrue((df["Current_Stock"] >= 0).all())
        self.assertTrue((df["Lead_Time"] > 0).all())

    def test_csv_round_trip(self) -> None:
        df = generate_sample_sales_data(num_days=20, seed=7, end_date="2026-05-20")
        csv_bytes = dataframe_to_csv_bytes(df)
        loaded_df, warnings = load_and_validate_csv(io.BytesIO(csv_bytes))
        self.assertEqual(warnings, [])
        self.assertEqual(len(loaded_df), len(df))
        self.assertEqual(list(loaded_df.columns), REQUIRED_COLUMNS)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded_df["Date"]))

    def test_missing_columns_raises_validation_error(self) -> None:
        csv_text = "Date,Product_ID,Sales\n2026-01-01,P001,10\n"
        with self.assertRaises(DataValidationError) as ctx:
            load_and_validate_csv(io.StringIO(csv_text))
        self.assertIn("Missing required column", str(ctx.exception))

    def test_empty_csv_raises_validation_error(self) -> None:
        with self.assertRaises(DataValidationError):
            load_and_validate_csv(io.StringIO(""))

    def test_invalid_date_raises_validation_error(self) -> None:
        csv_text = (
            "Date,Product_ID,Product_Name,Sales,Current_Stock,Lead_Time\n"
            "not-a-date,P001,Widget,10,50,3\n"
        )
        with self.assertRaises(DataValidationError) as ctx:
            load_and_validate_csv(io.StringIO(csv_text))
        self.assertIn("Date", str(ctx.exception))

    def test_negative_sales_raises_validation_error(self) -> None:
        csv_text = (
            "Date,Product_ID,Product_Name,Sales,Current_Stock,Lead_Time\n"
            "2026-01-01,P001,Widget,-5,50,3\n"
        )
        with self.assertRaises(DataValidationError) as ctx:
            load_and_validate_csv(io.StringIO(csv_text))
        self.assertIn("negative", str(ctx.exception))

    def test_non_numeric_lead_time_raises_validation_error(self) -> None:
        csv_text = (
            "Date,Product_ID,Product_Name,Sales,Current_Stock,Lead_Time\n"
            "2026-01-01,P001,Widget,12,50,abc\n"
        )
        with self.assertRaises(DataValidationError) as ctx:
            load_and_validate_csv(io.StringIO(csv_text))
        self.assertIn("Lead_Time", str(ctx.exception))

    def test_duplicate_dates_warn_and_aggregate_for_product(self) -> None:
        csv_text = (
            "Date,Product_ID,Product_Name,Sales,Current_Stock,Lead_Time\n"
            "2026-01-02,P001,Widget,15,40,4\n"
            "2026-01-01,P001,Widget,10,50,4\n"
            "2026-01-01,P001,Widget,5,45,4\n"
        )
        loaded_df, warnings = load_and_validate_csv(io.StringIO(csv_text))
        self.assertEqual(len(warnings), 1)
        options = get_product_options(loaded_df)
        self.assertEqual(options, [("P001", "Widget")])
        daily_df = prepare_product_daily_series(loaded_df, "P001")
        self.assertEqual(len(daily_df), 2)
        self.assertEqual(float(daily_df.iloc[0]["Sales"]), 15.0)
        self.assertEqual(daily_df.iloc[0]["Date"], pd.Timestamp("2026-01-01"))


if __name__ == "__main__":
    unittest.main()
