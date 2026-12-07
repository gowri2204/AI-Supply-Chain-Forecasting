"""Unit tests for inventory shortage detection and reorder recommendations."""

import unittest

import pandas as pd

from modules.data_handler import generate_sample_sales_data, prepare_product_daily_series
from modules.inventory import (
    CRITICAL_STOCK,
    HEALTHY_STOCK,
    LOW_STOCK,
    InventoryError,
    analyze_product_inventory,
    calculate_reorder_quantity,
    calculate_safety_stock,
    classify_stock_status,
    generate_inventory_report,
    get_stock_alerts,
    summarize_inventory,
)


def _make_product_rows(
    product_id: str,
    product_name: str,
    daily_sales: int,
    latest_stock: int,
    lead_time: int,
    num_days: int = 20,
) -> pd.DataFrame:
    """Create a deterministic multi-day product sales DataFrame for testing."""
    dates = pd.date_range(start="2026-01-01", periods=num_days, freq="D")
    stocks = [latest_stock + 50] * (num_days - 1) + [latest_stock]
    return pd.DataFrame(
        {
            "Date": dates,
            "Product_ID": [product_id] * num_days,
            "Product_Name": [product_name] * num_days,
            "Sales": [daily_sales] * num_days,
            "Current_Stock": stocks,
            "Lead_Time": [lead_time] * num_days,
        }
    )


class TestInventoryCalculations(unittest.TestCase):
    """Tests for core safety stock, reorder quantity, and classification logic."""

    def test_calculate_safety_stock(self) -> None:
        self.assertAlmostEqual(calculate_safety_stock(200.0, 20.0), 40.0)
        self.assertAlmostEqual(calculate_safety_stock(150.0, 0.0), 0.0)

    def test_calculate_safety_stock_validation(self) -> None:
        with self.assertRaises(InventoryError):
            calculate_safety_stock(-10.0, 20.0)
        with self.assertRaises(InventoryError):
            calculate_safety_stock(100.0, -5.0)
        with self.assertRaises(InventoryError):
            calculate_safety_stock(100.0, 250.0)
        with self.assertRaises(InventoryError):
            calculate_safety_stock(100.0, float("nan"))

    def test_calculate_reorder_quantity(self) -> None:
        # Shortage: 100 + 20 - 80 = 40
        self.assertAlmostEqual(calculate_reorder_quantity(80.0, 100.0, 20.0), 40.0)
        # Surplus: max(0, 100 + 20 - 150) = 0
        self.assertAlmostEqual(calculate_reorder_quantity(150.0, 100.0, 20.0), 0.0)
        # Exact reorder point: 100 + 20 - 120 = 0
        self.assertAlmostEqual(calculate_reorder_quantity(120.0, 100.0, 20.0), 0.0)

    def test_classify_stock_status_and_boundaries(self) -> None:
        # Critical Stock: current_stock < lead_time_demand
        self.assertEqual(classify_stock_status(99.0, 100.0, 20.0), CRITICAL_STOCK)
        # Low Stock: lead_time_demand <= current_stock < lead_time_demand + safety_stock
        self.assertEqual(classify_stock_status(100.0, 100.0, 20.0), LOW_STOCK)
        self.assertEqual(classify_stock_status(119.9, 100.0, 20.0), LOW_STOCK)
        # Healthy Stock: current_stock >= lead_time_demand + safety_stock
        self.assertEqual(classify_stock_status(120.0, 100.0, 20.0), HEALTHY_STOCK)
        self.assertEqual(classify_stock_status(180.0, 100.0, 20.0), HEALTHY_STOCK)
        # Zero safety stock boundary
        self.assertEqual(classify_stock_status(100.0, 100.0, 0.0), HEALTHY_STOCK)


class TestInventoryReport(unittest.TestCase):
    """Tests for product and dataset inventory report generation."""

    def test_analyze_product_inventory_uses_latest_stock_and_forecast(self) -> None:
        # Constant daily sales = 20 -> Random Forest predicts 20/day
        # Lead time = 5 -> Lead Time Demand = 100
        # Safety stock (20%) = 20 -> Reorder Point = 120
        # Latest stock = 90 (last chronological row) -> Reorder Qty = 30, Critical Stock
        df = _make_product_rows(
            product_id="P100",
            product_name="Test Sensor",
            daily_sales=20,
            latest_stock=90,
            lead_time=5,
            num_days=20,
        )
        # Shuffle rows to ensure latest stock is picked chronologically by Date
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        result = analyze_product_inventory(shuffled, safety_stock_pct=20.0, n_estimators=50)
        self.assertEqual(result["Product_ID"], "P100")
        self.assertAlmostEqual(result["Current_Stock"], 90.0)
        self.assertAlmostEqual(result["Estimated_Daily_Demand"], 20.0)
        self.assertAlmostEqual(result["Lead_Time_Demand"], 100.0)
        self.assertAlmostEqual(result["Safety_Stock"], 20.0)
        self.assertAlmostEqual(result["Reorder_Quantity"], 30.0)
        self.assertEqual(result["Stock_Status"], CRITICAL_STOCK)

    def test_generate_inventory_report_all_three_statuses(self) -> None:
        # For daily_sales=20, lead_time=5 -> LTD=100, SS(20%)=20, ReorderPoint=120
        critical_df = _make_product_rows("P001", "Critical Item", 20, latest_stock=60, lead_time=5)
        low_df = _make_product_rows("P002", "Low Item", 20, latest_stock=110, lead_time=5)
        healthy_df = _make_product_rows("P003", "Healthy Item", 20, latest_stock=150, lead_time=5)

        combined = pd.concat([healthy_df, low_df, critical_df], ignore_index=True)
        report, warnings = generate_inventory_report(combined, safety_stock_pct=20.0, n_estimators=50)

        self.assertEqual(warnings, [])
        self.assertEqual(list(report["Product_ID"]), ["P001", "P002", "P003"])
        self.assertEqual(
            list(report["Stock_Status"]),
            [CRITICAL_STOCK, LOW_STOCK, HEALTHY_STOCK],
        )
        self.assertAlmostEqual(report.loc[0, "Reorder_Quantity"], 60.0)
        self.assertAlmostEqual(report.loc[1, "Reorder_Quantity"], 10.0)
        self.assertAlmostEqual(report.loc[2, "Reorder_Quantity"], 0.0)

        summary = summarize_inventory(report)
        self.assertEqual(summary["total_products"], 3)
        self.assertEqual(summary["critical_count"], 1)
        self.assertEqual(summary["low_count"], 1)
        self.assertEqual(summary["healthy_count"], 1)
        self.assertEqual(summary["products_needing_reorder"], 2)
        self.assertAlmostEqual(summary["total_reorder_quantity"], 70.0)

        alerts = get_stock_alerts(report)
        self.assertEqual(list(alerts["critical"]["Product_ID"]), ["P001"])
        self.assertEqual(list(alerts["low"]["Product_ID"]), ["P002"])

    def test_generate_inventory_report_on_sample_data(self) -> None:
        sample_df = generate_sample_sales_data(num_days=45, seed=42, end_date="2026-08-31")
        report, warnings = generate_inventory_report(sample_df, safety_stock_pct=20.0, n_estimators=50)
        self.assertEqual(warnings, [])
        self.assertEqual(len(report), 3)
        self.assertTrue((report["Estimated_Daily_Demand"] > 0).all())
        self.assertTrue((report["Reorder_Quantity"] >= 0).all())
        for pid in ("P001", "P002", "P003"):
            latest_expected = float(prepare_product_daily_series(sample_df, pid)["Current_Stock"].iloc[-1])
            actual = float(report.loc[report["Product_ID"] == pid, "Current_Stock"].iloc[0])
            self.assertAlmostEqual(actual, latest_expected)

    def test_skips_short_product_with_warning_and_errors_if_none_valid(self) -> None:
        valid_df = _make_product_rows("P001", "Valid Item", 20, latest_stock=150, lead_time=5, num_days=15)
        short_df = _make_product_rows("P002", "Short Item", 10, latest_stock=50, lead_time=3, num_days=4)
        mixed = pd.concat([valid_df, short_df], ignore_index=True)

        report, warnings = generate_inventory_report(mixed, safety_stock_pct=20.0, n_estimators=50)
        self.assertEqual(len(report), 1)
        self.assertEqual(report.iloc[0]["Product_ID"], "P001")
        self.assertEqual(len(warnings), 1)
        self.assertIn("P002", warnings[0])

        with self.assertRaises(InventoryError):
            generate_inventory_report(short_df, safety_stock_pct=20.0)

    def test_invalid_inputs_raise_inventory_error(self) -> None:
        with self.assertRaises(InventoryError):
            generate_inventory_report(pd.DataFrame())
        with self.assertRaises(InventoryError):
            summarize_inventory(pd.DataFrame())
        with self.assertRaises(InventoryError):
            get_stock_alerts(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
