"""Unit tests for supplier delivery data validation, calculations, and charts."""

import io
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import plotly.graph_objects as go

from modules.charts import (
    plot_avg_delivery_time,
    plot_on_time_vs_delayed,
    plot_supplier_comparison,
    plot_supplier_order_delivery_times,
)
from modules.supplier import (
    SUPPLIER_REQUIRED_COLUMNS,
    SupplierError,
    calculate_supplier_metrics,
    enrich_supplier_orders,
    generate_sample_supplier_data,
    get_supplier_detail,
    get_supplier_options,
    load_and_validate_supplier_csv,
    load_sample_supplier_data,
    save_sample_supplier_data,
    summarize_supplier_performance,
    supplier_dataframe_to_csv_bytes,
)


def _deterministic_supplier_df() -> pd.DataFrame:
    """Create a small deterministic dataset with hand-verifiable supplier metrics."""
    return pd.DataFrame(
        [
            # SUP_A: 2 orders: 1 early (on time), 1 exact (on time) -> 100% on-time, 0 delayed
            # Order 1: delivery time 4 days, ordered 100, delivered 100
            # Order 2: delivery time 6 days, ordered 100, delivered 80
            # Avg delivery = 5.0, Avg delay = 0.0, Fulfillment = 180/200 = 90.0%
            {
                "Supplier_ID": "SUP_A",
                "Supplier_Name": "Alpha Supply",
                "Product_ID": "P001",
                "Order_Date": "2026-01-01",
                "Expected_Delivery_Date": "2026-01-06",
                "Actual_Delivery_Date": "2026-01-05",
                "Order_Quantity": 100,
                "Delivered_Quantity": 100,
            },
            {
                "Supplier_ID": "SUP_A",
                "Supplier_Name": "Alpha Supply",
                "Product_ID": "P002",
                "Order_Date": "2026-01-10",
                "Expected_Delivery_Date": "2026-01-16",
                "Actual_Delivery_Date": "2026-01-16",
                "Order_Quantity": 100,
                "Delivered_Quantity": 80,
            },
            # SUP_B: 3 orders: 1 on time, 2 delayed (+2d, +4d)
            # Order 3: 5 days delivery, 0 delay, 50/50
            # Order 4: 7 days delivery, 2 delay, 100/150
            # Order 5: 9 days delivery, 4 delay, 50/100
            # On-time rate = 1/3 = 33.33%, Delayed = 2, Avg delivery = 7.0,
            # Avg delay (delayed orders) = (2+4)/2 = 3.0, Fulfillment = 200/300 = 66.67%
            {
                "Supplier_ID": "SUP_B",
                "Supplier_Name": "Beta Logistics",
                "Product_ID": "P001",
                "Order_Date": "2026-01-02",
                "Expected_Delivery_Date": "2026-01-07",
                "Actual_Delivery_Date": "2026-01-07",
                "Order_Quantity": 50,
                "Delivered_Quantity": 50,
            },
            {
                "Supplier_ID": "SUP_B",
                "Supplier_Name": "Beta Logistics",
                "Product_ID": "P002",
                "Order_Date": "2026-01-05",
                "Expected_Delivery_Date": "2026-01-10",
                "Actual_Delivery_Date": "2026-01-12",
                "Order_Quantity": 150,
                "Delivered_Quantity": 100,
            },
            {
                "Supplier_ID": "SUP_B",
                "Supplier_Name": "Beta Logistics",
                "Product_ID": "P003",
                "Order_Date": "2026-01-12",
                "Expected_Delivery_Date": "2026-01-17",
                "Actual_Delivery_Date": "2026-01-21",
                "Order_Quantity": 100,
                "Delivered_Quantity": 50,
            },
        ]
    )


class TestSupplierDataAndValidation(unittest.TestCase):
    """Tests for synthetic generation, CSV I/O, and schema validation."""

    def test_generate_sample_supplier_data_schema_and_counts(self) -> None:
        df = generate_sample_supplier_data(orders_per_supplier=8, seed=42, end_date="2026-06-30")
        self.assertEqual(list(df.columns), SUPPLIER_REQUIRED_COLUMNS)
        self.assertGreaterEqual(df["Supplier_ID"].nunique(), 5)
        orders_per_sup = df.groupby("Supplier_ID").size()
        self.assertTrue((orders_per_sup == 8).all())
        self.assertTrue((df["Expected_Delivery_Date"] >= df["Order_Date"]).all())
        self.assertTrue((df["Actual_Delivery_Date"] >= df["Order_Date"]).all())
        self.assertTrue((df["Order_Quantity"] > 0).all())
        self.assertTrue((df["Delivered_Quantity"] >= 0).all())

    def test_save_and_load_sample_supplier_data_and_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample_supplier.csv"
            save_sample_supplier_data(csv_path)
            self.assertTrue(csv_path.exists())

            loaded = load_sample_supplier_data(csv_path)
            self.assertEqual(list(loaded.columns), SUPPLIER_REQUIRED_COLUMNS)
            self.assertGreaterEqual(loaded["Supplier_ID"].nunique(), 5)

            csv_bytes = supplier_dataframe_to_csv_bytes(loaded)
            roundtrip_df, warnings = load_and_validate_supplier_csv(io.BytesIO(csv_bytes))
            self.assertEqual(warnings, [])
            self.assertEqual(len(roundtrip_df), len(loaded))
            for col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
                self.assertTrue(pd.api.types.is_datetime64_any_dtype(roundtrip_df[col]))

    def test_empty_csv_raises_supplier_error(self) -> None:
        with self.assertRaises(SupplierError):
            load_and_validate_supplier_csv(io.StringIO(""))

    def test_missing_columns_raises_supplier_error(self) -> None:
        csv_text = "Supplier_ID,Supplier_Name,Order_Date\nSUP1,Acme,2026-01-01\n"
        with self.assertRaises(SupplierError) as ctx:
            load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertIn("Missing required column", str(ctx.exception))

    def test_missing_supplier_name_raises_supplier_error(self) -> None:
        csv_text = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,,P001,2026-01-01,2026-01-05,2026-01-05,100,100\n"
        )
        with self.assertRaises(SupplierError) as ctx:
            load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertIn("Supplier_Name", str(ctx.exception))

    def test_invalid_date_raises_supplier_error(self) -> None:
        csv_text = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-01,bad-date,2026-01-05,100,100\n"
        )
        with self.assertRaises(SupplierError) as ctx:
            load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertIn("Expected_Delivery_Date", str(ctx.exception))

    def test_actual_delivery_before_order_date_raises_supplier_error(self) -> None:
        csv_text = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-10,2026-01-15,2026-01-09,100,100\n"
        )
        with self.assertRaises(SupplierError) as ctx:
            load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertIn("Actual_Delivery_Date", str(ctx.exception))

    def test_expected_delivery_before_order_date_raises_supplier_error(self) -> None:
        csv_text = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-10,2026-01-08,2026-01-12,100,100\n"
        )
        with self.assertRaises(SupplierError) as ctx:
            load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertIn("Expected_Delivery_Date", str(ctx.exception))

    def test_invalid_quantities_raise_supplier_error(self) -> None:
        zero_order = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-01,2026-01-05,2026-01-05,0,0\n"
        )
        with self.assertRaises(SupplierError):
            load_and_validate_supplier_csv(io.StringIO(zero_order))

        neg_delivered = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-01,2026-01-05,2026-01-05,10,-1\n"
        )
        with self.assertRaises(SupplierError):
            load_and_validate_supplier_csv(io.StringIO(neg_delivered))

        non_numeric = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme,P001,2026-01-01,2026-01-05,2026-01-05,abc,10\n"
        )
        with self.assertRaises(SupplierError):
            load_and_validate_supplier_csv(io.StringIO(non_numeric))

    def test_over_delivery_and_duplicate_supplier_names_produce_warnings(self) -> None:
        csv_text = (
            "Supplier_ID,Supplier_Name,Product_ID,Order_Date,Expected_Delivery_Date,"
            "Actual_Delivery_Date,Order_Quantity,Delivered_Quantity\n"
            "SUP1,Acme Corp,P001,2026-01-01,2026-01-05,2026-01-05,100,110\n"
            "SUP1,Acme Inc,P002,2026-01-02,2026-01-06,2026-01-06,50,50\n"
        )
        cleaned, warnings = load_and_validate_supplier_csv(io.StringIO(csv_text))
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(len(warnings), 2)


class TestSupplierMetricsAndCharts(unittest.TestCase):
    """Tests for delivery time, on-time rate, delay, fulfillment, and Plotly charts."""

    def test_enrich_supplier_orders_on_time_boundary_and_delays(self) -> None:
        df = _deterministic_supplier_df()
        enriched = enrich_supplier_orders(df)

        # Chronological order: 01-01 (SUP_A, early), 01-02 (SUP_B, exact), 01-05 (SUP_B, +2d),
        # 01-10 (SUP_A, exact), 01-12 (SUP_B, +4d)
        self.assertEqual(list(enriched["Is_On_Time"]), [True, True, False, True, False])
        self.assertEqual(list(enriched["Delay_Days"]), [0, 0, 2, 0, 4])
        self.assertEqual(list(enriched["Delivery_Time_Days"]), [4, 5, 7, 6, 9])

    def test_calculate_supplier_metrics_exact_values(self) -> None:
        df = _deterministic_supplier_df()
        metrics = calculate_supplier_metrics(df)

        self.assertEqual(list(metrics["Supplier_ID"]), ["SUP_A", "SUP_B"])

        row_a = metrics.loc[metrics["Supplier_ID"] == "SUP_A"].iloc[0]
        self.assertEqual(row_a["Total_Orders"], 2)
        self.assertEqual(row_a["On_Time_Orders"], 2)
        self.assertEqual(row_a["Delayed_Orders"], 0)
        self.assertAlmostEqual(row_a["On_Time_Delivery_Rate_Pct"], 100.0)
        self.assertAlmostEqual(row_a["Avg_Delivery_Time_Days"], 5.0)
        self.assertAlmostEqual(row_a["Avg_Delay_Days"], 0.0)
        self.assertAlmostEqual(row_a["Fulfillment_Rate_Pct"], 90.0)

        row_b = metrics.loc[metrics["Supplier_ID"] == "SUP_B"].iloc[0]
        self.assertEqual(row_b["Total_Orders"], 3)
        self.assertEqual(row_b["On_Time_Orders"], 1)
        self.assertEqual(row_b["Delayed_Orders"], 2)
        self.assertAlmostEqual(row_b["On_Time_Delivery_Rate_Pct"], 33.33)
        self.assertAlmostEqual(row_b["Avg_Delivery_Time_Days"], 7.0)
        self.assertAlmostEqual(row_b["Avg_Delay_Days"], 3.0)
        self.assertAlmostEqual(row_b["Fulfillment_Rate_Pct"], 66.67)

    def test_summarize_supplier_performance_exact_values(self) -> None:
        df = _deterministic_supplier_df()
        summary = summarize_supplier_performance(df)

        self.assertEqual(summary["total_suppliers"], 2)
        self.assertEqual(summary["total_orders"], 5)
        self.assertEqual(summary["on_time_orders"], 3)
        self.assertEqual(summary["delayed_orders"], 2)
        self.assertAlmostEqual(summary["overall_on_time_rate_pct"], 60.0)
        # Total delivered = 100 + 80 + 50 + 100 + 50 = 380; ordered = 500 -> 76.0%
        self.assertAlmostEqual(summary["overall_fulfillment_rate_pct"], 76.0)
        # Delivery times = [4, 5, 7, 6, 9] -> sum 31 / 5 = 6.2
        self.assertAlmostEqual(summary["avg_delivery_time_days"], 6.2)
        # Delayed delays = [2, 4] -> 3.0
        self.assertAlmostEqual(summary["avg_delay_days"], 3.0)

    def test_get_supplier_options_and_detail(self) -> None:
        df = _deterministic_supplier_df()
        options = get_supplier_options(df)
        self.assertEqual(options, [("SUP_A", "Alpha Supply"), ("SUP_B", "Beta Logistics")])

        detail, orders = get_supplier_detail(df, "SUP_B")
        self.assertEqual(detail["Supplier_ID"], "SUP_B")
        self.assertEqual(len(orders), 3)

        with self.assertRaises(SupplierError):
            get_supplier_detail(df, "UNKNOWN")

    def test_supplier_plotly_charts(self) -> None:
        df = generate_sample_supplier_data(orders_per_supplier=5, seed=7, end_date="2026-08-31")
        metrics_df = calculate_supplier_metrics(df)
        _, orders = get_supplier_detail(df, "SUP001")

        fig1 = plot_supplier_comparison(metrics_df)
        fig2 = plot_on_time_vs_delayed(metrics_df)
        fig3 = plot_avg_delivery_time(metrics_df)
        fig4 = plot_supplier_order_delivery_times(orders, "SUP001 — Apex Precision Components")

        for fig in (fig1, fig2, fig3, fig4):
            self.assertIsInstance(fig, go.Figure)
            self.assertGreaterEqual(len(fig.data), 1)


if __name__ == "__main__":
    unittest.main()
