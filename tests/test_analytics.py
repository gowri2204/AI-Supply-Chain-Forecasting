"""Unit and integration tests for the Analytics Dashboard module."""

from pathlib import Path
import unittest

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from modules.analytics import (
    build_analytics_snapshot,
    filter_sales_data,
    filter_supplier_data,
    get_analytics_filter_options,
    get_available_date_bounds,
)
from modules.charts import (
    plot_combined_future_forecast,
    plot_multi_product_sales_trend,
    plot_product_demand_comparison,
    plot_reorder_quantities,
    plot_stock_status_distribution,
)
from modules.data_handler import generate_sample_sales_data
from modules.supplier import generate_sample_supplier_data

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_deterministic_sales() -> pd.DataFrame:
    """Create deterministic 2-product, 20-day sales data with exact known KPIs."""
    dates = pd.date_range(start="2026-01-01", periods=20, freq="D")
    # P001: 20 units/day, lead_time=5 -> LTD=100, SS(20%)=20, RP=120. Stock=60 -> Critical, Reorder=60
    p1 = pd.DataFrame(
        {
            "Date": dates,
            "Product_ID": ["P001"] * 20,
            "Product_Name": ["Alpha Widget"] * 20,
            "Sales": [20] * 20,
            "Current_Stock": [60] * 20,
            "Lead_Time": [5] * 20,
        }
    )
    # P002: 10 units/day, lead_time=4 -> LTD=40, SS(20%)=8, RP=48. Stock=44 -> Low, Reorder=4
    p2 = pd.DataFrame(
        {
            "Date": dates,
            "Product_ID": ["P002"] * 20,
            "Product_Name": ["Beta Gadget"] * 20,
            "Sales": [10] * 20,
            "Current_Stock": [44] * 20,
            "Lead_Time": [4] * 20,
        }
    )
    return pd.concat([p1, p2], ignore_index=True)


def _make_deterministic_suppliers() -> pd.DataFrame:
    """Create deterministic 2-supplier delivery data with exact known KPIs."""
    return pd.DataFrame(
        [
            # SUP_A: P001, on time, 100/100
            {
                "Supplier_ID": "SUP_A",
                "Supplier_Name": "Alpha Supply",
                "Product_ID": "P001",
                "Order_Date": "2026-01-05",
                "Expected_Delivery_Date": "2026-01-10",
                "Actual_Delivery_Date": "2026-01-10",
                "Order_Quantity": 100,
                "Delivered_Quantity": 100,
            },
            # SUP_B: P002, delayed, 50/100
            {
                "Supplier_ID": "SUP_B",
                "Supplier_Name": "Beta Logistics",
                "Product_ID": "P002",
                "Order_Date": "2026-01-12",
                "Expected_Delivery_Date": "2026-01-15",
                "Actual_Delivery_Date": "2026-01-18",
                "Order_Quantity": 100,
                "Delivered_Quantity": 50,
            },
        ]
    )


class TestAnalyticsCalculationsAndFilters(unittest.TestCase):
    """Tests for unified KPI computation, filtering, edge cases, and charts."""

    def test_kpi_calculations_exact_deterministic(self) -> None:
        sales_df = _make_deterministic_sales()
        supplier_df = _make_deterministic_suppliers()

        snapshot = build_analytics_snapshot(
            sales_df=sales_df,
            supplier_df=supplier_df,
            safety_stock_pct=20.0,
            n_estimators=50,
            random_state=42,
        )

        kpis = snapshot.kpis
        self.assertEqual(kpis["total_products"], 2)
        # 20*20 + 20*10 = 600
        self.assertAlmostEqual(kpis["total_sales_units"], 600.0)
        # 30 units/day across both products
        self.assertAlmostEqual(kpis["avg_daily_demand"], 30.0)
        # 7 days * (20 + 10) = 210
        self.assertAlmostEqual(kpis["total_forecasted_demand_7d"], 210.0)
        self.assertEqual(kpis["critical_stock_products"], 1)
        self.assertEqual(kpis["low_stock_products"], 1)
        self.assertEqual(kpis["healthy_stock_products"], 0)
        # 60 + 4 = 64
        self.assertAlmostEqual(kpis["total_recommended_reorder_qty"], 64.0)
        self.assertEqual(kpis["total_suppliers"], 2)
        # 1 of 2 on time -> 50.0%
        self.assertAlmostEqual(kpis["overall_on_time_delivery_rate_pct"], 50.0)
        # 150 / 200 -> 75.0%
        self.assertAlmostEqual(kpis["overall_fulfillment_rate_pct"], 75.0)

    def test_product_supplier_and_date_filters(self) -> None:
        sales_df = _make_deterministic_sales()
        supplier_df = _make_deterministic_suppliers()

        # Filter to P001 + SUP_A + full dates, applying product filter to supplier orders
        snapshot = build_analytics_snapshot(
            sales_df=sales_df,
            supplier_df=supplier_df,
            product_ids=["P001"],
            supplier_ids=["SUP_A", "SUP_B"],
            filter_supplier_by_product=True,
            n_estimators=50,
        )
        self.assertEqual(snapshot.kpis["total_products"], 1)
        self.assertAlmostEqual(snapshot.kpis["total_sales_units"], 400.0)
        self.assertAlmostEqual(snapshot.kpis["avg_daily_demand"], 20.0)
        self.assertAlmostEqual(snapshot.kpis["total_forecasted_demand_7d"], 140.0)
        self.assertEqual(snapshot.kpis["critical_stock_products"], 1)
        self.assertEqual(snapshot.kpis["low_stock_products"], 0)
        # Only SUP_A delivers P001 -> 1 supplier, 100% on time, 100% fulfillment
        self.assertEqual(snapshot.kpis["total_suppliers"], 1)
        self.assertAlmostEqual(snapshot.kpis["overall_on_time_delivery_rate_pct"], 100.0)
        self.assertAlmostEqual(snapshot.kpis["overall_fulfillment_rate_pct"], 100.0)

        # Date range filter on sales and supplier data
        filtered_sales = filter_sales_data(
            sales_df,
            product_ids=["P002"],
            start_date="2026-01-11",
            end_date="2026-01-20",
        )
        self.assertEqual(len(filtered_sales), 10)
        self.assertEqual(float(filtered_sales["Sales"].sum()), 100.0)

        filtered_sup = filter_supplier_data(
            supplier_df,
            start_date="2026-01-10",
            end_date="2026-01-20",
        )
        self.assertEqual(list(filtered_sup["Supplier_ID"]), ["SUP_B"])

    def test_empty_and_partial_data_handling(self) -> None:
        # Both None
        empty_snap = build_analytics_snapshot(sales_df=None, supplier_df=None)
        for val in empty_snap.kpis.values():
            self.assertIsNone(val)
        self.assertIsNone(get_available_date_bounds(None, None))

        # Both empty DataFrames
        empty_df_snap = build_analytics_snapshot(
            sales_df=pd.DataFrame(), supplier_df=pd.DataFrame()
        )
        for val in empty_df_snap.kpis.values():
            self.assertIsNone(val)

        # Only sales_df present
        sales_only = build_analytics_snapshot(
            sales_df=_make_deterministic_sales(),
            supplier_df=None,
            n_estimators=50,
        )
        self.assertEqual(sales_only.kpis["total_products"], 2)
        self.assertIsNone(sales_only.kpis["total_suppliers"])
        self.assertIsNone(sales_only.kpis["overall_on_time_delivery_rate_pct"])

        # Only supplier_df present
        sup_only = build_analytics_snapshot(
            sales_df=None,
            supplier_df=_make_deterministic_suppliers(),
        )
        self.assertIsNone(sup_only.kpis["total_products"])
        self.assertEqual(sup_only.kpis["total_suppliers"], 2)

        # Narrow date range leaving < 10 sales days -> historical KPIs work, forecast skipped gracefully
        short_snap = build_analytics_snapshot(
            sales_df=_make_deterministic_sales(),
            supplier_df=_make_deterministic_suppliers(),
            start_date="2026-01-01",
            end_date="2026-01-05",
        )
        self.assertEqual(short_snap.kpis["total_products"], 2)
        self.assertAlmostEqual(short_snap.kpis["total_sales_units"], 150.0)
        self.assertIsNone(short_snap.kpis["total_forecasted_demand_7d"])
        self.assertIsNone(short_snap.kpis["critical_stock_products"])
        self.assertTrue(len(short_snap.warnings) >= 1)

    def test_get_analytics_filter_options(self) -> None:
        sales_df = _make_deterministic_sales()
        supplier_df = _make_deterministic_suppliers()
        opts = get_analytics_filter_options(sales_df, supplier_df)
        self.assertEqual(
            opts["product_options"],
            [("P001", "Alpha Widget"), ("P002", "Beta Gadget")],
        )
        self.assertEqual(
            opts["supplier_options"],
            [("SUP_A", "Alpha Supply"), ("SUP_B", "Beta Logistics")],
        )
        self.assertEqual(
            opts["date_bounds"],
            (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-20")),
        )

    def test_analytics_plotly_charts(self) -> None:
        sales_df = generate_sample_sales_data(num_days=30, seed=42, end_date="2026-08-31")
        supplier_df = generate_sample_supplier_data(
            orders_per_supplier=5, seed=42, end_date="2026-08-31"
        )
        snapshot = build_analytics_snapshot(
            sales_df=sales_df,
            supplier_df=supplier_df,
            n_estimators=50,
        )

        figs = [
            plot_multi_product_sales_trend(snapshot.filtered_sales_df),
            plot_product_demand_comparison(snapshot.product_demand_df),
            plot_combined_future_forecast(snapshot.combined_future_df),
            plot_stock_status_distribution(snapshot.inventory_summary),
            plot_reorder_quantities(snapshot.inventory_df),
        ]
        for fig in figs:
            self.assertIsInstance(fig, go.Figure)
            self.assertGreaterEqual(len(fig.data), 1)


class TestAnalyticsDashboardIntegration(unittest.TestCase):
    """End-to-end Streamlit AppTest integration tests for Analytics Dashboard."""

    def test_overview_marks_analytics_dashboard_implemented(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        self.assertFalse(at.exception)
        overview_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("**Analytics Dashboard** (Implemented)", overview_markdown)

    def test_empty_dashboard_quick_load_and_kpis(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()
        at.sidebar.radio[0].set_value("Analytics Dashboard").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) >= 1)

        load_all_btn = [b for b in at.button if "Load All Synthetic Demo Data" in b.label][0]
        load_all_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("sales_df", at.session_state)
        self.assertIn("supplier_df", at.session_state)
        self.assertTrue(at.session_state["is_synthetic_demo"])
        self.assertTrue(at.session_state["supplier_is_synthetic_demo"])

        metric_labels = [m.label for m in at.metric]
        expected_labels = [
            "Total Products",
            "Total Sales Units",
            "Average Daily Demand",
            "Next 7-Day Forecasted Demand",
            "Total Recommended Reorder Qty",
            "Critical Stock Products",
            "Low Stock Products",
            "Total Suppliers",
            "Overall On-Time Delivery Rate",
            "Overall Supplier Fulfillment Rate",
        ]
        for label in expected_labels:
            self.assertIn(label, metric_labels)

    def test_dashboard_reflects_session_updates_and_filters(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()

        # Simulate user uploading custom sales and supplier datasets into session state
        at.session_state["sales_df"] = _make_deterministic_sales()
        at.session_state["data_source"] = "Uploaded CSV (custom_sales.csv)"
        at.session_state["is_synthetic_demo"] = False

        sup_df = _make_deterministic_suppliers()
        for col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
            sup_df[col] = pd.to_datetime(sup_df[col])
        at.session_state["supplier_df"] = sup_df
        at.session_state["supplier_data_source"] = "Uploaded CSV (custom_suppliers.csv)"
        at.session_state["supplier_is_synthetic_demo"] = False

        at.sidebar.radio[0].set_value("Analytics Dashboard").run()
        self.assertFalse(at.exception)

        metrics_by_label = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics_by_label["Total Products"], "2")
        self.assertEqual(metrics_by_label["Total Sales Units"], "600")
        self.assertEqual(metrics_by_label["Total Suppliers"], "2")
        self.assertEqual(metrics_by_label["Overall On-Time Delivery Rate"], "50.0%")
        self.assertEqual(metrics_by_label["Overall Supplier Fulfillment Rate"], "75.0%")

        # Filter down to single product P001 via multiselect
        at.multiselect[0].set_value(["P001"]).run()
        self.assertFalse(at.exception)
        filtered_metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(filtered_metrics["Total Products"], "1")
        self.assertEqual(filtered_metrics["Total Sales Units"], "400")


if __name__ == "__main__":
    unittest.main()
