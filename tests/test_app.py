"""Integration tests for the Streamlit application using AppTest."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestStreamlitApp(unittest.TestCase):
    """End-to-end UI tests for app.py."""

    def test_overview_and_navigation_flow(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        # Navigate to Data Upload
        at.sidebar.radio[0].set_value("Data Upload").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.info) >= 1)

        # Load synthetic demo data via button
        load_btn = [b for b in at.button if "Load Synthetic Demo Data" in b.label][0]
        load_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("sales_df", at.session_state)
        self.assertTrue(at.session_state["is_synthetic_demo"])

        # Navigate to Demand Forecasting
        at.sidebar.radio[0].set_value("Demand Forecasting").run()
        self.assertFalse(at.exception)

        # Verify MAE and RMSE metrics rendered
        metric_labels = [m.label for m in at.metric]
        self.assertTrue(any("MAE" in label for label in metric_labels))
        self.assertTrue(any("RMSE" in label for label in metric_labels))

        # Navigate to Inventory Management
        at.sidebar.radio[0].set_value("Inventory Management").run()
        self.assertFalse(at.exception)

        inv_metric_labels = [m.label for m in at.metric]
        self.assertIn("Total Products", inv_metric_labels)
        self.assertIn("Critical Stock", inv_metric_labels)
        self.assertIn("Low Stock", inv_metric_labels)
        self.assertIn("Healthy Stock", inv_metric_labels)
        self.assertIn("Total Reorder Qty", inv_metric_labels)

    def test_demand_forecasting_quick_load_when_empty(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("Demand Forecasting").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) >= 1)

        quick_btn = [b for b in at.button if "Load Synthetic Demo Data Now" in b.label][0]
        quick_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("sales_df", at.session_state)

    def test_inventory_management_quick_load_when_empty(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("Inventory Management").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) >= 1)

        quick_btn = [b for b in at.button if "Load Synthetic Demo Data Now" in b.label][0]
        quick_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("sales_df", at.session_state)
        inv_metric_labels = [m.label for m in at.metric]
        self.assertIn("Total Products", inv_metric_labels)

    def test_supplier_performance_page_and_selector(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        overview_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("**Supplier Performance** (Implemented)", overview_markdown)

        at.sidebar.radio[0].set_value("Supplier Performance").run()
        self.assertFalse(at.exception)
        self.assertIn("supplier_df", at.session_state)
        self.assertTrue(at.session_state["supplier_is_synthetic_demo"])

        sup_metric_labels = [m.label for m in at.metric]
        self.assertIn("Total Suppliers", sup_metric_labels)
        self.assertIn("Total Orders", sup_metric_labels)
        self.assertIn("Overall On-Time Delivery Rate", sup_metric_labels)
        self.assertIn("Overall Fulfillment Rate", sup_metric_labels)

        # Verify supplier selector exists and works when switching suppliers
        self.assertTrue(len(at.selectbox) >= 1)
        at.selectbox[0].set_value("SUP004").run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
