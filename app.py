"""Entry point for the AI-Powered Supply Chain Demand Forecasting and Optimization Platform."""

import streamlit as st

from modules.views import (
    render_analytics_dashboard_page,
    render_data_upload_page,
    render_demand_forecasting_page,
    render_inventory_management_page,
    render_supplier_performance_page,
)


MODULES = {
    "Overview": "Platform summary, project scope, and module readiness.",
    "Data Upload": "Load synthetic demo data, download sample CSV, or upload historical sales data.",
    "Demand Forecasting": "Train a Random Forest Regressor on historical sales and forecast the next 7 days.",
    "Inventory Management": "Detect stock shortages, classify stock status, and compute reorder recommendations.",
    "Supplier Performance": "Analyze supplier lead times, delivery reliability, and fulfillment trends.",
    "Analytics Dashboard": "Explore interactive KPI summaries and supply chain visualizations.",
}

IMPLEMENTED_MODULES = {
    "Overview",
    "Data Upload",
    "Demand Forecasting",
    "Inventory Management",
    "Supplier Performance",
    "Analytics Dashboard",
}


def render_overview() -> None:
    """Render the main landing view for the prototype."""
    st.subheader("Project Overview")
    st.write(
        "This academic ABL 1 micro-project prototype provides a modular foundation "
        "for supply chain demand forecasting, inventory optimization, and supplier analytics."
    )

    st.markdown("### Platform Modules")
    for name, description in MODULES.items():
        if name == "Overview":
            continue
        status_label = "Implemented" if name in IMPLEMENTED_MODULES else "Planned"
        st.markdown(f"- **{name}** ({status_label}): {description}")

    st.info(
        "Active capabilities: Historical sales CSV upload/validation, synthetic demo dataset "
        "generation & download, Random Forest demand forecasting with 7-day predictions, "
        "inventory shortage detection with safety-stock and reorder quantity recommendations, "
        "supplier performance analysis with delivery reliability and fulfillment metrics, "
        "and the consolidated interactive Analytics Dashboard. "
        "Additional forecasting models (such as ARIMA and XGBoost) are planned for future iterations."
    )


def render_module_placeholder(module_name: str, description: str) -> None:
    """Render a clean placeholder view for an unimplemented module."""
    st.subheader(module_name)
    st.write(description)
    st.warning("This module is not implemented yet. Awaiting next implementation step.")


def main() -> None:
    """Configure and render the Streamlit application."""
    st.set_page_config(
        page_title="AI Supply Chain Forecasting Platform",
        page_icon="📦",
        layout="wide",
    )

    st.title("AI-Powered Supply Chain Demand Forecasting and Optimization Platform")
    st.caption("Academic ABL 1 Micro-Project Prototype")

    st.sidebar.header("Navigation")
    selected_module = st.sidebar.radio("Select Module", list(MODULES.keys()))

    if selected_module == "Overview":
        render_overview()
    elif selected_module == "Data Upload":
        render_data_upload_page()
    elif selected_module == "Demand Forecasting":
        render_demand_forecasting_page()
    elif selected_module == "Inventory Management":
        render_inventory_management_page()
    elif selected_module == "Supplier Performance":
        render_supplier_performance_page()
    elif selected_module == "Analytics Dashboard":
        render_analytics_dashboard_page()
    else:
        render_module_placeholder(selected_module, MODULES[selected_module])


if __name__ == "__main__":
    main()
