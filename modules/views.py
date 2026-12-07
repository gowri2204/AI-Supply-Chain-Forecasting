"""Streamlit page views for Data Upload, Demand, Inventory, Suppliers, and Analytics."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from modules.analytics import (
    build_analytics_snapshot,
    get_analytics_filter_options,
)
from modules.charts import (
    plot_actual_vs_predicted,
    plot_avg_delivery_time,
    plot_combined_future_forecast,
    plot_future_forecast,
    plot_historical_sales,
    plot_multi_product_sales_trend,
    plot_on_time_vs_delayed,
    plot_product_demand_comparison,
    plot_reorder_quantities,
    plot_stock_status_distribution,
    plot_stock_vs_lead_time_demand,
    plot_supplier_comparison,
    plot_supplier_order_delivery_times,
)
from modules.data_handler import (
    REQUIRED_COLUMNS,
    DataValidationError,
    dataframe_to_csv_bytes,
    get_product_options,
    load_and_validate_csv,
    load_sample_sales_data,
    prepare_product_daily_series,
)
from modules.forecasting import (
    FEATURE_COLUMNS,
    ForecastingError,
    train_and_forecast_random_forest,
)
from modules.inventory import (
    DEFAULT_SAFETY_STOCK_PCT,
    InventoryError,
    generate_inventory_report,
    get_stock_alerts,
    summarize_inventory,
)
from modules.supplier import (
    SUPPLIER_REQUIRED_COLUMNS,
    SupplierError,
    calculate_supplier_metrics,
    get_supplier_detail,
    get_supplier_options,
    load_and_validate_supplier_csv,
    load_sample_supplier_data,
    summarize_supplier_performance,
    supplier_dataframe_to_csv_bytes,
)


def _activate_sample_dataset() -> None:
    """Load the synthetic demo dataset into session state."""
    sample_df = load_sample_sales_data()
    st.session_state["sales_df"] = sample_df
    st.session_state["data_source"] = "Synthetic Demo Data (sample_sales_data.csv)"
    st.session_state["is_synthetic_demo"] = True
    st.session_state["data_warnings"] = []


def render_data_upload_page() -> None:
    """Render the Data Upload & Synthetic Sample Dataset view."""
    st.subheader("Data Upload & Sample Dataset")
    st.write(
        "Upload your historical sales CSV file or load/download the built-in "
        "**synthetic demo dataset** to test demand forecasting."
    )

    st.info(
        "Notice: The built-in sample dataset is **synthetic demo data** created solely "
        "for demonstrating and testing the forecasting pipeline."
    )

    col_sample, col_upload = st.columns(2)

    with col_sample:
        st.markdown("### 1. Synthetic Demo Dataset")
        st.write(
            "Includes daily synthetic sales, stock levels, and supplier lead times "
            "for 3 sample products."
        )

        sample_df = load_sample_sales_data()
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if st.button("Load Synthetic Demo Data", type="primary", width="stretch"):
                _activate_sample_dataset()
                st.success("Loaded synthetic demo dataset into the workspace.")

        with btn_col2:
            st.download_button(
                label="Download Sample CSV",
                data=dataframe_to_csv_bytes(sample_df),
                file_name="sample_historical_sales.csv",
                mime="text/csv",
                width="stretch",
            )

    with col_upload:
        st.markdown("### 2. Upload Historical Sales CSV")
        st.caption(f"Required columns: {', '.join(REQUIRED_COLUMNS)}")

        uploaded_file = st.file_uploader(
            "Select a CSV file",
            type=["csv"],
            help="Upload a UTF-8 CSV containing historical sales records.",
        )

        if uploaded_file is not None:
            file_token = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("last_uploaded_token") != file_token:
                try:
                    uploaded_df, warnings = load_and_validate_csv(uploaded_file)
                except DataValidationError as exc:
                    st.error(f"CSV Validation Error: {exc}")
                else:
                    st.session_state["sales_df"] = uploaded_df
                    st.session_state["data_source"] = f"Uploaded CSV ({uploaded_file.name})"
                    st.session_state["is_synthetic_demo"] = False
                    st.session_state["data_warnings"] = warnings
                    st.session_state["last_uploaded_token"] = file_token
                    st.success(f"Successfully loaded '{uploaded_file.name}' ({len(uploaded_df)} rows).")
        else:
            st.session_state.pop("last_uploaded_token", None)

    st.divider()

    active_df: pd.DataFrame | None = st.session_state.get("sales_df")
    if active_df is None:
        st.warning(
            "No dataset is currently loaded. Click **Load Synthetic Demo Data** or upload "
            "a CSV file above to inspect data and run demand forecasting."
        )
        return

    data_source = st.session_state.get("data_source", "Active Dataset")
    st.markdown(f"### Active Dataset Preview — `{data_source}`")

    if st.session_state.get("is_synthetic_demo", False):
        st.caption("Active data source: Synthetic demo data (generated for demonstration).")

    for warning_msg in st.session_state.get("data_warnings", []):
        st.warning(warning_msg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", f"{len(active_df):,}")
    m2.metric("Unique Products", f"{active_df['Product_ID'].nunique():,}")
    m3.metric("Start Date", active_df["Date"].min().strftime("%Y-%m-%d"))
    m4.metric("End Date", active_df["Date"].max().strftime("%Y-%m-%d"))

    display_df = active_df.copy()
    display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_df.head(100), width="stretch", hide_index=True)

    with st.expander("Product Summary"):
        summary_df = (
            active_df.groupby(["Product_ID", "Product_Name"], as_index=False)
            .agg(
                Records=("Date", "count"),
                Total_Sales=("Sales", "sum"),
                Avg_Daily_Sales=("Sales", "mean"),
                Latest_Stock=("Current_Stock", "last"),
                Lead_Time_Days=("Lead_Time", "mean"),
            )
            .round(2)
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)


def render_demand_forecasting_page() -> None:
    """Render the Random Forest Demand Forecasting view."""
    st.subheader("Demand Forecasting (Random Forest Regressor)")
    st.write(
        "Train a scikit-learn **Random Forest Regressor** on historical sales data using "
        "date-based features (`month`, `day`, `day_of_week`, `day_of_year`, `is_weekend`), "
        "evaluate test accuracy with MAE and RMSE, and forecast the next 7 days."
    )

    active_df: pd.DataFrame | None = st.session_state.get("sales_df")
    if active_df is None:
        st.warning(
            "No dataset is loaded yet. Upload your CSV in **Data Upload** or load the "
            "synthetic demo dataset below to get started."
        )
        if st.button("Load Synthetic Demo Data Now", type="primary"):
            _activate_sample_dataset()
            st.rerun()
        return

    data_source = st.session_state.get("data_source", "Active Dataset")
    if st.session_state.get("is_synthetic_demo", False):
        st.info(
            f"Currently forecasting on **synthetic demo data** (`{data_source}`). "
            "Upload your own CSV in **Data Upload** to forecast real sales."
        )
    else:
        st.caption(f"Active dataset: `{data_source}`")

    product_options = get_product_options(active_df)
    if not product_options:
        st.error("No products were found in the active dataset.")
        return

    option_labels = {pid: f"{pid} — {pname}" for pid, pname in product_options}

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    with ctrl_col1:
        selected_product_id = st.selectbox(
            "Select Product",
            options=[pid for pid, _ in product_options],
            format_func=lambda pid: option_labels[pid],
        )
    with ctrl_col2:
        test_ratio_pct = st.slider(
            "Test Split (%)",
            min_value=15,
            max_value=35,
            value=20,
            step=5,
            help="Percentage of most recent historical days reserved for model evaluation.",
        )
    with ctrl_col3:
        n_estimators = st.slider(
            "Random Forest Trees",
            min_value=50,
            max_value=300,
            value=100,
            step=50,
            help="Number of decision trees in the Random Forest Regressor.",
        )

    try:
        product_df = prepare_product_daily_series(active_df, selected_product_id)
    except DataValidationError as exc:
        st.error(str(exc))
        return

    product_label = option_labels[selected_product_id]

    # Product overview KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Daily Records", f"{len(product_df)}")
    k2.metric("Avg Daily Sales", f"{product_df['Sales'].mean():.1f}")
    k3.metric("Latest Current Stock", f"{int(product_df['Current_Stock'].iloc[-1])}")
    k4.metric("Lead Time (Days)", f"{product_df['Lead_Time'].iloc[-1]:.1f}")

    # 1. Historical Sales Chart
    st.markdown("### 1. Historical Sales")
    hist_fig = plot_historical_sales(product_df, product_label)
    st.plotly_chart(hist_fig, width="stretch")

    # Train Random Forest Regressor & evaluate
    try:
        result = train_and_forecast_random_forest(
            product_df=product_df,
            test_ratio=test_ratio_pct / 100.0,
            forecast_days=7,
            n_estimators=n_estimators,
            random_state=42,
        )
    except ForecastingError as exc:
        st.error(f"Cannot train forecasting model: {exc}")
        return

    st.markdown("### 2. Model Evaluation & Actual vs. Predicted Demand")
    st.caption(
        f"Features used: {', '.join(FEATURE_COLUMNS)} | "
        f"Training samples: {result.train_count} | Testing samples: {result.test_count}"
    )

    m_mae, m_rmse, m_train, m_test = st.columns(4)
    m_mae.metric("MAE (Mean Absolute Error)", f"{result.mae:.2f}")
    m_rmse.metric("RMSE (Root Mean Squared Error)", f"{result.rmse:.2f}")
    m_train.metric("Train Days", f"{result.train_count}")
    m_test.metric("Test Days", f"{result.test_count}")

    eval_fig = plot_actual_vs_predicted(result)
    st.plotly_chart(eval_fig, width="stretch")

    # 3. Future 7-Day Demand Forecast
    st.markdown("### 3. Next 7 Days Demand Forecast")
    st.caption(
        "The 7-day forecast is generated by fitting the Random Forest Regressor on all "
        "available historical days for the selected product."
    )

    future_fig = plot_future_forecast(product_df, result, history_window=30)
    st.plotly_chart(future_fig, width="stretch")

    forecast_table = result.future_df.copy()
    forecast_table["Date"] = forecast_table["Date"].dt.strftime("%Y-%m-%d")

    tbl_col, summary_col = st.columns([2, 1])
    with tbl_col:
        st.dataframe(forecast_table, width="stretch", hide_index=True)

    with summary_col:
        total_7day = float(result.future_df["Predicted_Demand"].sum())
        avg_7day = float(result.future_df["Predicted_Demand"].mean())
        st.metric("Total 7-Day Forecast", f"{total_7day:.1f} units")
        st.metric("Avg Daily Forecast", f"{avg_7day:.1f} units")
        st.download_button(
            label="Download 7-Day Forecast CSV",
            data=forecast_table.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_7days_{selected_product_id}.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_stock_alert_banners(alerts: dict[str, pd.DataFrame]) -> None:
    """Render Critical and Low stock alert banners from get_stock_alerts output."""
    critical_df = alerts["critical"]
    low_df = alerts["low"]

    if critical_df.empty and low_df.empty:
        st.success(
            "All products are at **Healthy Stock** levels. No immediate replenishment is required."
        )
        return

    for _, row in critical_df.iterrows():
        st.error(
            f"**CRITICAL STOCK — {row['Product_ID']} ({row['Product_Name']})**: "
            f"Current stock ({row['Current_Stock']:.1f}) is below estimated lead-time "
            f"demand ({row['Lead_Time_Demand']:.1f}). "
            f"Recommended reorder: **{row['Reorder_Quantity']:.1f} units**."
        )
    for _, row in low_df.iterrows():
        st.warning(
            f"**LOW STOCK — {row['Product_ID']} ({row['Product_Name']})**: "
            f"Current stock ({row['Current_Stock']:.1f}) is below the reorder point "
            f"({row['Reorder_Point']:.1f} = lead-time demand + safety stock). "
            f"Recommended reorder: **{row['Reorder_Quantity']:.1f} units**."
        )


def render_inventory_management_page() -> None:
    """Render the Inventory Shortage Detection and Reorder Recommendation view."""
    st.subheader("Inventory Management & Reorder Recommendations")
    st.write(
        "Detect upcoming stock shortages, classify inventory health, and calculate "
        "recommended reorder quantities using Random Forest demand forecasts, supplier "
        "lead times, and a configurable safety-stock buffer."
    )

    active_df: pd.DataFrame | None = st.session_state.get("sales_df")
    if active_df is None:
        st.warning(
            "No dataset is loaded yet. Upload your CSV in **Data Upload** or load the "
            "synthetic demo dataset below to run inventory analysis."
        )
        if st.button("Load Synthetic Demo Data Now", type="primary"):
            _activate_sample_dataset()
            st.rerun()
        return

    data_source = st.session_state.get("data_source", "Active Dataset")
    if st.session_state.get("is_synthetic_demo", False):
        st.info(
            f"Currently analyzing inventory on **synthetic demo data** (`{data_source}`). "
            "Upload your own CSV in **Data Upload** to evaluate real inventory."
        )
    else:
        st.caption(f"Active dataset: `{data_source}`")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
    with ctrl_col1:
        safety_stock_pct = st.slider(
            "Safety Stock (%)",
            min_value=0,
            max_value=100,
            value=int(DEFAULT_SAFETY_STOCK_PCT),
            step=5,
            help="Buffer stock calculated as a percentage of estimated lead-time demand.",
        )
    with ctrl_col2:
        test_ratio_pct = st.slider(
            "Forecast Test Split (%)",
            min_value=15,
            max_value=35,
            value=20,
            step=5,
            help="Percentage of recent historical days used to evaluate the forecasting model.",
        )
    with ctrl_col3:
        n_estimators = st.slider(
            "Random Forest Trees",
            min_value=50,
            max_value=300,
            value=100,
            step=50,
            help="Number of decision trees used by the Random Forest demand forecaster.",
        )

    try:
        inventory_df, warnings = generate_inventory_report(
            df=active_df,
            safety_stock_pct=float(safety_stock_pct),
            test_ratio=test_ratio_pct / 100.0,
            forecast_days=7,
            n_estimators=n_estimators,
            random_state=42,
        )
    except InventoryError as exc:
        st.error(f"Inventory Analysis Error: {exc}")
        return

    for warning_msg in warnings:
        st.warning(warning_msg)

    summary = summarize_inventory(inventory_df)
    alerts = get_stock_alerts(inventory_df)

    # 1. Inventory Summary Metrics
    st.markdown("### 1. Inventory Summary Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Products", f"{summary['total_products']}")
    m2.metric("Critical Stock", f"{summary['critical_count']}")
    m3.metric("Low Stock", f"{summary['low_count']}")
    m4.metric("Healthy Stock", f"{summary['healthy_count']}")
    m5.metric("Total Reorder Qty", f"{summary['total_reorder_quantity']:,.1f} units")

    # 2. Critical & Low-Stock Alerts
    st.markdown("### 2. Critical & Low-Stock Alerts")
    _render_stock_alert_banners(alerts)

    # 3. Product-Wise Stock & Reorder Recommendations Table
    st.markdown("### 3. Product-Wise Stock & Reorder Recommendations")
    display_columns = [
        "Product_ID",
        "Product_Name",
        "Current_Stock",
        "Estimated_Daily_Demand",
        "Lead_Time_Days",
        "Lead_Time_Demand",
        "Safety_Stock",
        "Reorder_Point",
        "Reorder_Quantity",
        "Stock_Status",
    ]
    st.dataframe(inventory_df[display_columns], width="stretch", hide_index=True)

    dl_col1, dl_col2 = st.columns([2, 1])
    with dl_col1:
        st.caption(
            f"{summary['products_needing_reorder']} of {summary['total_products']} product(s) "
            f"currently require replenishment (total recommended reorder: "
            f"{summary['total_reorder_quantity']:,.1f} units)."
        )
    with dl_col2:
        st.download_button(
            label="Download Reorder Recommendation CSV",
            data=dataframe_to_csv_bytes(inventory_df),
            file_name="reorder_recommendations.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

    # 4. Comparison Bar Chart
    st.markdown("### 4. Current Stock vs. Estimated Lead-Time Demand")
    stock_chart = plot_stock_vs_lead_time_demand(inventory_df)
    st.plotly_chart(stock_chart, width="stretch")

    # 5. Calculation Methodology & Simple Example
    with st.expander("How Inventory & Reorder Calculations Work"):
        st.markdown(
            """
            1. **Estimated Daily Demand**: Mean of the 7-day Random Forest demand forecast for each product.
            2. **Lead-Time Demand** = `Estimated Daily Demand × Lead Time (Days)`
            3. **Safety Stock** = `Lead-Time Demand × (Safety Stock % / 100)`
            4. **Reorder Quantity** = `max(0, Lead-Time Demand + Safety Stock - Current Stock)`
            5. **Stock Status**:
               - **Critical Stock**: `Current Stock < Lead-Time Demand`
               - **Low Stock**: `Lead-Time Demand ≤ Current Stock < Lead-Time Demand + Safety Stock`
               - **Healthy Stock**: `Current Stock ≥ Lead-Time Demand + Safety Stock`

            **Example**: If a product has `Estimated Daily Demand = 20 units/day`, `Lead Time = 5 days`,
            `Safety Stock = 20%`, and `Current Stock = 90 units`:
            - `Lead-Time Demand = 20 × 5 = 100 units`
            - `Safety Stock = 100 × 0.20 = 20 units`
            - `Reorder Point = 100 + 20 = 120 units`
            - `Reorder Quantity = max(0, 120 - 90) = 30 units`
            - Since `90 < 100`, the status is **Critical Stock**.
            """
        )


def _activate_sample_supplier_dataset() -> None:
    """Load the synthetic demo supplier delivery dataset into session state."""
    sample_df = load_sample_supplier_data()
    st.session_state["supplier_df"] = sample_df
    st.session_state["supplier_data_source"] = "Synthetic Demo Data (sample_supplier_data.csv)"
    st.session_state["supplier_is_synthetic_demo"] = True
    st.session_state["supplier_data_warnings"] = []


def render_supplier_performance_page() -> None:
    """Render the Supplier Performance Analysis view."""
    st.subheader("Supplier Performance Analysis")
    st.write(
        "Evaluate supplier delivery reliability, lead times, delayed order counts, "
        "and order fulfillment rates across your supply base."
    )

    if "supplier_df" not in st.session_state or st.session_state["supplier_df"] is None:
        _activate_sample_supplier_dataset()

    sample_supplier_df = load_sample_supplier_data()
    col_demo, col_upload = st.columns(2)

    with col_demo:
        st.markdown("### 1. Synthetic Supplier Demo Data")
        st.write(
            f"Built-in **synthetic demo dataset** with {sample_supplier_df['Supplier_ID'].nunique()} "
            f"suppliers and {len(sample_supplier_df)} simulated delivery orders."
        )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Load Synthetic Supplier Data", type="primary", width="stretch"):
                _activate_sample_supplier_dataset()
                st.success("Loaded synthetic supplier demo dataset.")
        with btn_col2:
            st.download_button(
                label="Download Sample Supplier CSV",
                data=supplier_dataframe_to_csv_bytes(sample_supplier_df),
                file_name="sample_supplier_delivery_data.csv",
                mime="text/csv",
                width="stretch",
            )

    with col_upload:
        st.markdown("### 2. Upload Supplier Delivery CSV")
        st.caption(f"Required columns: {', '.join(SUPPLIER_REQUIRED_COLUMNS)}")

        uploaded_supplier_file = st.file_uploader(
            "Select a supplier delivery CSV file",
            type=["csv"],
            key="supplier_csv_uploader",
            help="Upload a UTF-8 CSV containing supplier order and delivery records.",
        )

        if uploaded_supplier_file is not None:
            file_token = (uploaded_supplier_file.name, uploaded_supplier_file.size)
            if st.session_state.get("supplier_last_uploaded_token") != file_token:
                try:
                    uploaded_df, warnings = load_and_validate_supplier_csv(uploaded_supplier_file)
                except SupplierError as exc:
                    st.error(f"Supplier CSV Validation Error: {exc}")
                else:
                    st.session_state["supplier_df"] = uploaded_df
                    st.session_state["supplier_data_source"] = (
                        f"Uploaded CSV ({uploaded_supplier_file.name})"
                    )
                    st.session_state["supplier_is_synthetic_demo"] = False
                    st.session_state["supplier_data_warnings"] = warnings
                    st.session_state["supplier_last_uploaded_token"] = file_token
                    st.success(
                        f"Successfully loaded '{uploaded_supplier_file.name}' "
                        f"({len(uploaded_df)} orders)."
                    )
        else:
            st.session_state.pop("supplier_last_uploaded_token", None)

    active_supplier_df: pd.DataFrame = st.session_state["supplier_df"]
    data_source = st.session_state.get("supplier_data_source", "Active Supplier Dataset")

    if st.session_state.get("supplier_is_synthetic_demo", False):
        st.info(
            f"Notice: Currently displaying **synthetic demo data** (`{data_source}`) created "
            "for demonstration and testing. Upload your own CSV above to analyze real supplier deliveries."
        )
    else:
        st.caption(f"Active supplier dataset: `{data_source}`")

    for warning_msg in st.session_state.get("supplier_data_warnings", []):
        st.warning(warning_msg)

    try:
        overall_summary = summarize_supplier_performance(active_supplier_df)
        supplier_metrics_df = calculate_supplier_metrics(active_supplier_df)
        supplier_options = get_supplier_options(active_supplier_df)
    except SupplierError as exc:
        st.error(f"Supplier Analysis Error: {exc}")
        return

    st.divider()

    # 1. Overall Supplier KPIs
    st.markdown("### 1. Supply-Base Overview Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Suppliers", f"{overall_summary['total_suppliers']:,}")
    k2.metric("Total Orders", f"{overall_summary['total_orders']:,}")
    k3.metric(
        "Overall On-Time Delivery Rate",
        f"{overall_summary['overall_on_time_rate_pct']:.1f}%",
    )
    k4.metric(
        "Overall Fulfillment Rate",
        f"{overall_summary['overall_fulfillment_rate_pct']:.1f}%",
    )
    st.caption(
        f"Delayed Orders: {overall_summary['delayed_orders']} of {overall_summary['total_orders']} | "
        f"Avg Delivery Time: {overall_summary['avg_delivery_time_days']:.2f} days | "
        f"Avg Delay (Delayed Orders): {overall_summary['avg_delay_days']:.2f} days"
    )

    # 2. Supplier-Wise Performance Table
    st.markdown("### 2. Supplier-Wise Performance Table")
    st.dataframe(supplier_metrics_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download Supplier Performance Summary CSV",
        data=supplier_metrics_df.to_csv(index=False).encode("utf-8"),
        file_name="supplier_performance_summary.csv",
        mime="text/csv",
    )

    # 3. Interactive Supplier Comparison Charts
    st.markdown("### 3. Supplier Comparison & Delivery Charts")
    comparison_fig = plot_supplier_comparison(supplier_metrics_df)
    st.plotly_chart(comparison_fig, width="stretch")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        on_time_fig = plot_on_time_vs_delayed(supplier_metrics_df)
        st.plotly_chart(on_time_fig, width="stretch")
    with chart_col2:
        delivery_time_fig = plot_avg_delivery_time(supplier_metrics_df)
        st.plotly_chart(delivery_time_fig, width="stretch")

    # 4. Individual Supplier Inspector
    st.markdown("### 4. Inspect Individual Supplier")
    option_labels = {sid: f"{sid} — {sname}" for sid, sname in supplier_options}
    selected_supplier_id = st.selectbox(
        "Select Supplier",
        options=[sid for sid, _ in supplier_options],
        format_func=lambda sid: option_labels[sid],
    )

    supplier_detail, supplier_orders = get_supplier_detail(
        active_supplier_df, selected_supplier_id
    )
    supplier_label = option_labels[selected_supplier_id]

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Orders", f"{supplier_detail['Total_Orders']}")
    s2.metric("On-Time Rate", f"{supplier_detail['On_Time_Delivery_Rate_Pct']:.1f}%")
    s3.metric("Delayed Orders", f"{supplier_detail['Delayed_Orders']}")
    s4.metric("Avg Delivery Time", f"{supplier_detail['Avg_Delivery_Time_Days']:.1f} d")
    s5.metric("Avg Delay", f"{supplier_detail['Avg_Delay_Days']:.1f} d")
    s6.metric("Fulfillment Rate", f"{supplier_detail['Fulfillment_Rate_Pct']:.1f}%")

    timeline_fig = plot_supplier_order_delivery_times(supplier_orders, supplier_label)
    st.plotly_chart(timeline_fig, width="stretch")

    display_orders = supplier_orders.copy()
    for date_col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
        display_orders[date_col] = display_orders[date_col].dt.strftime("%Y-%m-%d")

    order_columns = [
        "Product_ID",
        "Order_Date",
        "Expected_Delivery_Date",
        "Actual_Delivery_Date",
        "Delivery_Time_Days",
        "Delay_Days",
        "Delivery_Status",
        "Order_Quantity",
        "Delivered_Quantity",
        "Fulfillment_Rate_Pct",
    ]
    st.dataframe(display_orders[order_columns], width="stretch", hide_index=True)

    with st.expander("How Supplier Performance Metrics Work"):
        st.markdown(
            """
            - **On-Time Order**: An order where `Actual_Delivery_Date <= Expected_Delivery_Date`.
            - **On-Time Delivery Rate (%)** = `(On-Time Orders / Total Orders) × 100`.
            - **Delayed Order Count**: Orders where `Actual_Delivery_Date > Expected_Delivery_Date`.
            - **Average Delivery Time (Days)**: Mean of `(Actual_Delivery_Date - Order_Date)` across orders.
            - **Average Delay (Days)**: Mean of `(Actual_Delivery_Date - Expected_Delivery_Date)` across delayed orders (`0.0` when there are no delayed orders).
            - **Fulfillment Rate (%)** = `(Total Delivered Quantity / Total Order Quantity) × 100`.
            """
        )


def _format_metric(value: int | float | None, fmt: str) -> str:
    """Format an optional KPI metric value cleanly, returning 'N/A' when unavailable."""
    if value is None:
        return "N/A"
    return fmt.format(value)


def render_analytics_dashboard_page() -> None:
    """Render the consolidated Supply Chain Analytics Dashboard."""
    st.subheader("Supply Chain Analytics Dashboard")
    st.write(
        "Consolidated KPI summary and interactive visualizations across historical sales, "
        "Random Forest demand forecasts, inventory health, and supplier delivery performance."
    )

    sales_df: pd.DataFrame | None = st.session_state.get("sales_df")
    supplier_df: pd.DataFrame | None = st.session_state.get("supplier_df")

    sales_missing = sales_df is None or sales_df.empty
    supplier_missing = supplier_df is None or supplier_df.empty

    # Quick-load actions when datasets are missing from session state
    if sales_missing or supplier_missing:
        missing_parts: list[str] = []
        if sales_missing:
            missing_parts.append("historical sales data (from **Data Upload**)")
        if supplier_missing:
            missing_parts.append("supplier delivery data (from **Supplier Performance**)")
        st.warning(
            f"Missing active dataset(s): {' and '.join(missing_parts)}. "
            "Upload your own CSVs in those modules or load synthetic demo data below."
        )

        btn_cols = st.columns(3)
        if sales_missing:
            with btn_cols[0]:
                if st.button("Load Synthetic Sales Demo Data", width="stretch"):
                    _activate_sample_dataset()
                    st.rerun()
        if supplier_missing:
            with btn_cols[1]:
                if st.button("Load Synthetic Supplier Demo Data", width="stretch"):
                    _activate_sample_supplier_dataset()
                    st.rerun()
        with btn_cols[2]:
            if st.button("Load All Synthetic Demo Data", type="primary", width="stretch"):
                if sales_missing:
                    _activate_sample_dataset()
                if supplier_missing:
                    _activate_sample_supplier_dataset()
                st.rerun()

        if sales_missing and supplier_missing:
            return

    # Clearly label active data sources and synthetic demo usage
    source_notes: list[str] = []
    has_synthetic_demo = False
    if not sales_missing:
        sales_source = st.session_state.get("data_source", "Active Sales Dataset")
        is_sales_demo = bool(st.session_state.get("is_synthetic_demo", False))
        has_synthetic_demo = has_synthetic_demo or is_sales_demo
        source_notes.append(
            f"Sales: `{sales_source}`" + (" (Synthetic Demo Data)" if is_sales_demo else "")
        )
    if not supplier_missing:
        sup_source = st.session_state.get("supplier_data_source", "Active Supplier Dataset")
        is_sup_demo = bool(st.session_state.get("supplier_is_synthetic_demo", False))
        has_synthetic_demo = has_synthetic_demo or is_sup_demo
        source_notes.append(
            f"Supplier: `{sup_source}`" + (" (Synthetic Demo Data)" if is_sup_demo else "")
        )

    if has_synthetic_demo:
        st.info(
            "Notice: **Synthetic demo data** is currently active for demonstration ("
            + " | ".join(source_notes)
            + "). Upload your own CSVs in **Data Upload** or **Supplier Performance** to analyze real data."
        )
    elif source_notes:
        st.caption("Active data sources — " + " | ".join(source_notes))

    # --- Filters ---
    filter_opts = get_analytics_filter_options(sales_df, supplier_df)
    product_options: list[tuple[str, str]] = filter_opts["product_options"]
    supplier_options: list[tuple[str, str]] = filter_opts["supplier_options"]
    date_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = filter_opts["date_bounds"]

    # Scope widget keys to current dataset options so new uploads reset filters cleanly
    dataset_signature = hashlib.md5(
        f"{product_options}|{supplier_options}|{date_bounds}".encode("utf-8")
    ).hexdigest()[:8]

    st.markdown("### Dashboard Filters")
    f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 2, 1])

    selected_products: list[str] | None = None
    with f_col1:
        if product_options:
            prod_labels = {pid: f"{pid} — {pname}" for pid, pname in product_options}
            all_pids = [pid for pid, _ in product_options]
            selected_products = st.multiselect(
                "Filter by Product",
                options=all_pids,
                default=all_pids,
                format_func=lambda pid: prod_labels[pid],
                key=f"analytics_products_{dataset_signature}",
            )
        else:
            st.caption("Product filter available once sales data is loaded.")

    selected_suppliers: list[str] | None = None
    with f_col2:
        if supplier_options:
            sup_labels = {sid: f"{sid} — {sname}" for sid, sname in supplier_options}
            all_sids = [sid for sid, _ in supplier_options]
            selected_suppliers = st.multiselect(
                "Filter by Supplier",
                options=all_sids,
                default=all_sids,
                format_func=lambda sid: sup_labels[sid],
                key=f"analytics_suppliers_{dataset_signature}",
            )
        else:
            st.caption("Supplier filter available once supplier data is loaded.")

    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    with f_col3:
        if date_bounds is not None:
            min_dt, max_dt = date_bounds[0].date(), date_bounds[1].date()
            picked_range = st.date_input(
                "Date Range",
                value=(min_dt, max_dt),
                min_value=min_dt,
                max_value=max_dt,
                key=f"analytics_dates_{dataset_signature}",
            )
            if isinstance(picked_range, (tuple, list)):
                if len(picked_range) == 2:
                    start_date = pd.Timestamp(picked_range[0])
                    end_date = pd.Timestamp(picked_range[1])
                elif len(picked_range) == 1:
                    start_date = pd.Timestamp(picked_range[0])
                    end_date = pd.Timestamp(picked_range[0])
            else:
                start_date = pd.Timestamp(picked_range)
                end_date = pd.Timestamp(picked_range)
        else:
            st.caption("Date filter available once data is loaded.")

    with f_col4:
        safety_stock_pct = st.number_input(
            "Safety Stock (%)",
            min_value=0,
            max_value=100,
            value=int(DEFAULT_SAFETY_STOCK_PCT),
            step=5,
            key="analytics_safety_stock_pct",
        )

    filter_supplier_by_product = False
    if product_options and supplier_options:
        filter_supplier_by_product = st.checkbox(
            "Apply Product filter to Supplier Analytics orders",
            value=False,
            key=f"analytics_sup_by_prod_{dataset_signature}",
        )

    snapshot = build_analytics_snapshot(
        sales_df=sales_df,
        supplier_df=supplier_df,
        product_ids=selected_products,
        supplier_ids=selected_suppliers,
        filter_supplier_by_product=filter_supplier_by_product,
        start_date=start_date,
        end_date=end_date,
        safety_stock_pct=float(safety_stock_pct),
        test_ratio=0.2,
        forecast_days=7,
        n_estimators=100,
        random_state=42,
    )

    for warning_msg in snapshot.warnings:
        st.warning(warning_msg)

    st.divider()

    # --- 1. KPI Summary ---
    st.markdown("### 1. KPI Summary")
    kpis = snapshot.kpis
    row1 = st.columns(5)
    row1[0].metric("Total Products", _format_metric(kpis["total_products"], "{:,}"))
    row1[1].metric("Total Sales Units", _format_metric(kpis["total_sales_units"], "{:,.0f}"))
    row1[2].metric("Average Daily Demand", _format_metric(kpis["avg_daily_demand"], "{:,.1f}"))
    row1[3].metric(
        "Next 7-Day Forecasted Demand",
        _format_metric(kpis["total_forecasted_demand_7d"], "{:,.1f}"),
    )
    row1[4].metric(
        "Total Recommended Reorder Qty",
        _format_metric(kpis["total_recommended_reorder_qty"], "{:,.1f} units"),
    )

    row2 = st.columns(5)
    row2[0].metric(
        "Critical Stock Products",
        _format_metric(kpis["critical_stock_products"], "{:,}"),
    )
    row2[1].metric(
        "Low Stock Products",
        _format_metric(kpis["low_stock_products"], "{:,}"),
    )
    row2[2].metric("Total Suppliers", _format_metric(kpis["total_suppliers"], "{:,}"))
    row2[3].metric(
        "Overall On-Time Delivery Rate",
        _format_metric(kpis["overall_on_time_delivery_rate_pct"], "{:.1f}%"),
    )
    row2[4].metric(
        "Overall Supplier Fulfillment Rate",
        _format_metric(kpis["overall_fulfillment_rate_pct"], "{:.1f}%"),
    )

    st.divider()

    # --- 2. Demand Analytics ---
    st.markdown("### 2. Demand Analytics")
    if sales_missing:
        st.info("Load or upload historical sales data to view Demand Analytics.")
    elif snapshot.filtered_sales_df is None or snapshot.filtered_sales_df.empty:
        st.warning("No sales records match the current Product / Date filters.")
    else:
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.plotly_chart(
                plot_multi_product_sales_trend(snapshot.filtered_sales_df),
                width="stretch",
            )
        with d_col2:
            if not snapshot.product_demand_df.empty:
                st.plotly_chart(
                    plot_product_demand_comparison(snapshot.product_demand_df),
                    width="stretch",
                )

        if not snapshot.forecast_results:
            st.warning(
                "Not enough daily sales records in the selected range to generate "
                "Random Forest demand forecasts (at least 10 daily records per product required)."
            )
        else:
            f_chart_col1, f_chart_col2 = st.columns(2)
            with f_chart_col1:
                forecasted_pids = list(snapshot.forecast_results.keys())
                eval_pid = st.selectbox(
                    "Actual vs. Predicted Product",
                    options=forecasted_pids,
                    format_func=lambda pid: (
                        f"{pid} — {snapshot.forecast_results[pid].product_name}"
                    ),
                    key=f"analytics_eval_pid_{dataset_signature}",
                )
                selected_eval = snapshot.forecast_results[eval_pid]
                st.plotly_chart(
                    plot_actual_vs_predicted(selected_eval),
                    width="stretch",
                )
                st.caption(
                    f"Model evaluation for {selected_eval.product_id}: "
                    f"MAE = {selected_eval.mae:.2f}, RMSE = {selected_eval.rmse:.2f}"
                )

            with f_chart_col2:
                if not snapshot.combined_future_df.empty:
                    st.plotly_chart(
                        plot_combined_future_forecast(snapshot.combined_future_df),
                        width="stretch",
                    )

    st.divider()

    # --- 3. Inventory Analytics ---
    st.markdown("### 3. Inventory Analytics")
    if sales_missing:
        st.info("Load or upload historical sales data to view Inventory Analytics.")
    elif snapshot.inventory_df.empty or snapshot.inventory_summary is None:
        st.warning(
            "Inventory analytics are unavailable for the current filter selection "
            "(ensure at least 10 daily sales records exist per product)."
        )
    else:
        inv_col1, inv_col2 = st.columns([1, 2])
        with inv_col1:
            st.plotly_chart(
                plot_stock_status_distribution(snapshot.inventory_summary),
                width="stretch",
            )
        with inv_col2:
            st.plotly_chart(
                plot_stock_vs_lead_time_demand(snapshot.inventory_df),
                width="stretch",
            )

        st.plotly_chart(
            plot_reorder_quantities(snapshot.inventory_df),
            width="stretch",
        )

        st.markdown("#### Inventory Shortage Alerts")
        _render_stock_alert_banners(snapshot.stock_alerts)

    st.divider()

    # --- 4. Supplier Analytics ---
    st.markdown("### 4. Supplier Analytics")
    if supplier_missing:
        st.info("Load or upload supplier delivery data to view Supplier Analytics.")
    elif snapshot.supplier_metrics_df.empty:
        st.warning("No supplier order records match the current filters.")
    else:
        st.plotly_chart(
            plot_supplier_comparison(snapshot.supplier_metrics_df),
            width="stretch",
        )
        sup_col1, sup_col2 = st.columns(2)
        with sup_col1:
            st.plotly_chart(
                plot_avg_delivery_time(snapshot.supplier_metrics_df),
                width="stretch",
            )
        with sup_col2:
            st.plotly_chart(
                plot_on_time_vs_delayed(snapshot.supplier_metrics_df),
                width="stretch",
            )
