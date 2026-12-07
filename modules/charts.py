"""Plotly visualization helpers for historical sales and demand forecasts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from modules.forecasting import ForecastResult


def plot_historical_sales(product_df: pd.DataFrame, product_label: str) -> go.Figure:
    """Create an interactive line chart of historical daily sales."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=product_df["Date"],
            y=product_df["Sales"],
            mode="lines+markers",
            name="Historical Sales",
            line={"color": "#1f77b4", "width": 2},
            marker={"size": 5},
        )
    )
    fig.update_layout(
        title=f"Historical Daily Sales — {product_label}",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        hovermode="x unified",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        height=380,
    )
    return fig


def plot_actual_vs_predicted(result: ForecastResult) -> go.Figure:
    """Create a comparison chart of actual vs. Random Forest predicted demand on the test split."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.test_dates,
            y=result.test_actual,
            mode="lines+markers",
            name="Actual Demand (Test)",
            line={"color": "#1f77b4", "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.test_dates,
            y=result.test_predicted,
            mode="lines+markers",
            name="Predicted Demand (Random Forest)",
            line={"color": "#ff7f0e", "width": 2.5, "dash": "dash"},
            marker={"size": 6, "symbol": "diamond"},
        )
    )
    fig.update_layout(
        title=f"Actual vs. Predicted Demand (Test Set) — {result.product_id} ({result.product_name})",
        xaxis_title="Date",
        yaxis_title="Demand (Units)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=400,
    )
    return fig


def plot_future_forecast(
    product_df: pd.DataFrame,
    result: ForecastResult,
    history_window: int = 30,
) -> go.Figure:
    """Plot recent historical sales alongside the next 7 days of forecasted demand."""
    recent_df = product_df.sort_values("Date").tail(history_window)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_df["Date"],
            y=recent_df["Sales"],
            mode="lines+markers",
            name=f"Recent Sales (Last {len(recent_df)} Days)",
            line={"color": "#1f77b4", "width": 2},
            marker={"size": 5},
        )
    )

    # Connect the last historical point to the first forecast point visually
    if not recent_df.empty and not result.future_df.empty:
        bridge_dates = pd.concat(
            [recent_df["Date"].iloc[-1:], result.future_df["Date"]],
            ignore_index=True,
        )
        bridge_values = pd.concat(
            [recent_df["Sales"].iloc[-1:].astype(float), result.future_df["Predicted_Demand"]],
            ignore_index=True,
        )
        fig.add_trace(
            go.Scatter(
                x=bridge_dates,
                y=bridge_values,
                mode="lines",
                line={"color": "#2ca02c", "width": 1.5, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=result.future_df["Date"],
            y=result.future_df["Predicted_Demand"],
            mode="lines+markers",
            name="7-Day Forecast (Random Forest)",
            line={"color": "#2ca02c", "width": 3},
            marker={"size": 8, "symbol": "circle"},
        )
    )

    fig.update_layout(
        title=f"Next 7 Days Demand Forecast — {result.product_id} ({result.product_name})",
        xaxis_title="Date",
        yaxis_title="Demand (Units)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=400,
    )
    return fig


def plot_stock_vs_lead_time_demand(inventory_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing current stock and estimated lead-time demand."""
    product_labels = [
        f"{pid} — {pname}"
        for pid, pname in zip(inventory_df["Product_ID"], inventory_df["Product_Name"])
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=product_labels,
            y=inventory_df["Current_Stock"],
            name="Current Stock",
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Bar(
            x=product_labels,
            y=inventory_df["Lead_Time_Demand"],
            name="Estimated Lead-Time Demand",
            marker_color="#ff7f0e",
        )
    )
    fig.update_layout(
        title="Current Stock vs. Estimated Lead-Time Demand by Product",
        xaxis_title="Product",
        yaxis_title="Units",
        barmode="group",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=420,
    )
    return fig


def _supplier_labels(supplier_metrics_df: pd.DataFrame) -> list[str]:
    """Format concise axis labels for supplier charts."""
    return [
        f"{sid} — {sname}"
        for sid, sname in zip(
            supplier_metrics_df["Supplier_ID"],
            supplier_metrics_df["Supplier_Name"],
        )
    ]


def plot_supplier_comparison(supplier_metrics_df: pd.DataFrame) -> go.Figure:
    """Compare on-time delivery rate and fulfillment rate across suppliers."""
    labels = _supplier_labels(supplier_metrics_df)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=supplier_metrics_df["On_Time_Delivery_Rate_Pct"],
            name="On-Time Delivery Rate (%)",
            marker_color="#1f77b4",
            text=supplier_metrics_df["On_Time_Delivery_Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=supplier_metrics_df["Fulfillment_Rate_Pct"],
            name="Fulfillment Rate (%)",
            marker_color="#2ca02c",
            text=supplier_metrics_df["Fulfillment_Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Supplier Comparison: On-Time Delivery Rate vs. Fulfillment Rate",
        xaxis_title="Supplier",
        yaxis_title="Percentage (%)",
        yaxis={"range": [0, 115]},
        barmode="group",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=430,
    )
    return fig


def plot_on_time_vs_delayed(supplier_metrics_df: pd.DataFrame) -> go.Figure:
    """Visualize on-time versus delayed order counts for each supplier."""
    labels = _supplier_labels(supplier_metrics_df)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=supplier_metrics_df["On_Time_Orders"],
            name="On-Time Orders",
            marker_color="#2ca02c",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=supplier_metrics_df["Delayed_Orders"],
            name="Delayed Orders",
            marker_color="#d62728",
        )
    )
    fig.update_layout(
        title="On-Time vs. Delayed Deliveries by Supplier",
        xaxis_title="Supplier",
        yaxis_title="Number of Orders",
        barmode="stack",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=420,
    )
    return fig


def plot_avg_delivery_time(supplier_metrics_df: pd.DataFrame) -> go.Figure:
    """Plot average delivery time in days for each supplier."""
    labels = _supplier_labels(supplier_metrics_df)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=supplier_metrics_df["Avg_Delivery_Time_Days"],
            name="Avg Delivery Time (Days)",
            marker_color="#ff7f0e",
            text=supplier_metrics_df["Avg_Delivery_Time_Days"].map(lambda v: f"{v:.1f}d"),
            textposition="outside",
            customdata=supplier_metrics_df["Avg_Delay_Days"],
            hovertemplate=(
                "%{x}<br>Avg Delivery Time: %{y:.2f} days"
                "<br>Avg Delay (Delayed Orders): %{customdata:.2f} days<extra></extra>"
            ),
        )
    )
    max_days = float(supplier_metrics_df["Avg_Delivery_Time_Days"].max()) if not supplier_metrics_df.empty else 10.0
    fig.update_layout(
        title="Average Delivery Time by Supplier (Days)",
        xaxis_title="Supplier",
        yaxis_title="Days",
        yaxis={"range": [0, max(5.0, max_days * 1.2)]},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        height=420,
    )
    return fig


def plot_supplier_order_delivery_times(
    supplier_orders_df: pd.DataFrame,
    supplier_label: str,
) -> go.Figure:
    """Plot expected lead time vs. actual delivery time across orders for one supplier."""
    ordered = supplier_orders_df.sort_values("Order_Date").reset_index(drop=True)
    order_labels = [
        f"#{idx + 1} ({dt.strftime('%Y-%m-%d')})"
        for idx, dt in enumerate(ordered["Order_Date"])
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=order_labels,
            y=ordered["Expected_Lead_Time_Days"],
            mode="lines+markers",
            name="Expected Lead Time (Days)",
            line={"color": "#1f77b4", "width": 2, "dash": "dash"},
            marker={"size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=order_labels,
            y=ordered["Delivery_Time_Days"],
            mode="lines+markers",
            name="Actual Delivery Time (Days)",
            line={"color": "#ff7f0e", "width": 2.5},
            marker={
                "size": 8,
                "color": [
                    "#2ca02c" if is_ok else "#d62728"
                    for is_ok in ordered["Is_On_Time"]
                ],
            },
        )
    )
    fig.update_layout(
        title=f"Order Delivery Timeline — {supplier_label}",
        xaxis_title="Order Sequence (Order Date)",
        yaxis_title="Days",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=380,
    )
    return fig


def plot_multi_product_sales_trend(sales_df: pd.DataFrame) -> go.Figure:
    """Plot historical daily sales trends across one or more products."""
    daily = (
        sales_df.groupby(["Product_ID", "Product_Name", "Date"], as_index=False)["Sales"]
        .sum()
        .sort_values(["Product_ID", "Date"])
    )

    fig = go.Figure()
    for (pid, pname), group in daily.groupby(["Product_ID", "Product_Name"], sort=True):
        fig.add_trace(
            go.Scatter(
                x=group["Date"],
                y=group["Sales"],
                mode="lines",
                name=f"{pid} — {pname}",
                line={"width": 2},
            )
        )

    fig.update_layout(
        title="Historical Daily Sales Trend by Product",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=400,
    )
    return fig


def plot_product_demand_comparison(product_demand_df: pd.DataFrame) -> go.Figure:
    """Compare historical average daily demand against 7-day forecasted daily demand by product."""
    labels = [
        f"{pid} — {pname}"
        for pid, pname in zip(product_demand_df["Product_ID"], product_demand_df["Product_Name"])
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=product_demand_df["Avg_Daily_Sales"],
            name="Historical Avg Daily Demand",
            marker_color="#1f77b4",
            customdata=product_demand_df["Total_Sales"],
            hovertemplate=(
                "%{x}<br>Historical Avg Daily Demand: %{y:.2f} units/day"
                "<br>Total Historical Sales: %{customdata:,.0f} units<extra></extra>"
            ),
        )
    )

    if (
        "Forecast_Daily_Demand" in product_demand_df.columns
        and product_demand_df["Forecast_Daily_Demand"].notna().any()
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=product_demand_df["Forecast_Daily_Demand"].fillna(0.0),
                name="Forecasted Daily Demand (Next 7 Days)",
                marker_color="#2ca02c",
            )
        )

    fig.update_layout(
        title="Product-Wise Demand Comparison (Historical vs. Forecasted Daily Demand)",
        xaxis_title="Product",
        yaxis_title="Units / Day",
        barmode="group",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=400,
    )
    return fig


def plot_combined_future_forecast(combined_future_df: pd.DataFrame) -> go.Figure:
    """Plot the next 7 days demand forecast across all forecasted products."""
    fig = go.Figure()

    for (pid, pname), group in combined_future_df.groupby(
        ["Product_ID", "Product_Name"], sort=True
    ):
        ordered = group.sort_values("Date")
        fig.add_trace(
            go.Scatter(
                x=ordered["Date"],
                y=ordered["Predicted_Demand"],
                mode="lines+markers",
                name=f"{pid} — {pname}",
                line={"width": 2.5},
                marker={"size": 7},
            )
        )

    if combined_future_df["Product_ID"].nunique() > 1:
        total_daily = (
            combined_future_df.groupby("Date", as_index=False)["Predicted_Demand"]
            .sum()
            .sort_values("Date")
        )
        fig.add_trace(
            go.Scatter(
                x=total_daily["Date"],
                y=total_daily["Predicted_Demand"],
                mode="lines+markers",
                name="Total Forecasted Demand",
                line={"color": "#111111", "width": 3, "dash": "dash"},
                marker={"size": 8, "symbol": "diamond"},
            )
        )

    fig.update_layout(
        title="Next 7 Days Demand Forecast Across Selected Products",
        xaxis_title="Date",
        yaxis_title="Predicted Demand (Units)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=400,
    )
    return fig


def plot_stock_status_distribution(inventory_summary: dict[str, int | float]) -> go.Figure:
    """Plot the distribution of Healthy, Low, and Critical stock products."""
    labels = ["Healthy Stock", "Low Stock", "Critical Stock"]
    values = [
        int(inventory_summary.get("healthy_count", 0)),
        int(inventory_summary.get("low_count", 0)),
        int(inventory_summary.get("critical_count", 0)),
    ]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker={"colors": colors},
                textinfo="label+value+percent",
            )
        ]
    )
    fig.update_layout(
        title="Inventory Stock Status Distribution",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        height=400,
    )
    return fig


def plot_reorder_quantities(inventory_df: pd.DataFrame) -> go.Figure:
    """Plot recommended reorder quantities by product colored by stock status."""
    labels = [
        f"{pid} — {pname}"
        for pid, pname in zip(inventory_df["Product_ID"], inventory_df["Product_Name"])
    ]
    status_colors = {
        "Critical Stock": "#d62728",
        "Low Stock": "#ff7f0e",
        "Healthy Stock": "#2ca02c",
    }
    bar_colors = [status_colors.get(status, "#1f77b4") for status in inventory_df["Stock_Status"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=inventory_df["Reorder_Quantity"],
                marker_color=bar_colors,
                text=inventory_df["Reorder_Quantity"].map(lambda v: f"{v:,.0f}"),
                textposition="outside",
                customdata=inventory_df["Stock_Status"],
                hovertemplate=(
                    "%{x}<br>Recommended Reorder: %{y:,.1f} units"
                    "<br>Status: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    max_reorder = (
        float(inventory_df["Reorder_Quantity"].max()) if not inventory_df.empty else 10.0
    )
    fig.update_layout(
        title="Recommended Reorder Quantity by Product",
        xaxis_title="Product",
        yaxis_title="Reorder Quantity (Units)",
        yaxis={"range": [0, max(10.0, max_reorder * 1.2)]},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        height=400,
    )
    return fig
