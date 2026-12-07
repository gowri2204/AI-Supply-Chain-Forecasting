"""Unified analytics aggregation and filtering for the Analytics Dashboard.

Reuses validation, forecasting, inventory, and supplier helpers without
duplicating domain calculations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from modules.data_handler import (
    DataValidationError,
    get_product_options,
    prepare_product_daily_series,
    validate_sales_dataframe,
)
from modules.forecasting import (
    ForecastingError,
    ForecastResult,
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
    SupplierError,
    calculate_supplier_metrics,
    get_supplier_options,
    summarize_supplier_performance,
    validate_supplier_dataframe,
)


@dataclass
class AnalyticsSnapshot:
    """Consolidated KPI, demand, inventory, and supplier analytics output."""

    kpis: dict[str, Any]
    filtered_sales_df: pd.DataFrame | None
    filtered_supplier_df: pd.DataFrame | None
    product_demand_df: pd.DataFrame
    forecast_results: dict[str, ForecastResult]
    combined_future_df: pd.DataFrame
    inventory_df: pd.DataFrame
    inventory_summary: dict[str, Any] | None
    stock_alerts: dict[str, pd.DataFrame]
    supplier_metrics_df: pd.DataFrame
    supplier_summary: dict[str, Any] | None
    warnings: list[str] = field(default_factory=list)


def get_available_date_bounds(
    sales_df: pd.DataFrame | None,
    supplier_df: pd.DataFrame | None,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return overall (min_date, max_date) across active sales and supplier datasets."""
    candidates: list[pd.Timestamp] = []

    if sales_df is not None and not sales_df.empty and "Date" in sales_df.columns:
        sales_dates = pd.to_datetime(sales_df["Date"], errors="coerce").dropna()
        if not sales_dates.empty:
            candidates.extend([sales_dates.min().normalize(), sales_dates.max().normalize()])

    if (
        supplier_df is not None
        and not supplier_df.empty
        and "Order_Date" in supplier_df.columns
    ):
        order_dates = pd.to_datetime(supplier_df["Order_Date"], errors="coerce").dropna()
        if not order_dates.empty:
            candidates.extend([order_dates.min().normalize(), order_dates.max().normalize()])

    if not candidates:
        return None
    return min(candidates), max(candidates)


def filter_sales_data(
    sales_df: pd.DataFrame | None,
    product_ids: list[str] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter a validated sales DataFrame by Product_ID list and inclusive Date range."""
    if sales_df is None or sales_df.empty:
        return pd.DataFrame()

    cleaned, _ = validate_sales_dataframe(sales_df)
    filtered = cleaned

    if product_ids is not None:
        filtered = filtered[filtered["Product_ID"].isin(product_ids)]

    if start_date is not None:
        start_ts = pd.Timestamp(start_date).normalize()
        filtered = filtered[filtered["Date"] >= start_ts]

    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize()
        filtered = filtered[filtered["Date"] <= end_ts]

    return filtered.reset_index(drop=True)


def filter_supplier_data(
    supplier_df: pd.DataFrame | None,
    supplier_ids: list[str] | None = None,
    product_ids: list[str] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter a validated supplier DataFrame by supplier, product, and Order_Date range."""
    if supplier_df is None or supplier_df.empty:
        return pd.DataFrame()

    cleaned, _ = validate_supplier_dataframe(supplier_df)
    filtered = cleaned

    if supplier_ids is not None:
        filtered = filtered[filtered["Supplier_ID"].isin(supplier_ids)]

    if product_ids is not None:
        filtered = filtered[filtered["Product_ID"].isin(product_ids)]

    if start_date is not None:
        start_ts = pd.Timestamp(start_date).normalize()
        filtered = filtered[filtered["Order_Date"] >= start_ts]

    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize()
        filtered = filtered[filtered["Order_Date"] <= end_ts]

    return filtered.reset_index(drop=True)


def build_analytics_snapshot(
    sales_df: pd.DataFrame | None = None,
    supplier_df: pd.DataFrame | None = None,
    product_ids: list[str] | None = None,
    supplier_ids: list[str] | None = None,
    filter_supplier_by_product: bool = False,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    safety_stock_pct: float = DEFAULT_SAFETY_STOCK_PCT,
    test_ratio: float = 0.2,
    forecast_days: int = 7,
    n_estimators: int = 100,
    random_state: int = 42,
) -> AnalyticsSnapshot:
    """Compute unified KPIs and analytics tables from active sales and supplier data."""
    warnings: list[str] = []

    kpis: dict[str, Any] = {
        "total_products": None,
        "total_sales_units": None,
        "avg_daily_demand": None,
        "total_forecasted_demand_7d": None,
        "critical_stock_products": None,
        "low_stock_products": None,
        "healthy_stock_products": None,
        "total_recommended_reorder_qty": None,
        "total_suppliers": None,
        "overall_on_time_delivery_rate_pct": None,
        "overall_fulfillment_rate_pct": None,
    }

    # --- 1. Sales, Demand & Inventory Analytics ---
    filtered_sales: pd.DataFrame | None = None
    product_demand_rows: list[dict[str, Any]] = []
    forecast_results: dict[str, ForecastResult] = {}
    future_frames: list[pd.DataFrame] = []
    inventory_df = pd.DataFrame()
    inventory_summary: dict[str, Any] | None = None
    stock_alerts: dict[str, pd.DataFrame] = {
        "critical": pd.DataFrame(),
        "low": pd.DataFrame(),
    }

    if sales_df is not None and not sales_df.empty:
        try:
            filtered_sales = filter_sales_data(
                sales_df=sales_df,
                product_ids=product_ids,
                start_date=start_date,
                end_date=end_date,
            )
        except DataValidationError as exc:
            warnings.append(f"Sales data validation issue: {exc}")
            filtered_sales = pd.DataFrame()

        if not filtered_sales.empty:
            daily_totals = filtered_sales.groupby("Date")["Sales"].sum()
            kpis["total_products"] = int(filtered_sales["Product_ID"].nunique())
            kpis["total_sales_units"] = round(float(filtered_sales["Sales"].sum()), 2)
            kpis["avg_daily_demand"] = round(float(daily_totals.mean()), 2)

            for pid, pname in get_product_options(filtered_sales):
                product_series = prepare_product_daily_series(filtered_sales, pid)
                hist_avg_daily = round(float(product_series["Sales"].mean()), 2)
                total_sales_prod = round(float(product_series["Sales"].sum()), 2)
                forecast_daily: float | None = None
                forecast_7d_total: float | None = None

                try:
                    result = train_and_forecast_random_forest(
                        product_df=product_series,
                        test_ratio=test_ratio,
                        forecast_days=forecast_days,
                        n_estimators=n_estimators,
                        random_state=random_state,
                    )
                except ForecastingError as exc:
                    warnings.append(f"Demand forecast skipped for {pid} ({pname}): {exc}")
                else:
                    forecast_results[pid] = result
                    forecast_7d_total = round(float(result.future_df["Predicted_Demand"].sum()), 2)
                    forecast_daily = round(float(result.future_df["Predicted_Demand"].mean()), 2)
                    future_copy = result.future_df.copy()
                    future_copy["Product_ID"] = pid
                    future_copy["Product_Name"] = pname
                    future_frames.append(future_copy)

                product_demand_rows.append(
                    {
                        "Product_ID": pid,
                        "Product_Name": pname,
                        "Total_Sales": total_sales_prod,
                        "Avg_Daily_Sales": hist_avg_daily,
                        "Forecast_Daily_Demand": forecast_daily,
                        "Forecast_7D_Total": forecast_7d_total,
                    }
                )

            if future_frames:
                total_7d = sum(float(df["Predicted_Demand"].sum()) for df in future_frames)
                kpis["total_forecasted_demand_7d"] = round(total_7d, 2)

            try:
                inventory_df, inv_warnings = generate_inventory_report(
                    df=filtered_sales,
                    safety_stock_pct=safety_stock_pct,
                    test_ratio=test_ratio,
                    forecast_days=forecast_days,
                    n_estimators=n_estimators,
                    random_state=random_state,
                )
            except InventoryError as exc:
                warnings.append(f"Inventory analytics unavailable for current selection: {exc}")
            else:
                for msg in inv_warnings:
                    if msg not in warnings:
                        warnings.append(msg)
                inventory_summary = summarize_inventory(inventory_df)
                stock_alerts = get_stock_alerts(inventory_df)
                kpis["critical_stock_products"] = inventory_summary["critical_count"]
                kpis["low_stock_products"] = inventory_summary["low_count"]
                kpis["healthy_stock_products"] = inventory_summary["healthy_count"]
                kpis["total_recommended_reorder_qty"] = inventory_summary[
                    "total_reorder_quantity"
                ]

    product_demand_df = pd.DataFrame(product_demand_rows)
    combined_future_df = (
        pd.concat(future_frames, ignore_index=True) if future_frames else pd.DataFrame()
    )

    # --- 2. Supplier Analytics ---
    filtered_supplier: pd.DataFrame | None = None
    supplier_metrics_df = pd.DataFrame()
    supplier_summary: dict[str, Any] | None = None

    if supplier_df is not None and not supplier_df.empty:
        try:
            filtered_supplier = filter_supplier_data(
                supplier_df=supplier_df,
                supplier_ids=supplier_ids,
                product_ids=product_ids if filter_supplier_by_product else None,
                start_date=start_date,
                end_date=end_date,
            )
        except SupplierError as exc:
            warnings.append(f"Supplier data validation issue: {exc}")
            filtered_supplier = pd.DataFrame()

        if not filtered_supplier.empty:
            supplier_summary = summarize_supplier_performance(filtered_supplier)
            supplier_metrics_df = calculate_supplier_metrics(filtered_supplier)
            kpis["total_suppliers"] = supplier_summary["total_suppliers"]
            kpis["overall_on_time_delivery_rate_pct"] = supplier_summary[
                "overall_on_time_rate_pct"
            ]
            kpis["overall_fulfillment_rate_pct"] = supplier_summary[
                "overall_fulfillment_rate_pct"
            ]

    return AnalyticsSnapshot(
        kpis=kpis,
        filtered_sales_df=filtered_sales,
        filtered_supplier_df=filtered_supplier,
        product_demand_df=product_demand_df,
        forecast_results=forecast_results,
        combined_future_df=combined_future_df,
        inventory_df=inventory_df,
        inventory_summary=inventory_summary,
        stock_alerts=stock_alerts,
        supplier_metrics_df=supplier_metrics_df,
        supplier_summary=supplier_summary,
        warnings=warnings,
    )


def get_analytics_filter_options(
    sales_df: pd.DataFrame | None,
    supplier_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Return available Product options, Supplier options, and Date bounds."""
    product_options: list[tuple[str, str]] = []
    supplier_options: list[tuple[str, str]] = []

    if sales_df is not None and not sales_df.empty:
        try:
            cleaned_sales, _ = validate_sales_dataframe(sales_df)
            product_options = get_product_options(cleaned_sales)
        except DataValidationError:
            product_options = []

    if supplier_df is not None and not supplier_df.empty:
        try:
            cleaned_supplier, _ = validate_supplier_dataframe(supplier_df)
            supplier_options = get_supplier_options(cleaned_supplier)
        except SupplierError:
            supplier_options = []

    date_bounds = get_available_date_bounds(sales_df, supplier_df)
    return {
        "product_options": product_options,
        "supplier_options": supplier_options,
        "date_bounds": date_bounds,
    }
