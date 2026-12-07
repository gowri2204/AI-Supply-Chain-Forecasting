"""Inventory shortage detection, safety stock, and reorder recommendation logic."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from modules.data_handler import (
    REQUIRED_COLUMNS,
    DataValidationError,
    get_product_options,
    prepare_product_daily_series,
    validate_sales_dataframe,
)
from modules.forecasting import ForecastingError, train_and_forecast_random_forest

CRITICAL_STOCK = "Critical Stock"
LOW_STOCK = "Low Stock"
HEALTHY_STOCK = "Healthy Stock"

DEFAULT_SAFETY_STOCK_PCT = 20.0
MAX_SAFETY_STOCK_PCT = 200.0

_STATUS_PRIORITY = {
    CRITICAL_STOCK: 0,
    LOW_STOCK: 1,
    HEALTHY_STOCK: 2,
}


class InventoryError(ValueError):
    """Raised when inventory validation or reorder calculations fail."""


def _validate_non_negative_number(value: Any, field_name: str) -> float:
    """Validate that a value is a finite, non-negative real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InventoryError(f"{field_name} must be a numeric value.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise InventoryError(f"{field_name} must be a finite number.")
    if numeric < 0.0:
        raise InventoryError(f"{field_name} must be 0 or greater.")
    return numeric


def validate_safety_stock_pct(safety_stock_pct: Any) -> float:
    """Validate that the safety-stock percentage is between 0 and 200."""
    pct = _validate_non_negative_number(safety_stock_pct, "safety_stock_pct")
    if pct > MAX_SAFETY_STOCK_PCT:
        raise InventoryError(
            f"safety_stock_pct must be between 0 and {MAX_SAFETY_STOCK_PCT:.0f}%."
        )
    return pct


def calculate_safety_stock(lead_time_demand: float, safety_stock_pct: float) -> float:
    """Calculate safety stock as a percentage of estimated lead-time demand."""
    demand = _validate_non_negative_number(lead_time_demand, "lead_time_demand")
    pct = validate_safety_stock_pct(safety_stock_pct)
    return float(demand * (pct / 100.0))


def calculate_reorder_quantity(
    current_stock: float,
    lead_time_demand: float,
    safety_stock: float,
) -> float:
    """Compute recommended reorder quantity: max(0, Lead Time Demand + Safety Stock - Current Stock)."""
    stock = _validate_non_negative_number(current_stock, "current_stock")
    demand = _validate_non_negative_number(lead_time_demand, "lead_time_demand")
    safety = _validate_non_negative_number(safety_stock, "safety_stock")
    return float(max(0.0, demand + safety - stock))


def classify_stock_status(
    current_stock: float,
    lead_time_demand: float,
    safety_stock: float,
) -> str:
    """Classify inventory status into Critical Stock, Low Stock, or Healthy Stock."""
    stock = _validate_non_negative_number(current_stock, "current_stock")
    demand = _validate_non_negative_number(lead_time_demand, "lead_time_demand")
    safety = _validate_non_negative_number(safety_stock, "safety_stock")

    if stock < demand:
        return CRITICAL_STOCK
    if stock < demand + safety:
        return LOW_STOCK
    return HEALTHY_STOCK


def analyze_product_inventory(
    product_df: pd.DataFrame,
    safety_stock_pct: float = DEFAULT_SAFETY_STOCK_PCT,
    test_ratio: float = 0.2,
    forecast_days: int = 7,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run demand forecasting and inventory calculations for a single product."""
    if product_df is None or product_df.empty:
        raise InventoryError("No product records provided for inventory analysis.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in product_df.columns]
    if missing_cols:
        raise InventoryError(
            f"Missing required column(s) for inventory analysis: {', '.join(missing_cols)}."
        )

    pct = validate_safety_stock_pct(safety_stock_pct)
    ordered = product_df.sort_values("Date").reset_index(drop=True)

    current_stock = _validate_non_negative_number(
        float(ordered["Current_Stock"].iloc[-1]),
        "Current_Stock",
    )
    lead_time = _validate_non_negative_number(
        float(ordered["Lead_Time"].iloc[-1]),
        "Lead_Time",
    )

    try:
        forecast_result = train_and_forecast_random_forest(
            product_df=ordered,
            test_ratio=test_ratio,
            forecast_days=forecast_days,
            n_estimators=n_estimators,
            random_state=random_state,
        )
    except ForecastingError as exc:
        product_id = str(ordered["Product_ID"].iloc[0])
        raise InventoryError(
            f"Forecasting failed for product '{product_id}': {exc}"
        ) from exc

    estimated_daily_demand = float(forecast_result.future_df["Predicted_Demand"].mean())
    lead_time_demand = float(estimated_daily_demand * lead_time)
    safety_stock = calculate_safety_stock(lead_time_demand, pct)
    reorder_point = float(lead_time_demand + safety_stock)
    reorder_quantity = calculate_reorder_quantity(
        current_stock=current_stock,
        lead_time_demand=lead_time_demand,
        safety_stock=safety_stock,
    )
    stock_status = classify_stock_status(
        current_stock=current_stock,
        lead_time_demand=lead_time_demand,
        safety_stock=safety_stock,
    )

    return {
        "Product_ID": forecast_result.product_id,
        "Product_Name": forecast_result.product_name,
        "Current_Stock": round(current_stock, 2),
        "Estimated_Daily_Demand": round(estimated_daily_demand, 2),
        "Lead_Time_Days": round(lead_time, 2),
        "Lead_Time_Demand": round(lead_time_demand, 2),
        "Safety_Stock": round(safety_stock, 2),
        "Reorder_Point": round(reorder_point, 2),
        "Reorder_Quantity": round(reorder_quantity, 2),
        "Stock_Status": stock_status,
        "Forecast_MAE": round(forecast_result.mae, 2),
        "Forecast_RMSE": round(forecast_result.rmse, 2),
    }


def generate_inventory_report(
    df: pd.DataFrame,
    safety_stock_pct: float = DEFAULT_SAFETY_STOCK_PCT,
    test_ratio: float = 0.2,
    forecast_days: int = 7,
    n_estimators: int = 100,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """Evaluate stock status and reorder recommendations for every product in a dataset."""
    pct = validate_safety_stock_pct(safety_stock_pct)

    try:
        cleaned_df, validation_warnings = validate_sales_dataframe(df)
    except DataValidationError as exc:
        raise InventoryError(str(exc)) from exc

    product_options = get_product_options(cleaned_df)
    if not product_options:
        raise InventoryError("No products were found in the dataset.")

    rows: list[dict[str, Any]] = []
    warnings: list[str] = list(validation_warnings)

    for product_id, product_name in product_options:
        try:
            product_series = prepare_product_daily_series(cleaned_df, product_id)
            row = analyze_product_inventory(
                product_df=product_series,
                safety_stock_pct=pct,
                test_ratio=test_ratio,
                forecast_days=forecast_days,
                n_estimators=n_estimators,
                random_state=random_state,
            )
            rows.append(row)
        except (DataValidationError, InventoryError) as exc:
            warnings.append(f"Skipped {product_id} ({product_name}): {exc}")

    if not rows:
        details = " ".join(warnings) if warnings else "No valid product series available."
        raise InventoryError(
            f"Unable to generate inventory recommendations for any product. {details}"
        )

    inventory_df = pd.DataFrame(rows)
    inventory_df["_priority"] = inventory_df["Stock_Status"].map(_STATUS_PRIORITY).fillna(99)
    inventory_df = (
        inventory_df.sort_values(
            by=["_priority", "Reorder_Quantity", "Product_ID"],
            ascending=[True, False, True],
        )
        .drop(columns=["_priority"])
        .reset_index(drop=True)
    )
    return inventory_df, warnings


def summarize_inventory(inventory_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary KPIs from an inventory recommendation DataFrame."""
    if inventory_df is None or inventory_df.empty:
        raise InventoryError("Inventory report is empty.")

    required = {"Stock_Status", "Current_Stock", "Lead_Time_Demand", "Reorder_Quantity"}
    missing = [col for col in sorted(required) if col not in inventory_df.columns]
    if missing:
        raise InventoryError(
            f"Inventory report is missing required column(s): {', '.join(missing)}."
        )

    status_counts = inventory_df["Stock_Status"].value_counts()
    return {
        "total_products": int(len(inventory_df)),
        "critical_count": int(status_counts.get(CRITICAL_STOCK, 0)),
        "low_count": int(status_counts.get(LOW_STOCK, 0)),
        "healthy_count": int(status_counts.get(HEALTHY_STOCK, 0)),
        "products_needing_reorder": int((inventory_df["Reorder_Quantity"] > 0).sum()),
        "total_current_stock": round(float(inventory_df["Current_Stock"].sum()), 2),
        "total_lead_time_demand": round(float(inventory_df["Lead_Time_Demand"].sum()), 2),
        "total_reorder_quantity": round(float(inventory_df["Reorder_Quantity"].sum()), 2),
    }


def get_stock_alerts(inventory_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return filtered DataFrames for Critical Stock and Low Stock products."""
    if inventory_df is None or inventory_df.empty:
        raise InventoryError("Inventory report is empty.")
    if "Stock_Status" not in inventory_df.columns:
        raise InventoryError("Inventory report is missing the 'Stock_Status' column.")

    critical_df = inventory_df[inventory_df["Stock_Status"] == CRITICAL_STOCK].reset_index(
        drop=True
    )
    low_df = inventory_df[inventory_df["Stock_Status"] == LOW_STOCK].reset_index(drop=True)
    return {"critical": critical_df, "low": low_df}
