"""Supplier delivery data generation, validation, and performance analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUPPLIER_REQUIRED_COLUMNS: list[str] = [
    "Supplier_ID",
    "Supplier_Name",
    "Product_ID",
    "Order_Date",
    "Expected_Delivery_Date",
    "Actual_Delivery_Date",
    "Order_Quantity",
    "Delivered_Quantity",
]

SAMPLE_SUPPLIER_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample_supplier_data.csv"
)


class SupplierError(ValueError):
    """Raised when supplier dataset validation or performance calculations fail."""


def generate_sample_supplier_data(
    orders_per_supplier: int = 10,
    seed: int = 42,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate a synthetic demo supplier delivery dataset for testing.

    Note: All values produced by this function are synthetic demo data created
    for demonstrating and testing supplier performance analysis.
    """
    if orders_per_supplier < 1:
        raise ValueError("orders_per_supplier must be at least 1.")

    rng = np.random.default_rng(seed)
    resolved_end = (
        pd.Timestamp(end_date).normalize()
        if end_date is not None
        else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    )

    suppliers = [
        {
            "Supplier_ID": "SUP001",
            "Supplier_Name": "Apex Precision Components",
            "expected_lead_days": (3, 5),
            "delay_prob": 0.10,
            "delay_range": (1, 2),
            "fulfillment_range": (0.97, 1.00),
            "products": ["P001", "P003"],
        },
        {
            "Supplier_ID": "SUP002",
            "Supplier_Name": "Metro Circuitry Ltd.",
            "expected_lead_days": (5, 7),
            "delay_prob": 0.25,
            "delay_range": (1, 3),
            "fulfillment_range": (0.92, 1.00),
            "products": ["P001", "P002"],
        },
        {
            "Supplier_ID": "SUP003",
            "Supplier_Name": "Pacific Logistics Supply",
            "expected_lead_days": (4, 6),
            "delay_prob": 0.40,
            "delay_range": (1, 4),
            "fulfillment_range": (0.86, 0.98),
            "products": ["P002", "P003"],
        },
        {
            "Supplier_ID": "SUP004",
            "Supplier_Name": "Continental Hardware Co.",
            "expected_lead_days": (6, 8),
            "delay_prob": 0.60,
            "delay_range": (2, 6),
            "fulfillment_range": (0.78, 0.95),
            "products": ["P001", "P002", "P003"],
        },
        {
            "Supplier_ID": "SUP005",
            "Supplier_Name": "Summit Electronics Group",
            "expected_lead_days": (4, 6),
            "delay_prob": 0.20,
            "delay_range": (1, 3),
            "fulfillment_range": (0.95, 1.00),
            "products": ["P001", "P002"],
        },
        {
            "Supplier_ID": "SUP006",
            "Supplier_Name": "Vanguard Industrial Parts",
            "expected_lead_days": (5, 8),
            "delay_prob": 0.70,
            "delay_range": (2, 7),
            "fulfillment_range": (0.74, 0.92),
            "products": ["P002", "P003"],
        },
    ]

    rows: list[dict[str, Any]] = []
    span_days = max(60, orders_per_supplier * 8)

    for supplier in suppliers:
        # Spread orders across the historical window while ensuring deliveries finish by resolved_end
        offsets = sorted(
            rng.choice(np.arange(15, span_days + 15), size=orders_per_supplier, replace=False),
            reverse=True,
        )
        for idx, offset in enumerate(offsets):
            order_date = resolved_end - pd.Timedelta(days=int(offset))
            expected_lead = int(
                rng.integers(supplier["expected_lead_days"][0], supplier["expected_lead_days"][1] + 1)
            )
            expected_date = order_date + pd.Timedelta(days=expected_lead)

            if float(rng.random()) < supplier["delay_prob"]:
                delay_days = int(
                    rng.integers(supplier["delay_range"][0], supplier["delay_range"][1] + 1)
                )
            else:
                # Either early by 1 day (if lead > 1) or exactly on expected date
                delay_days = int(rng.choice([-1, 0])) if expected_lead > 1 else 0

            actual_date = max(order_date, expected_date + pd.Timedelta(days=delay_days))
            if actual_date > resolved_end:
                actual_date = resolved_end

            order_qty = int(rng.integers(60, 221))
            # On-time orders typically have higher fulfillment than delayed orders
            if actual_date <= expected_date:
                ratio = float(rng.uniform(max(0.92, supplier["fulfillment_range"][0]), 1.0))
            else:
                ratio = float(
                    rng.uniform(supplier["fulfillment_range"][0], supplier["fulfillment_range"][1])
                )
            delivered_qty = int(min(order_qty, max(0, round(order_qty * ratio))))

            product_list = supplier["products"]
            product_id = product_list[idx % len(product_list)]

            rows.append(
                {
                    "Supplier_ID": supplier["Supplier_ID"],
                    "Supplier_Name": supplier["Supplier_Name"],
                    "Product_ID": product_id,
                    "Order_Date": order_date,
                    "Expected_Delivery_Date": expected_date,
                    "Actual_Delivery_Date": actual_date,
                    "Order_Quantity": order_qty,
                    "Delivered_Quantity": delivered_qty,
                }
            )

    df = pd.DataFrame(rows, columns=SUPPLIER_REQUIRED_COLUMNS)
    return df.sort_values(["Order_Date", "Supplier_ID", "Product_ID"]).reset_index(drop=True)


def save_sample_supplier_data(path: Path = SAMPLE_SUPPLIER_DATA_PATH) -> Path:
    """Create and persist the synthetic demo supplier delivery dataset CSV on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_supplier_data()
    export_df = df.copy()
    for date_col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
        export_df[date_col] = export_df[date_col].dt.strftime("%Y-%m-%d")
    export_df.to_csv(path, index=False)
    return path


def load_sample_supplier_data(path: Path = SAMPLE_SUPPLIER_DATA_PATH) -> pd.DataFrame:
    """Load the synthetic demo supplier delivery dataset from disk, generating if missing."""
    if not path.exists():
        save_sample_supplier_data(path)
    df, _ = load_and_validate_supplier_csv(path)
    return df


def supplier_dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a supplier DataFrame to UTF-8 CSV bytes for download."""
    export_df = df.copy()
    for date_col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
        if date_col in export_df.columns and pd.api.types.is_datetime64_any_dtype(export_df[date_col]):
            export_df[date_col] = export_df[date_col].dt.strftime("%Y-%m-%d")
    return export_df.to_csv(index=False).encode("utf-8")


def validate_supplier_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean a supplier delivery DataFrame against the required schema.

    Returns:
        Tuple of (cleaned_df, warning_messages).

    Raises:
        SupplierError: If required columns, data types, date ordering, or quantities fail.
    """
    if df is None or df.empty:
        raise SupplierError(
            "The supplier dataset is empty. Please provide at least one order row."
        )

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    missing_cols = [col for col in SUPPLIER_REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise SupplierError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(SUPPLIER_REQUIRED_COLUMNS)}."
        )

    warnings: list[str] = []

    # Validate text identifier columns
    for text_col in ("Supplier_ID", "Supplier_Name", "Product_ID"):
        missing_text = cleaned[text_col].isna() | (cleaned[text_col].astype(str).str.strip() == "")
        if missing_text.any():
            raise SupplierError(
                f"Found {int(missing_text.sum())} row(s) with missing '{text_col}' values."
            )
        cleaned[text_col] = cleaned[text_col].astype(str).str.strip()

    # Validate date columns
    for date_col in ("Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date"):
        parsed_dates = pd.to_datetime(cleaned[date_col], errors="coerce")
        invalid_count = int(parsed_dates.isna().sum())
        if invalid_count > 0:
            raise SupplierError(
                f"Found {invalid_count} row(s) with invalid or missing '{date_col}' values. "
                "Please use a valid date format such as YYYY-MM-DD."
            )
        cleaned[date_col] = parsed_dates.dt.normalize()

    # Validate chronological consistency relative to Order_Date
    bad_expected = cleaned["Expected_Delivery_Date"] < cleaned["Order_Date"]
    if bad_expected.any():
        raise SupplierError(
            f"Found {int(bad_expected.sum())} row(s) where 'Expected_Delivery_Date' "
            "is earlier than 'Order_Date'."
        )

    bad_actual = cleaned["Actual_Delivery_Date"] < cleaned["Order_Date"]
    if bad_actual.any():
        raise SupplierError(
            f"Found {int(bad_actual.sum())} row(s) where 'Actual_Delivery_Date' "
            "is earlier than 'Order_Date'."
        )

    # Validate numeric quantity columns
    for num_col in ("Order_Quantity", "Delivered_Quantity"):
        numeric_vals = pd.to_numeric(cleaned[num_col], errors="coerce")
        invalid_num = numeric_vals.isna() | ~np.isfinite(numeric_vals)
        if invalid_num.any():
            raise SupplierError(
                f"Column '{num_col}' contains {int(invalid_num.sum())} non-numeric or missing value(s)."
            )
        cleaned[num_col] = numeric_vals.astype(float)

    if (cleaned["Order_Quantity"] <= 0).any():
        non_pos = int((cleaned["Order_Quantity"] <= 0).sum())
        raise SupplierError(
            f"Column 'Order_Quantity' contains {non_pos} value(s) <= 0. Order quantities must be greater than 0."
        )

    if (cleaned["Delivered_Quantity"] < 0).any():
        neg = int((cleaned["Delivered_Quantity"] < 0).sum())
        raise SupplierError(
            f"Column 'Delivered_Quantity' contains {neg} negative value(s). Values must be 0 or greater."
        )

    over_delivered = cleaned["Delivered_Quantity"] > cleaned["Order_Quantity"]
    if over_delivered.any():
        warnings.append(
            f"Detected {int(over_delivered.sum())} row(s) where Delivered_Quantity exceeds Order_Quantity."
        )

    # Check if any Supplier_ID maps to multiple Supplier_Name values
    name_counts = cleaned.groupby("Supplier_ID")["Supplier_Name"].nunique()
    inconsistent_ids = name_counts[name_counts > 1].index.tolist()
    if inconsistent_ids:
        warnings.append(
            f"Supplier_ID(s) {', '.join(inconsistent_ids)} have multiple Supplier_Name values; "
            "the first name encountered will be used in summary tables."
        )

    cleaned = cleaned.sort_values(["Order_Date", "Supplier_ID", "Product_ID"]).reset_index(drop=True)
    return cleaned, warnings


def load_and_validate_supplier_csv(file_source: Any) -> tuple[pd.DataFrame, list[str]]:
    """Read a supplier CSV file path or uploaded buffer and validate its contents."""
    try:
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError as exc:
        raise SupplierError("The uploaded supplier CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise SupplierError(
            f"Could not parse the supplier CSV file. Please verify it is a valid CSV ({exc})."
        ) from exc
    except UnicodeDecodeError as exc:
        raise SupplierError(
            "Unable to decode the supplier CSV file. Please save the file using UTF-8 encoding."
        ) from exc
    except Exception as exc:
        raise SupplierError(f"Failed to read supplier CSV file: {exc}") from exc

    return validate_supplier_dataframe(raw_df)


def enrich_supplier_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Validate supplier orders and add per-order delivery, delay, and fulfillment metrics.

    An order is on time when Actual_Delivery_Date <= Expected_Delivery_Date.
    """
    cleaned, _ = validate_supplier_dataframe(df)
    enriched = cleaned.copy()

    enriched["Expected_Lead_Time_Days"] = (
        enriched["Expected_Delivery_Date"] - enriched["Order_Date"]
    ).dt.days.astype(int)
    enriched["Delivery_Time_Days"] = (
        enriched["Actual_Delivery_Date"] - enriched["Order_Date"]
    ).dt.days.astype(int)
    enriched["Delay_Days"] = (
        (enriched["Actual_Delivery_Date"] - enriched["Expected_Delivery_Date"])
        .dt.days.clip(lower=0)
        .astype(int)
    )
    enriched["Is_On_Time"] = enriched["Actual_Delivery_Date"] <= enriched["Expected_Delivery_Date"]
    enriched["Delivery_Status"] = np.where(enriched["Is_On_Time"], "On Time", "Delayed")
    enriched["Fulfillment_Rate_Pct"] = (
        (enriched["Delivered_Quantity"] / enriched["Order_Quantity"]) * 100.0
    ).round(2)

    return enriched


def calculate_supplier_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute supplier-wise delivery performance metrics from supplier order records.

    Metrics per supplier:
    - Total_Orders: Number of orders placed with the supplier.
    - On_Time_Orders: Orders where Actual_Delivery_Date <= Expected_Delivery_Date.
    - Delayed_Orders: Orders where Actual_Delivery_Date > Expected_Delivery_Date.
    - On_Time_Delivery_Rate_Pct: (On_Time_Orders / Total_Orders) * 100.
    - Avg_Delivery_Time_Days: Mean (Actual_Delivery_Date - Order_Date) in days.
    - Avg_Delay_Days: Mean delay in days across delayed orders (0.0 if none delayed).
    - Total_Order_Quantity: Sum of Order_Quantity.
    - Total_Delivered_Quantity: Sum of Delivered_Quantity.
    - Fulfillment_Rate_Pct: (Total_Delivered_Quantity / Total_Order_Quantity) * 100.
    """
    enriched = enrich_supplier_orders(df)

    rows: list[dict[str, Any]] = []
    for supplier_id, group in enriched.groupby("Supplier_ID", sort=True):
        total_orders = int(len(group))
        on_time_orders = int(group["Is_On_Time"].sum())
        delayed_orders = total_orders - on_time_orders
        on_time_rate = round((on_time_orders / total_orders) * 100.0, 2)
        avg_delivery_time = round(float(group["Delivery_Time_Days"].mean()), 2)

        delayed_slice = group[~group["Is_On_Time"]]
        avg_delay_days = (
            round(float(delayed_slice["Delay_Days"].mean()), 2)
            if not delayed_slice.empty
            else 0.0
        )

        total_ordered = float(group["Order_Quantity"].sum())
        total_delivered = float(group["Delivered_Quantity"].sum())
        fulfillment_rate = round((total_delivered / total_ordered) * 100.0, 2)

        rows.append(
            {
                "Supplier_ID": str(supplier_id),
                "Supplier_Name": str(group["Supplier_Name"].iloc[0]),
                "Total_Orders": total_orders,
                "On_Time_Orders": on_time_orders,
                "Delayed_Orders": delayed_orders,
                "On_Time_Delivery_Rate_Pct": on_time_rate,
                "Avg_Delivery_Time_Days": avg_delivery_time,
                "Avg_Delay_Days": avg_delay_days,
                "Total_Order_Quantity": round(total_ordered, 2),
                "Total_Delivered_Quantity": round(total_delivered, 2),
                "Fulfillment_Rate_Pct": fulfillment_rate,
            }
        )

    metrics_df = pd.DataFrame(rows)
    return metrics_df.sort_values(
        by=["On_Time_Delivery_Rate_Pct", "Fulfillment_Rate_Pct", "Supplier_ID"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def summarize_supplier_performance(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall supply-base performance KPIs across all orders."""
    enriched = enrich_supplier_orders(df)

    total_suppliers = int(enriched["Supplier_ID"].nunique())
    total_orders = int(len(enriched))
    on_time_orders = int(enriched["Is_On_Time"].sum())
    delayed_orders = total_orders - on_time_orders
    overall_on_time_rate = round((on_time_orders / total_orders) * 100.0, 2)

    avg_delivery_time = round(float(enriched["Delivery_Time_Days"].mean()), 2)
    delayed_slice = enriched[~enriched["Is_On_Time"]]
    avg_delay_days = (
        round(float(delayed_slice["Delay_Days"].mean()), 2)
        if not delayed_slice.empty
        else 0.0
    )

    total_ordered = float(enriched["Order_Quantity"].sum())
    total_delivered = float(enriched["Delivered_Quantity"].sum())
    overall_fulfillment_rate = round((total_delivered / total_ordered) * 100.0, 2)

    return {
        "total_suppliers": total_suppliers,
        "total_orders": total_orders,
        "on_time_orders": on_time_orders,
        "delayed_orders": delayed_orders,
        "overall_on_time_rate_pct": overall_on_time_rate,
        "overall_fulfillment_rate_pct": overall_fulfillment_rate,
        "avg_delivery_time_days": avg_delivery_time,
        "avg_delay_days": avg_delay_days,
        "total_order_quantity": round(total_ordered, 2),
        "total_delivered_quantity": round(total_delivered, 2),
    }


def get_supplier_options(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return sorted unique (Supplier_ID, Supplier_Name) pairs from the dataset."""
    cleaned, _ = validate_supplier_dataframe(df)
    unique_suppliers = (
        cleaned[["Supplier_ID", "Supplier_Name"]]
        .drop_duplicates(subset=["Supplier_ID"])
        .sort_values("Supplier_ID")
    )
    return list(zip(unique_suppliers["Supplier_ID"], unique_suppliers["Supplier_Name"]))


def get_supplier_detail(
    df: pd.DataFrame,
    supplier_id: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return performance summary metrics and enriched order history for one supplier."""
    enriched = enrich_supplier_orders(df)
    supplier_orders = enriched[enriched["Supplier_ID"] == supplier_id].reset_index(drop=True)
    if supplier_orders.empty:
        raise SupplierError(f"No order records found for Supplier_ID '{supplier_id}'.")

    supplier_metrics = calculate_supplier_metrics(supplier_orders).iloc[0].to_dict()
    return supplier_metrics, supplier_orders
