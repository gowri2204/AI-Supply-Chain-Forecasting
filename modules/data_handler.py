"""Data loading, synthetic demo generation, and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Date",
    "Product_ID",
    "Product_Name",
    "Sales",
    "Current_Stock",
    "Lead_Time",
]

SAMPLE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sales_data.csv"


class DataValidationError(ValueError):
    """Raised when an uploaded or loaded sales dataset fails validation."""


def generate_sample_sales_data(
    num_days: int = 120,
    seed: int = 42,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate a synthetic demo historical sales dataset for testing.

    Note: All values produced by this function are synthetic demo data.
    """
    if num_days < 14:
        raise ValueError("num_days must be at least 14 to generate meaningful demo data.")

    rng = np.random.default_rng(seed)
    resolved_end = (
        pd.Timestamp(end_date).normalize()
        if end_date is not None
        else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    )
    dates = pd.date_range(end=resolved_end, periods=num_days, freq="D")

    products = [
        {
            "Product_ID": "P001",
            "Product_Name": "Wireless Mouse",
            "base_sales": 42,
            "trend": 0.08,
            "weekday_boost": {0: 4, 1: 6, 2: 5, 3: 4, 4: 8, 5: -6, 6: -8},
            "lead_time": 4,
            "stock_base": 180,
        },
        {
            "Product_ID": "P002",
            "Product_Name": "USB-C Docking Hub",
            "base_sales": 25,
            "trend": 0.05,
            "weekday_boost": {0: 2, 1: 3, 2: 4, 3: 3, 4: 5, 5: -4, 6: -5},
            "lead_time": 7,
            "stock_base": 110,
        },
        {
            "Product_ID": "P003",
            "Product_Name": "Mechanical Keyboard",
            "base_sales": 30,
            "trend": 0.06,
            "weekday_boost": {0: -2, 1: 1, 2: 2, 3: 3, 4: 6, 5: 7, 6: 4},
            "lead_time": 5,
            "stock_base": 140,
        },
    ]

    rows: list[dict[str, Any]] = []
    for product in products:
        stock = product["stock_base"]
        for idx, current_date in enumerate(dates):
            seasonal_wave = 5.0 * np.sin(2.0 * np.pi * current_date.day_of_year / 30.0)
            weekday_effect = product["weekday_boost"][int(current_date.day_of_week)]
            noise = rng.normal(loc=0.0, scale=3.0)

            daily_sales = int(
                max(
                    1,
                    round(
                        product["base_sales"]
                        + product["trend"] * idx
                        + weekday_effect
                        + seasonal_wave
                        + noise
                    ),
                )
            )

            # Simulate simple stock depletion and periodic replenishment
            stock = stock - daily_sales
            if stock < product["stock_base"] * 0.35:
                stock += int(product["stock_base"] * 0.85)
            stock = max(0, int(stock))

            rows.append(
                {
                    "Date": current_date,
                    "Product_ID": product["Product_ID"],
                    "Product_Name": product["Product_Name"],
                    "Sales": daily_sales,
                    "Current_Stock": stock,
                    "Lead_Time": int(product["lead_time"]),
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values(["Product_ID", "Date"]).reset_index(drop=True)


def save_sample_sales_data(path: Path = SAMPLE_DATA_PATH) -> Path:
    """Create and persist the synthetic demo dataset CSV on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_sales_data()
    export_df = df.copy()
    export_df["Date"] = export_df["Date"].dt.strftime("%Y-%m-%d")
    export_df.to_csv(path, index=False)
    return path


def load_sample_sales_data(path: Path = SAMPLE_DATA_PATH) -> pd.DataFrame:
    """Load the synthetic demo dataset from disk, generating it if missing."""
    if not path.exists():
        save_sample_sales_data(path)
    df, _ = load_and_validate_csv(path)
    return df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a validated sales DataFrame to UTF-8 CSV bytes for download."""
    export_df = df.copy()
    if "Date" in export_df.columns and pd.api.types.is_datetime64_any_dtype(export_df["Date"]):
        export_df["Date"] = export_df["Date"].dt.strftime("%Y-%m-%d")
    return export_df.to_csv(index=False).encode("utf-8")


def validate_sales_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean a sales DataFrame against the required schema.

    Returns:
        Tuple of (cleaned_df, warning_messages).

    Raises:
        DataValidationError: If required columns, data types, or value constraints fail.
    """
    if df is None or df.empty:
        raise DataValidationError("The dataset is empty. Please provide at least one row of data.")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    warnings: list[str] = []

    # Validate Date column
    parsed_dates = pd.to_datetime(cleaned["Date"], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count > 0:
        raise DataValidationError(
            f"Found {invalid_date_count} row(s) with invalid or missing 'Date' values. "
            "Please use a valid date format such as YYYY-MM-DD."
        )
    cleaned["Date"] = parsed_dates.dt.normalize()

    # Validate Product_ID and Product_Name
    for text_col in ("Product_ID", "Product_Name"):
        missing_text = cleaned[text_col].isna() | (cleaned[text_col].astype(str).str.strip() == "")
        if missing_text.any():
            raise DataValidationError(
                f"Found {int(missing_text.sum())} row(s) with missing '{text_col}' values."
            )
        cleaned[text_col] = cleaned[text_col].astype(str).str.strip()

    # Validate numeric columns
    for num_col in ("Sales", "Current_Stock", "Lead_Time"):
        numeric_vals = pd.to_numeric(cleaned[num_col], errors="coerce")
        invalid_num_count = int(numeric_vals.isna().sum())
        if invalid_num_count > 0:
            raise DataValidationError(
                f"Column '{num_col}' contains {invalid_num_count} non-numeric or missing value(s)."
            )
        if (numeric_vals < 0).any():
            neg_count = int((numeric_vals < 0).sum())
            raise DataValidationError(
                f"Column '{num_col}' contains {neg_count} negative value(s). Values must be 0 or greater."
            )
        cleaned[num_col] = numeric_vals

    # Sort chronologically within each product
    cleaned = cleaned.sort_values(["Product_ID", "Date"]).reset_index(drop=True)

    # Check if any product has duplicate date rows
    dup_count = int(cleaned.duplicated(subset=["Product_ID", "Date"]).sum())
    if dup_count > 0:
        warnings.append(
            f"Detected {dup_count} duplicate Date + Product_ID row(s). "
            "Daily sales will be summed automatically per product during forecasting."
        )

    return cleaned, warnings


def load_and_validate_csv(file_source: Any) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV file path or uploaded file-like buffer and validate its contents."""
    try:
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(
            f"Could not parse the CSV file. Please verify it is a valid comma-separated file ({exc})."
        ) from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            "Unable to decode the CSV file. Please save the file using UTF-8 encoding."
        ) from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to read CSV file: {exc}") from exc

    return validate_sales_dataframe(raw_df)


def get_product_options(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return sorted unique (Product_ID, Product_Name) pairs from the dataset."""
    unique_products = (
        df[["Product_ID", "Product_Name"]]
        .drop_duplicates(subset=["Product_ID"])
        .sort_values("Product_ID")
    )
    return list(zip(unique_products["Product_ID"], unique_products["Product_Name"]))


def prepare_product_daily_series(df: pd.DataFrame, product_id: str) -> pd.DataFrame:
    """Filter data for one product and aggregate to one row per Date."""
    product_df = df[df["Product_ID"] == product_id].copy()
    if product_df.empty:
        raise DataValidationError(f"No records found for Product_ID '{product_id}'.")

    aggregated = (
        product_df.groupby("Date", as_index=False)
        .agg(
            Product_ID=("Product_ID", "first"),
            Product_Name=("Product_Name", "first"),
            Sales=("Sales", "sum"),
            Current_Stock=("Current_Stock", "last"),
            Lead_Time=("Lead_Time", "mean"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return aggregated
