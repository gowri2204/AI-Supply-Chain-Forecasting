"""Demand forecasting logic using scikit-learn Random Forest Regressor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURE_COLUMNS: list[str] = [
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
]

MIN_RECORDS_FOR_FORECAST = 10


class ForecastingError(ValueError):
    """Raised when demand forecasting cannot be performed on the provided data."""


@dataclass
class ForecastResult:
    """Container for Random Forest demand forecasting outputs and metrics."""

    product_id: str
    product_name: str
    feature_columns: list[str]
    train_dates: pd.Series
    train_actual: pd.Series
    test_dates: pd.Series
    test_actual: pd.Series
    test_predicted: np.ndarray
    future_df: pd.DataFrame
    mae: float
    rmse: float
    train_count: int
    test_count: int


def create_date_features(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Create calendar/date-based features from a sequence of dates."""
    dt_series = pd.to_datetime(dates)
    if isinstance(dt_series, pd.DatetimeIndex):
        dt_accessor = dt_series
    else:
        dt_accessor = dt_series.dt

    return pd.DataFrame(
        {
            "month": dt_accessor.month.astype(int),
            "day": dt_accessor.day.astype(int),
            "day_of_week": dt_accessor.day_of_week.astype(int),
            "day_of_year": dt_accessor.day_of_year.astype(int),
            "is_weekend": (dt_accessor.day_of_week >= 5).astype(int),
        }
    )


def train_and_forecast_random_forest(
    product_df: pd.DataFrame,
    test_ratio: float = 0.2,
    forecast_days: int = 7,
    n_estimators: int = 100,
    random_state: int = 42,
) -> ForecastResult:
    """Train a Random Forest Regressor on historical sales and forecast future demand.

    Uses a chronological train/test split to compute MAE and RMSE, then trains
    a Random Forest Regressor with the same parameters on the full historical
    series to predict the next `forecast_days` days.
    """
    if product_df is None or product_df.empty:
        raise ForecastingError("No product data is available for forecasting.")

    if not 0.1 <= test_ratio <= 0.4:
        raise ForecastingError("test_ratio must be between 0.10 and 0.40.")

    if forecast_days < 1:
        raise ForecastingError("forecast_days must be at least 1.")

    if n_estimators < 10:
        raise ForecastingError("n_estimators must be at least 10.")

    ordered = product_df.sort_values("Date").reset_index(drop=True)
    total_rows = len(ordered)
    if total_rows < MIN_RECORDS_FOR_FORECAST:
        raise ForecastingError(
            f"At least {MIN_RECORDS_FOR_FORECAST} daily records are required for training "
            f"and evaluation, but only {total_rows} record(s) were found."
        )

    split_idx = int(total_rows * (1.0 - test_ratio))
    split_idx = max(5, min(split_idx, total_rows - 2))

    features_all = create_date_features(ordered["Date"])
    target_all = ordered["Sales"].astype(float)

    X_train = features_all.iloc[:split_idx]
    y_train = target_all.iloc[:split_idx]
    X_test = features_all.iloc[split_idx:]
    y_test = target_all.iloc[split_idx:]

    # Train evaluation model on historical training split
    eval_model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    eval_model.fit(X_train, y_train)
    y_pred = np.clip(eval_model.predict(X_test), 0.0, None)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Train final model on full historical series for the 7-day future forecast
    future_model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    future_model.fit(features_all, target_all)

    last_date = pd.Timestamp(ordered["Date"].iloc[-1]).normalize()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D",
    )
    future_features = create_date_features(future_dates)
    future_predictions = np.clip(future_model.predict(future_features), 0.0, None)

    future_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Day": future_dates.strftime("%A"),
            "Predicted_Demand": np.round(future_predictions, 2),
        }
    )

    return ForecastResult(
        product_id=str(ordered["Product_ID"].iloc[0]),
        product_name=str(ordered["Product_Name"].iloc[0]),
        feature_columns=list(FEATURE_COLUMNS),
        train_dates=ordered["Date"].iloc[:split_idx].reset_index(drop=True),
        train_actual=y_train.reset_index(drop=True),
        test_dates=ordered["Date"].iloc[split_idx:].reset_index(drop=True),
        test_actual=y_test.reset_index(drop=True),
        test_predicted=y_pred,
        future_df=future_df,
        mae=mae,
        rmse=rmse,
        train_count=len(X_train),
        test_count=len(X_test),
    )
