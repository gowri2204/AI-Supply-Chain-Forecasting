"""Unit tests for the Random Forest demand forecasting module."""

import unittest

import pandas as pd

from modules.data_handler import generate_sample_sales_data, prepare_product_daily_series
from modules.forecasting import (
    FEATURE_COLUMNS,
    ForecastingError,
    create_date_features,
    train_and_forecast_random_forest,
)


class TestForecasting(unittest.TestCase):
    """Tests for modules.forecasting."""

    def test_create_date_features(self) -> None:
        dates = pd.Series(pd.to_datetime(["2026-01-03", "2026-01-05"]))  # Sat, Mon
        features = create_date_features(dates)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertEqual(features.iloc[0]["month"], 1)
        self.assertEqual(features.iloc[0]["day"], 3)
        self.assertEqual(features.iloc[0]["day_of_week"], 5)
        self.assertEqual(features.iloc[0]["is_weekend"], 1)
        self.assertEqual(features.iloc[1]["day_of_week"], 0)
        self.assertEqual(features.iloc[1]["is_weekend"], 0)

    def test_train_and_forecast_random_forest(self) -> None:
        sample_df = generate_sample_sales_data(num_days=60, seed=42, end_date="2026-08-31")
        product_df = prepare_product_daily_series(sample_df, "P001")

        result = train_and_forecast_random_forest(
            product_df=product_df,
            test_ratio=0.2,
            forecast_days=7,
            n_estimators=50,
            random_state=42,
        )

        self.assertEqual(result.product_id, "P001")
        self.assertEqual(result.train_count + result.test_count, 60)
        self.assertEqual(len(result.test_predicted), result.test_count)
        self.assertGreaterEqual(result.mae, 0.0)
        self.assertGreaterEqual(result.rmse, 0.0)
        self.assertEqual(len(result.future_df), 7)
        self.assertEqual(
            result.future_df["Date"].iloc[0],
            pd.Timestamp("2026-09-01"),
        )
        self.assertTrue((result.future_df["Predicted_Demand"] >= 0).all())

    def test_insufficient_rows_raises_forecasting_error(self) -> None:
        sample_df = generate_sample_sales_data(num_days=14, seed=1, end_date="2026-01-14")
        product_df = prepare_product_daily_series(sample_df, "P001").head(5)

        with self.assertRaises(ForecastingError):
            train_and_forecast_random_forest(product_df)


if __name__ == "__main__":
    unittest.main()
