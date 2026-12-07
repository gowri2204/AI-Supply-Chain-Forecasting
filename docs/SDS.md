# Software Design Specification (SDS)
## AI-Powered Supply Chain Demand Forecasting and Optimization Platform

**Project Type:** Academic ABL 1 Micro-Project Prototype  
**Student Name:** Gowri BV  
**USN:** [To be filled]  
**Degree:** Bachelor of Engineering  
**Department:** [To be filled]  
**Institution:** Siddaganga Institute of Technology  
**Project Guide:** [To be filled]  
**Document Version:** 1.0  
**Date:** December 7, 2026  

---

## 1. System Architecture

The application follows a **four-layer modular architecture** designed around Streamlit's reactive execution model:

1. **Entry & Routing Layer (`app.py`)**: Configures the Streamlit page (`layout="wide"`), renders the sidebar radio navigation across all six modules (`Overview`, `Data Upload`, `Demand Forecasting`, `Inventory Management`, `Supplier Performance`, `Analytics Dashboard`), tracks `IMPLEMENTED_MODULES`, and dispatches control to view renderers.
2. **Presentation & Visualization Layer (`modules/views.py`, `modules/charts.py`)**: Renders interactive forms, file uploaders, download buttons, KPI `st.metric` cards, alert banners, and `plotly.graph_objects.Figure` visualizations while reading and writing active datasets in `st.session_state`.
3. **Domain & Analytics Layer (`modules/data_handler.py`, `modules/forecasting.py`, `modules/inventory.py`, `modules/supplier.py`, `modules/analytics.py`)**: Encapsulates pure Python/Pandas/Scikit-learn logic for CSV validation, synthetic data generation, Random Forest training/evaluation, reorder optimization, supplier reliability metrics, and cross-module filtering/aggregation.
4. **Data & Artifact Storage (`data/`, `st.session_state`)**: Stores generated synthetic demo CSVs on disk (`data/sample_sales_data.csv`, `data/sample_supplier_data.csv`) and holds active user-uploaded or synthetic DataFrames in memory via `st.session_state`. No relational/NoSQL database or external REST API is used; `models/` currently contains only `.gitkeep` because models are trained in-memory on demand.

### Actual Project Modules and Responsibilities

| File / Module | Lines | Primary Responsibility |
| :--- | :---: | :--- |
| `app.py` | 96 | Streamlit entry point, `MODULES` & `IMPLEMENTED_MODULES` registry, `render_overview()`, `render_module_placeholder()`, and sidebar routing in `main()`. |
| `modules/__init__.py` | 1 | Package initialization for `modules`. |
| `modules/data_handler.py` | 267 | Sales schema (`REQUIRED_COLUMNS`), `DataValidationError`, synthetic sales generation (`generate_sample_sales_data`), CSV I/O (`load_and_validate_csv`, `dataframe_to_csv_bytes`), and daily product aggregation (`prepare_product_daily_series`). |
| `modules/forecasting.py` | 158 | Calendar feature engineering (`create_date_features`), `ForecastingError`, `ForecastResult` dataclass, and `train_and_forecast_random_forest()` using `RandomForestRegressor` with MAE/RMSE evaluation and 7-day prediction. |
| `modules/inventory.py` | 263 | `InventoryError`, safety stock & reorder calculations (`calculate_safety_stock`, `calculate_reorder_quantity`, `classify_stock_status`), per-product and full-dataset reporting (`analyze_product_inventory`, `generate_inventory_report`), `summarize_inventory()`, and `get_stock_alerts()`. |
| `modules/supplier.py` | 462 | Supplier schema (`SUPPLIER_REQUIRED_COLUMNS`), `SupplierError`, synthetic supplier dataset generation (`generate_sample_supplier_data`), CSV validation (`load_and_validate_supplier_csv`), order enrichment (`enrich_supplier_orders`), per-supplier metrics (`calculate_supplier_metrics`), supply-base summary (`summarize_supplier_performance`), and detail lookup (`get_supplier_detail`). |
| `modules/analytics.py` | 346 | `AnalyticsSnapshot` dataclass, cross-dataset filtering (`filter_sales_data`, `filter_supplier_data`, `get_available_date_bounds`, `get_analytics_filter_options`), and `build_analytics_snapshot()` reusing forecasting, inventory, and supplier modules. |
| `modules/charts.py` | 534 | Thirteen Plotly figure builders covering historical sales, test-set actual vs. predicted demand, 7-day forecasts, stock vs. lead-time demand, supplier comparisons, on-time vs. delayed counts, delivery timelines, stock status donut, and reorder quantities. |
| `modules/views.py` | 1036 | Streamlit page views: `render_data_upload_page`, `render_demand_forecasting_page`, `render_inventory_management_page`, `render_supplier_performance_page`, `render_analytics_dashboard_page`, plus shared alert and session helpers. |

---

## 2. Architecture Diagram

```mermaid
flowchart TB
    User["User (Web Browser)"] --> App["app.py (Sidebar Navigation & Routing)"]

    subgraph Presentation["Presentation & Visualization Layer"]
        Views["modules/views.py (5 Page Views & Widgets)"]
        Charts["modules/charts.py (13 Plotly Figure Builders)"]
    end

    subgraph Domain["Domain & Analytics Layer"]
        DataHandler["modules/data_handler.py (Sales Validation & Demo Gen)"]
        Forecasting["modules/forecasting.py (RandomForestRegressor + MAE/RMSE)"]
        Inventory["modules/inventory.py (Safety Stock & Reorder Logic)"]
        Supplier["modules/supplier.py (Delivery Reliability & Fulfillment)"]
        Analytics["modules/analytics.py (Unified Filters & AnalyticsSnapshot)"]
    end

    subgraph Storage["In-Memory & File Storage"]
        Session["st.session_state (sales_df, supplier_df, metadata)"]
        SampleCSV["data/ (sample_sales_data.csv, sample_supplier_data.csv)"]
    end

    App --> Views
    Views --> Charts
    Views --> DataHandler
    Views --> Forecasting
    Views --> Inventory
    Views --> Supplier
    Views --> Analytics
    Views <--> Session

    Analytics --> DataHandler
    Analytics --> Forecasting
    Analytics --> Inventory
    Analytics --> Supplier
    Inventory --> DataHandler
    Inventory --> Forecasting

    DataHandler <--> SampleCSV
    Supplier <--> SampleCSV
```

---

## 3. Module Descriptions

### 3.1 `app.py`
- Defines `MODULES` (6 platform pages) and `IMPLEMENTED_MODULES` (all 6 modules marked `Implemented`).
- `render_overview()` summarizes project scope, module readiness, and explicitly notes that additional models such as ARIMA and XGBoost remain planned.
- `main()` sets `st.set_page_config(layout="wide")` and dispatches sidebar selections to the corresponding view function in `modules/views.py`.

### 3.2 `modules/data_handler.py`
- Enforces `REQUIRED_COLUMNS = ["Date", "Product_ID", "Product_Name", "Sales", "Current_Stock", "Lead_Time"]`.
- `generate_sample_sales_data(num_days=120, seed=42, end_date=None)` produces deterministic synthetic daily sales for 3 products (`P001` Wireless Mouse, `P002` USB-C Docking Hub, `P003` Mechanical Keyboard) with trend, weekday effects, sinusoidal seasonality, and replenishment simulation.
- `validate_sales_dataframe()` trims headers, parses/normalizes `Date`, rejects empty/non-numeric/negative fields with `DataValidationError`, and warns on duplicate `(Product_ID, Date)` rows.
- `prepare_product_daily_series()` aggregates a product's records to one row per `Date` (`Sales` summed, `Current_Stock` last, `Lead_Time` mean).

### 3.3 `modules/forecasting.py`
- `create_date_features()` extracts 5 integer calendar features (`month`, `day`, `day_of_week`, `day_of_year`, `is_weekend`).
- `train_and_forecast_random_forest()` validates inputs (`MIN_RECORDS_FOR_FORECAST = 10`, `0.1 <= test_ratio <= 0.4`, `forecast_days >= 1`, `n_estimators >= 10`), evaluates an evaluation forest on a chronological train/test split (`mae`, `rmse`), and fits a final forest on all records to forecast `forecast_days` (default 7 days).

### 3.4 `modules/inventory.py`
- Defines stock status constants `CRITICAL_STOCK`, `LOW_STOCK`, and `HEALTHY_STOCK`, plus `DEFAULT_SAFETY_STOCK_PCT = 20.0` and `MAX_SAFETY_STOCK_PCT = 200.0`.
- `analyze_product_inventory()` uses the product's latest chronological `Current_Stock` and `Lead_Time` alongside `train_and_forecast_random_forest()` to compute lead-time demand, safety stock, reorder point, reorder quantity, and stock status.
- `generate_inventory_report()` evaluates every product in a validated dataset, skipping products that fail forecasting with warnings (raising `InventoryError` if none succeed), sorted by severity (`Critical` -> `Low` -> `Healthy`) and descending `Reorder_Quantity`.

### 3.5 `modules/supplier.py`
- Enforces `SUPPLIER_REQUIRED_COLUMNS = ["Supplier_ID", "Supplier_Name", "Product_ID", "Order_Date", "Expected_Delivery_Date", "Actual_Delivery_Date", "Order_Quantity", "Delivered_Quantity"]`.
- `generate_sample_supplier_data(orders_per_supplier=10, seed=42, end_date=None)` generates 60 synthetic orders across 6 suppliers (`SUP001`–`SUP006`).
- `validate_supplier_dataframe()` verifies non-blank identifiers, valid dates, `Expected_Delivery_Date >= Order_Date`, `Actual_Delivery_Date >= Order_Date`, `Order_Quantity > 0`, and `Delivered_Quantity >= 0`.
- `enrich_supplier_orders()`, `calculate_supplier_metrics()`, `summarize_supplier_performance()`, and `get_supplier_detail()` compute delivery times, delays, on-time rates, and fulfillment rates.

### 3.6 `modules/analytics.py`
- Coordinates unified filtering (`filter_sales_data`, `filter_supplier_data`, `get_available_date_bounds`) and aggregates an `AnalyticsSnapshot` containing all 10 dashboard KPIs, per-product demand metrics, `ForecastResult` objects, inventory report/alerts, and supplier metrics without reimplementing domain formulas.

### 3.7 `modules/charts.py` & `modules/views.py`
- `modules/charts.py` builds 13 standardized Plotly `go.Figure` charts (`plot_historical_sales`, `plot_actual_vs_predicted`, `plot_future_forecast`, `plot_stock_vs_lead_time_demand`, `plot_supplier_comparison`, `plot_on_time_vs_delayed`, `plot_avg_delivery_time`, `plot_supplier_order_delivery_times`, `plot_multi_product_sales_trend`, `plot_product_demand_comparison`, `plot_combined_future_forecast`, `plot_stock_status_distribution`, `plot_reorder_quantities`).
- `modules/views.py` renders all 5 functional pages and manages session-state synchronization and synthetic-vs-uploaded source notices.

---

## 4. Data Flow Diagram

### Level 1 Data Flow Diagram

```mermaid
flowchart LR
    User(["User"])
    SampleFiles[("data/*.csv (Synthetic Demo CSVs)")]
    Session[("st.session_state (sales_df, supplier_df)")]

    P1["1.0 Data Ingestion & Validation (data_handler.py, supplier.py)"]
    P2["2.0 Demand Forecasting (forecasting.py)"]
    P3["3.0 Inventory Optimization (inventory.py)"]
    P4["4.0 Supplier Analytics (supplier.py)"]
    P5["5.0 Unified Dashboard Aggregation & Charts (analytics.py, charts.py)"]

    User -->|"Uploaded CSVs / Demo Trigger"| P1
    SampleFiles -->|"Load Sample CSV"| P1
    P1 -->|"Validated DataFrames"| Session
    P1 -->|"Download Sample CSV"| User

    Session -->|"sales_df"| P2
    P2 -->|"ForecastResult (MAE, RMSE, 7-Day Forecast)"| P3
    P2 -->|"Forecast Plots & CSV"| User

    Session -->|"sales_df"| P3
    P3 -->|"Inventory Report & Alerts"| P5
    P3 -->|"Reorder CSV & Alerts"| User

    Session -->|"supplier_df"| P4
    P4 -->|"Supplier Metrics & Order Detail"| P5
    P4 -->|"Supplier Summary CSV & Charts"| User

    Session -->|"sales_df, supplier_df"| P5
    User -->|"Product, Supplier, Date Filters"| P5
    P2 -->|"ForecastResult & Future DF"| P5
    P5 -->|"10 KPIs & Interactive Plotly Figures"| User
```

---

## 5. Use Case Diagram

```mermaid
flowchart LR
    Analyst(["Supply Chain Analyst / User"])

    subgraph Platform["AI-Powered Supply Chain Platform"]
        UC1(["UC1: View Overview & Module Status"])
        UC2(["UC2: Load or Download Synthetic Sales Data"])
        UC3(["UC3: Upload & Validate Sales CSV"])
        UC4(["UC4: Run Random Forest Demand Forecast"])
        UC5(["UC5: Download 7-Day Forecast CSV"])
        UC6(["UC6: Detect Stock Shortages & Reorder Qty"])
        UC7(["UC7: Download Reorder Recommendations CSV"])
        UC8(["UC8: Load or Upload Supplier Delivery CSV"])
        UC9(["UC9: Inspect Individual Supplier Performance"])
        UC10(["UC10: Explore Filtered Analytics Dashboard"])
    end

    Analyst --> UC1
    Analyst --> UC2
    Analyst --> UC3
    Analyst --> UC4
    Analyst --> UC5
    Analyst --> UC6
    Analyst --> UC7
    Analyst --> UC8
    Analyst --> UC9
    Analyst --> UC10
```

---

## 6. Activity Diagram

```mermaid
flowchart TD
    Start(["Start Application (streamlit run app.py)"]) --> SelectPage["Select Module in Sidebar"]
    SelectPage --> DataSource{"Active Data Loaded?"}

    DataSource -->|"No"| LoadChoice{"Load Synthetic Demo or Upload CSV?"}
    LoadChoice -->|"Synthetic Demo"| LoadDemo["Generate/Load Sample CSV into session_state"]
    LoadChoice -->|"Upload CSV"| ValidateCSV{"CSV Passes Schema & Value Validation?"}
    ValidateCSV -->|"No"| ShowError["Display Validation Error Banner"] --> LoadChoice
    ValidateCSV -->|"Yes"| StoreSession["Store Cleaned DataFrame in session_state"]

    DataSource -->|"Yes"| BranchModule{"Selected Module?"}
    LoadDemo --> BranchModule
    StoreSession --> BranchModule

    BranchModule -->|"Demand Forecasting"| RunRF["Engineer Calendar Features & Train Random Forest"] --> ShowForecast["Render MAE/RMSE, Plots & 7-Day Forecast"]
    BranchModule -->|"Inventory Management"| RunInv["Compute Lead-Time Demand, Safety Stock & Reorder Qty"] --> ShowInv["Render Stock Status Alerts, Table & Chart"]
    BranchModule -->|"Supplier Performance"| RunSup["Compute On-Time Rate, Delays & Fulfillment"] --> ShowSup["Render Supplier Charts & Individual Inspector"]
    BranchModule -->|"Analytics Dashboard"| ApplyFilters["Apply Product, Supplier & Date Filters"] --> BuildSnap["Build AnalyticsSnapshot & Render 10 KPIs + 4 Sections"]

    ShowForecast --> End(["End / Continue Exploring"])
    ShowInv --> End
    ShowSup --> End
    BuildSnap --> End
```

---

## 7. Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant App as app.py
    participant Views as modules/views.py
    participant Analytics as modules/analytics.py
    participant Forecast as modules/forecasting.py
    participant Inv as modules/inventory.py
    participant Sup as modules/supplier.py
    participant Charts as modules/charts.py

    User->>App: Select "Analytics Dashboard"
    App->>Views: render_analytics_dashboard_page()
    Views->>Views: Read sales_df & supplier_df from st.session_state
    User->>Views: Adjust Product, Supplier, Date & Safety Stock filters
    Views->>Analytics: build_analytics_snapshot(...)
    Analytics->>Analytics: filter_sales_data(...) & filter_supplier_data(...)

    loop For each selected product
        Analytics->>Forecast: train_and_forecast_random_forest(product_df)
        Forecast-->>Analytics: ForecastResult (MAE, RMSE, future_df)
    end

    Analytics->>Inv: generate_inventory_report(filtered_sales, safety_stock_pct)
    Inv->>Forecast: train_and_forecast_random_forest(...)
    Inv-->>Analytics: inventory_df, warnings
    Analytics->>Inv: summarize_inventory() & get_stock_alerts()
    Inv-->>Analytics: inventory_summary, stock_alerts

    Analytics->>Sup: summarize_supplier_performance(filtered_supplier)
    Analytics->>Sup: calculate_supplier_metrics(filtered_supplier)
    Sup-->>Analytics: supplier_summary, supplier_metrics_df

    Analytics-->>Views: AnalyticsSnapshot
    Views->>Charts: Build Demand, Inventory & Supplier Plotly Figures
    Charts-->>Views: go.Figure objects
    Views-->>User: Render 10 KPIs, Alerts & Interactive Plotly Charts
```

---

## 8. Class Diagram

The codebase primarily uses modular Python functions alongside two `@dataclass` models (`ForecastResult` and `AnalyticsSnapshot`), four custom domain exceptions inheriting from `ValueError`, and scikit-learn's `RandomForestRegressor`.

```mermaid
classDiagram
    class ValueError {
        <<builtin>>
    }
    class DataValidationError
    class ForecastingError
    class InventoryError
    class SupplierError

    ValueError <|-- DataValidationError
    ValueError <|-- ForecastingError
    ValueError <|-- InventoryError
    ValueError <|-- SupplierError

    class ForecastResult {
        <<dataclass>>
        +str product_id
        +str product_name
        +list~str~ feature_columns
        +Series train_dates
        +Series train_actual
        +Series test_dates
        +Series test_actual
        +ndarray test_predicted
        +DataFrame future_df
        +float mae
        +float rmse
        +int train_count
        +int test_count
    }

    class AnalyticsSnapshot {
        <<dataclass>>
        +dict kpis
        +DataFrame filtered_sales_df
        +DataFrame filtered_supplier_df
        +DataFrame product_demand_df
        +dict~str, ForecastResult~ forecast_results
        +DataFrame combined_future_df
        +DataFrame inventory_df
        +dict inventory_summary
        +dict stock_alerts
        +DataFrame supplier_metrics_df
        +dict supplier_summary
        +list~str~ warnings
    }

    class ForecastingModule {
        <<module>>
        +list FEATURE_COLUMNS
        +int MIN_RECORDS_FOR_FORECAST
        +create_date_features(dates) DataFrame
        +train_and_forecast_random_forest(...) ForecastResult
    }

    class InventoryModule {
        <<module>>
        +float DEFAULT_SAFETY_STOCK_PCT
        +calculate_safety_stock(lead_time_demand, pct) float
        +calculate_reorder_quantity(stock, demand, safety) float
        +classify_stock_status(stock, demand, safety) str
        +generate_inventory_report(...) tuple
        +summarize_inventory(inventory_df) dict
        +get_stock_alerts(inventory_df) dict
    }

    class SupplierModule {
        <<module>>
        +list SUPPLIER_REQUIRED_COLUMNS
        +validate_supplier_dataframe(df) tuple
        +enrich_supplier_orders(df) DataFrame
        +calculate_supplier_metrics(df) DataFrame
        +summarize_supplier_performance(df) dict
        +get_supplier_detail(df, supplier_id) tuple
    }

    class AnalyticsModule {
        <<module>>
        +filter_sales_data(...) DataFrame
        +filter_supplier_data(...) DataFrame
        +build_analytics_snapshot(...) AnalyticsSnapshot
        +get_analytics_filter_options(...) dict
    }

    ForecastingModule ..> ForecastResult : creates
    ForecastingModule ..> ForecastingError : raises
    InventoryModule ..> ForecastingModule : calls
    InventoryModule ..> InventoryError : raises
    SupplierModule ..> SupplierError : raises
    AnalyticsModule ..> AnalyticsSnapshot : creates
    AnalyticsModule ..> ForecastingModule : reuses
    AnalyticsModule ..> InventoryModule : reuses
    AnalyticsModule ..> SupplierModule : reuses
    AnalyticsSnapshot o-- ForecastResult : contains
```

---

## 9. Database / Data Structure Design

**Important Architectural Note:** This prototype does **not** use an external database (no SQL, SQLite, PostgreSQL, or NoSQL store). All persistence is handled through CSV files in `data/` and in-memory `pandas.DataFrame` objects stored inside `st.session_state`.

### 9.1 Historical Sales Dataset Schema (`sales_df` / `data/sample_sales_data.csv`)

| Column Name | Type | Validation / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `Date` | `datetime64` (`YYYY-MM-DD`) | Required, valid date, normalized to midnight | Daily sales observation date |
| `Product_ID` | `str` | Required, non-blank trimmed string | Unique SKU / product identifier (e.g., `P001`) |
| `Product_Name` | `str` | Required, non-blank trimmed string | Human-readable product name |
| `Sales` | `float` / `int` | Required, numeric, `>= 0` | Units sold on that date |
| `Current_Stock` | `float` / `int` | Required, numeric, `>= 0` | Available inventory on that date |
| `Lead_Time` | `float` / `int` | Required, numeric, `>= 0` | Supplier replenishment lead time in days |

*Synthetic demo file (`data/sample_sales_data.csv`)*: 360 rows covering 3 products (`P001`, `P002`, `P003`) across 120 daily periods.

### 9.2 Supplier Delivery Dataset Schema (`supplier_df` / `data/sample_supplier_data.csv`)

| Column Name | Type | Validation / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `Supplier_ID` | `str` | Required, non-blank trimmed string | Unique supplier identifier (e.g., `SUP001`) |
| `Supplier_Name` | `str` | Required, non-blank trimmed string | Supplier business name |
| `Product_ID` | `str` | Required, non-blank trimmed string | Ordered product identifier |
| `Order_Date` | `datetime64` (`YYYY-MM-DD`) | Required, valid normalized date | Date purchase order was placed |
| `Expected_Delivery_Date` | `datetime64` (`YYYY-MM-DD`) | Required, `>= Order_Date` | Promised delivery date |
| `Actual_Delivery_Date` | `datetime64` (`YYYY-MM-DD`) | Required, `>= Order_Date` | Actual receipt date |
| `Order_Quantity` | `float` | Required, finite numeric, `> 0` | Units ordered |
| `Delivered_Quantity` | `float` | Required, finite numeric, `>= 0` | Units actually delivered |

*Synthetic demo file (`data/sample_supplier_data.csv`)*: 60 rows covering 6 suppliers (`SUP001`–`SUP006`) with 10 orders each.

### 9.3 Computed Data Structures & Session State Keys

- **Inventory Report (`inventory_df`)**: `Product_ID`, `Product_Name`, `Current_Stock`, `Estimated_Daily_Demand`, `Lead_Time_Days`, `Lead_Time_Demand`, `Safety_Stock`, `Reorder_Point`, `Reorder_Quantity`, `Stock_Status`, `Forecast_MAE`, `Forecast_RMSE`.
- **Supplier Metrics (`supplier_metrics_df`)**: `Supplier_ID`, `Supplier_Name`, `Total_Orders`, `On_Time_Orders`, `Delayed_Orders`, `On_Time_Delivery_Rate_Pct`, `Avg_Delivery_Time_Days`, `Avg_Delay_Days`, `Total_Order_Quantity`, `Total_Delivered_Quantity`, `Fulfillment_Rate_Pct`.
- **Streamlit `st.session_state` Keys**:
  - Sales context: `sales_df`, `data_source`, `is_synthetic_demo`, `data_warnings`, `last_uploaded_token`.
  - Supplier context: `supplier_df`, `supplier_data_source`, `supplier_is_synthetic_demo`, `supplier_data_warnings`, `supplier_last_uploaded_token`.

---

## 10. Machine Learning Model Design

- **Implemented Model**: `sklearn.ensemble.RandomForestRegressor` (`modules/forecasting.py`).
- **Planned Models (Not Implemented)**: ARIMA and XGBoost are referenced in `app.py` overview notes and `README.md` as planned future extensions only and are not implemented or included in `requirements.txt`.
- **Input Features (`FEATURE_COLUMNS`)**: Extracted deterministically from `Date` via `create_date_features()`:
  1. `month` (1–12)
  2. `day` (1–31)
  3. `day_of_week` (0 = Monday to 6 = Sunday)
  4. `day_of_year` (1–366)
  5. `is_weekend` (`1` if `day_of_week >= 5`, else `0`)
- **Hyperparameters**:
  - `n_estimators`: Configurable in UI from `50` to `300` (step `50`, default `100`; minimum `10` enforced programmatically).
  - `test_ratio`: Configurable in UI from `0.15` to `0.35` (default `0.20`; validated `0.10 <= test_ratio <= 0.40`).
  - `random_state`: Fixed at `42` for reproducible predictions.
- **Target Variable & Post-Processing**: Daily `Sales` (`float`); predictions are clipped with `np.clip(..., 0.0, None)` so demand is never negative, and rounded to 2 decimal places in `future_df`.
- **Evaluation Metrics**:
  - **MAE** (`mean_absolute_error(y_test, y_pred)`): Average magnitude of prediction error in sales units.
  - **RMSE** (`sqrt(mean_squared_error(y_test, y_pred))`): Root mean squared error penalizing larger forecast deviations.

---

## 11. Random Forest Training and Prediction Workflow

1. **Product Series Preparation**: `prepare_product_daily_series()` filters `sales_df` to one `Product_ID`, aggregates duplicate dates, and sorts chronologically by `Date`.
2. **Minimum History Check**: Verifies `len(ordered) >= 10` (`MIN_RECORDS_FOR_FORECAST`); raises `ForecastingError` otherwise.
3. **Chronological Train/Test Split**: Preserves temporal order (no random shuffling) using:
   $$\text{split\_idx} = \max\left(5,\ \min\left(\lfloor N \times (1 - \text{test\_ratio}) \rfloor,\ N - 2\right)\right)$$
   ensuring at least 5 training days and at least 2 testing days.
4. **Evaluation Pass**: Fits `eval_model` on `X_train, y_train`, predicts `X_test`, clips predictions to `>= 0`, and computes **MAE** and **RMSE**.
5. **Full-Series Forecast Pass**: Fits `future_model` with the same hyperparameters on the entire historical series (`features_all, target_all`) to utilize the most recent observations.
6. **7-Day Future Generation**: Generates 7 consecutive daily dates starting at `last_date + 1 day`, extracts `FEATURE_COLUMNS`, predicts demand, clips at `0.0`, and packages results into `ForecastResult`.

```mermaid
flowchart LR
    A["Product Daily Series (Sorted by Date)"] --> B{"Rows >= 10?"}
    B -->|"No"| Err["Raise ForecastingError"]
    B -->|"Yes"| C["Extract 5 Calendar Features"]
    C --> D["Chronological Train/Test Split"]
    D --> E["Fit eval_model on X_train, y_train"]
    E --> F["Predict X_test & Compute MAE, RMSE"]
    C --> G["Fit future_model on Full Series"]
    G --> H["Generate Next 7 Dates & Features"]
    H --> I["Predict & Clip >= 0 -> future_df"]
    F --> J["Return ForecastResult"]
    I --> J
```

---

## 12. Inventory Reorder Calculation Logic

Implemented in `modules/inventory.py` using each product's latest chronological `Current_Stock`, `Lead_Time`, Random Forest forecast, and configurable `safety_stock_pct` (default `20.0%`, valid `0%`–`200%`):

1. **Estimated Daily Demand ($\hat{D}$)**:
   $$\hat{D} = \frac{1}{7} \sum_{t=1}^{7} \text{Predicted\_Demand}_t$$
2. **Lead-Time Demand ($LTD$)**:
   $$LTD = \hat{D} \times \text{Lead\_Time\_Days}$$
3. **Safety Stock ($SS$)**:
   $$SS = LTD \times \frac{\text{safety\_stock\_pct}}{100}$$
4. **Reorder Point ($ROP$)**:
   $$ROP = LTD + SS$$
5. **Recommended Reorder Quantity ($RQ$)**:
   $$RQ = \max(0,\ ROP - \text{Current\_Stock})$$
6. **Stock Status Classification (`classify_stock_status`)**:
   - **Critical Stock**: $\text{Current\_Stock} < LTD$
   - **Low Stock**: $LTD \le \text{Current\_Stock} < LTD + SS$
   - **Healthy Stock**: $\text{Current\_Stock} \ge LTD + SS$

**Worked Example** (matching the UI methodology): If $\hat{D} = 20$ units/day, $\text{Lead\_Time} = 5$ days, $\text{safety\_stock\_pct} = 20\%$, and $\text{Current\_Stock} = 90$:  
$LTD = 100$, $SS = 20$, $ROP = 120$, $RQ = \max(0, 120 - 90) = 30$ units, and since $90 < 100$, status is **Critical Stock**.

---

## 13. Supplier Performance Calculation Logic

Implemented in `modules/supplier.py` (`enrich_supplier_orders`, `calculate_supplier_metrics`, `summarize_supplier_performance`):

1. **Per-Order Lead Time & Delivery Time**:
   - $\text{Expected\_Lead\_Time\_Days} = (\text{Expected\_Delivery\_Date} - \text{Order\_Date})$ in days
   - $\text{Delivery\_Time\_Days} = (\text{Actual\_Delivery\_Date} - \text{Order\_Date})$ in days
2. **On-Time Classification & Delay**:
   - **On-Time Order (`Is_On_Time`)**: `True` when $\text{Actual\_Delivery\_Date} \le \text{Expected\_Delivery\_Date}$, else `False` (`Delayed`).
   - **Per-Order Delay (`Delay_Days`)**: $\max(0,\ (\text{Actual\_Delivery\_Date} - \text{Expected\_Delivery\_Date})\text{ in days})$.
3. **Supplier-Level & Overall Aggregations**:
   - **On-Time Delivery Rate (%)**: $\frac{\text{On\_Time\_Orders}}{\text{Total\_Orders}} \times 100$
   - **Delayed Order Count**: $\text{Total\_Orders} - \text{On\_Time\_Orders}$
   - **Average Delivery Time (Days)**: Mean of $\text{Delivery\_Time\_Days}$ across all orders
   - **Average Delay (Days)**: Mean of $\text{Delay\_Days}$ across **delayed orders only** (`0.0` when `Delayed_Orders == 0`)
   - **Fulfillment Rate (%)**: $\frac{\sum \text{Delivered\_Quantity}}{\sum \text{Order\_Quantity}} \times 100$

---

## 14. Analytics Dashboard Design

Implemented across `modules/analytics.py`, `modules/charts.py`, and `modules/views.py` (`render_analytics_dashboard_page`):

- **Session-State Consistency & Missing Data Handling**: Reads `sales_df` and `supplier_df` from `st.session_state`. If either is absent, displays targeted quick-load buttons for synthetic demo data without fabricating KPIs (`N/A` displayed when unavailable). Synthetic datasets are always explicitly labeled.
- **Interactive Filters**:
  - `Filter by Product` (`st.multiselect`)
  - `Filter by Supplier` (`st.multiselect`)
  - `Date Range` (`st.date_input` bounded by `get_available_date_bounds`)
  - `Safety Stock (%)` (`st.number_input`)
  - `Apply Product filter to Supplier Analytics orders` (`st.checkbox`, optional cross-filtering on `Product_ID`)
  - Widget keys incorporate a `dataset_signature` MD5 hash of available options/date bounds so uploading a new CSV cleanly resets filter defaults without widget state conflicts.
- **10 KPI Summary Metrics**: `Total Products`, `Total Sales Units`, `Average Daily Demand`, `Next 7-Day Forecasted Demand`, `Total Recommended Reorder Qty`, `Critical Stock Products`, `Low Stock Products`, `Total Suppliers`, `Overall On-Time Delivery Rate`, and `Overall Supplier Fulfillment Rate`.
- **Four Dashboard Sections**:
  1. **KPI Summary** (2 rows of 5 `st.metric` cards)
  2. **Demand Analytics** (historical sales trend, product-wise demand comparison, product-level Actual vs. Predicted demand with MAE/RMSE, and combined 7-day forecast)
  3. **Inventory Analytics** (stock status donut chart, current stock vs. lead-time demand bar chart, reorder quantity comparison chart, and Critical/Low stock alerts)
  4. **Supplier Analytics** (on-time vs. fulfillment comparison, average delivery time chart, and on-time vs. delayed order distribution)

---

## 15. Testing Strategy

Automated testing uses Python's `unittest` framework combined with `streamlit.testing.v1.AppTest` for headless UI integration testing (`python -m unittest discover -s tests -v`).

| Test File | Test Count | Scope & Coverage |
| :--- | :---: | :--- |
| `tests/test_data_handler.py` | 8 | Synthetic sales schema, CSV round-trip, empty/missing/invalid dates, negative/non-numeric checks, duplicate date warnings & daily aggregation. |
| `tests/test_forecasting.py` | 3 | Calendar feature extraction, Random Forest training/evaluation/7-day prediction, insufficient row (`< 10`) `ForecastingError`. |
| `tests/test_inventory.py` | 9 | Safety stock, reorder quantity, status boundary classification, chronological latest-stock selection, sample report generation, short-product warnings, invalid input errors. |
| `tests/test_supplier.py` | 15 | Synthetic supplier counts (`>= 5` suppliers), CSV round-trip, date/quantity/blank-field `SupplierError` checks, over-delivery/name warnings, hand-verified delivery time/delay/on-time/fulfillment math, Plotly chart generation. |
| `tests/test_analytics.py` | 8 | Deterministic 10-KPI verification, Product/Supplier/Date filters, empty/partial/short-range graceful degradation, Plotly chart generation, `AppTest` quick-load, session-state upload reflection, and `multiselect` filtering. |
| `tests/test_app.py` | 4 | Full Streamlit navigation across Overview, Data Upload, Demand Forecasting, Inventory Management, and Supplier Performance (including empty-state quick-load buttons and supplier selector). |
| **Total** | **47** | **All 47 tests pass (`Ran 47 tests in 13.892s — OK`).** |
