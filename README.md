# AI-Powered Supply Chain Demand Forecasting and Optimization Platform

An academic **ABL 1 Micro-Project** prototype (Bachelor of Engineering, Siddaganga Institute of Technology) built with Python, Streamlit, Scikit-learn, and Plotly for data-driven demand forecasting, inventory optimization, supplier delivery evaluation, and unified supply chain analytics.

---

## Problem Statement

Manual spreadsheet-based supply chain tracking suffers from inaccurate demand visibility, reactive inventory replenishment, lack of quantitative supplier reliability metrics, and fragmented reporting across sales, stock, and procurement files. This leads to preventable stockouts, excess holding costs, and delayed responses to unreliable suppliers.

## Project Objectives

1. Provide a clean, interactive web interface for ingesting and validating historical sales and supplier delivery CSV datasets, alongside reproducible **synthetic demo datasets** for demonstration.
2. Predict short-term (**7-day**) product demand using a **Random Forest Regressor** trained on calendar features and evaluated with **MAE** and **RMSE**.
3. Automate **stock shortage detection** (`Critical Stock`, `Low Stock`, `Healthy Stock`), safety-stock sizing, and **recommended reorder quantity** calculations.
4. Evaluate **supplier delivery performance** using on-time delivery rate, delayed order counts, average delivery time, average delay in days, and fulfillment rate.
5. Consolidate demand, inventory, and supplier insights into an interactive **Analytics Dashboard** with Product, Supplier, and Date Range filters.

---

## Features

### Implemented Features
- **Platform Overview (`app.py`)**: Displays project scope, implemented modules, and planned enhancements.
- **Data Upload & Synthetic Sales Demo (`modules/data_handler.py`, `modules/views.py`)**:
  - One-click loading and CSV export of built-in **synthetic demo sales data** (`data/sample_sales_data.csv`).
  - UTF-8 CSV upload and strict schema/value validation (`DataValidationError`), duplicate date warnings, dataset metrics, and per-product summary.
- **Demand Forecasting (`modules/forecasting.py`, `modules/charts.py`)**:
  - Engineers 5 calendar features (`month`, `day`, `day_of_week`, `day_of_year`, `is_weekend`).
  - Trains `sklearn.ensemble.RandomForestRegressor` using a chronological train/test split (`15%`–`35%`) and configurable tree count (`50`–`300`), reporting **MAE** and **RMSE**.
  - Fits on full product history to predict the **next 7 days** of demand with interactive Plotly charts and CSV download.
- **Inventory Management (`modules/inventory.py`, `modules/charts.py`)**:
  - Combines the 7-day Random Forest demand forecast with `Lead_Time`, `Current_Stock`, and configurable `Safety Stock (%)` to calculate `Lead_Time_Demand`, `Safety_Stock`, `Reorder_Point`, and `Reorder_Quantity`.
  - Classifies each product into `Critical Stock`, `Low Stock`, or `Healthy Stock`, displays shortage alert banners, plots Current Stock vs. Lead-Time Demand, and exports reorder recommendations as CSV.
- **Supplier Performance Analysis (`modules/supplier.py`, `modules/charts.py`)**:
  - Built-in **synthetic demo supplier dataset** (`data/sample_supplier_data.csv`) with 6 suppliers and 60 simulated orders, plus custom CSV upload and validation (`SupplierError`).
  - Computes supply-base and per-supplier `On_Time_Delivery_Rate_Pct` (`Actual_Delivery_Date <= Expected_Delivery_Date`), `Delayed_Orders`, `Avg_Delivery_Time_Days`, `Avg_Delay_Days`, and `Fulfillment_Rate_Pct` (`Delivered_Quantity / Order_Quantity × 100`).
  - Includes interactive Plotly comparison charts and an individual supplier selector with an order timeline chart and order table.
- **Analytics Dashboard (`modules/analytics.py`, `modules/charts.py`)**:
  - Synchronizes directly with `st.session_state` (`sales_df`, `supplier_df`), handles missing/filtered data gracefully, and clearly labels synthetic demo data.
  - Displays 10 KPI summary metrics, Demand Analytics, Inventory Analytics, and Supplier Analytics with interactive **Product**, **Supplier**, and **Date Range** filters.

### Future Enhancements (Planned / Not Yet Implemented)
- Additional time-series and gradient-boosted forecasting models (such as **ARIMA** and **XGBoost**) for model comparison.
- Persistent database storage and saved model artifact serialization inside `models/`.
- Multi-user authentication and external ERP/inventory API integration.

---

## Technology Stack

- **Language**: Python (`3.11.9`)
- **Data Processing**: Pandas (`3.1.2`), NumPy (`2.4.6`)
- **Machine Learning & Metrics**: Scikit-learn (`1.9.1` — `RandomForestRegressor`, `mean_absolute_error`, `mean_squared_error`)
- **Web Framework & Testing**: Streamlit (`1.68.0`, including `streamlit.testing.v1.AppTest`), Python `unittest`
- **Interactive Visualization**: Plotly (`7.2.0`)

---

## Project Folder Structure

```text
AI_Supply_Chain_Forecasting/
├── app.py                          # Main Streamlit entry point & sidebar navigation
├── requirements.txt                # Runtime Python dependencies
├── README.md                       # Project overview and usage guide
├── .gitignore                      # Git ignore rules
├── data/
│   ├── sample_sales_data.csv       # Synthetic demo historical sales data (3 products, 120 days each)
│   └── sample_supplier_data.csv    # Synthetic demo supplier delivery data (6 suppliers, 60 orders)
├── docs/
│   ├── SRS.md                      # Software Requirements Specification
│   └── SDS.md                      # Software Design Specification (with Mermaid diagrams)
├── models/                         # Placeholder directory for future persisted model artifacts
├── modules/
│   ├── __init__.py
│   ├── data_handler.py             # Sales CSV loading, validation, and synthetic sales generator
│   ├── forecasting.py              # Random Forest Regressor training, MAE/RMSE, and 7-day forecast
│   ├── inventory.py                # Safety stock, reorder quantity, and stock status classification
│   ├── supplier.py                 # Supplier CSV validation, delivery reliability, and fulfillment metrics
│   ├── analytics.py                # Unified KPI aggregation and cross-module filtering
│   ├── charts.py                   # Interactive Plotly chart builders
│   └── views.py                    # Streamlit page UI renderers
└── tests/
    ├── __init__.py
    ├── test_data_handler.py        # Sales data validation & generation unit tests (8 tests)
    ├── test_forecasting.py         # Random Forest forecasting unit tests (3 tests)
    ├── test_inventory.py           # Reorder & stock classification unit tests (9 tests)
    ├── test_supplier.py            # Supplier metrics & validation unit tests (15 tests)
    ├── test_analytics.py           # Analytics KPIs, filters & AppTest integration tests (8 tests)
    └── test_app.py                 # End-to-end Streamlit UI navigation tests (4 tests)
```

---

## Installation Instructions (Windows)

1. **Open PowerShell and navigate to the project directory**:
   ```powershell
   cd C:\Users\Gowri\AI_Supply_Chain_Forecasting
   ```

2. **Create a virtual environment (if not already present)**:
   ```powershell
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke `.\venv\Scripts\python.exe` directly.)*

4. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Running the Streamlit Application

With the virtual environment activated:

```powershell
streamlit run app.py
```

Or without activating the shell:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit will start a local server (typically at `http://localhost:8501`) and open the platform in your browser.

---

## Running All Tests

Run the complete automated test suite (unit tests + Streamlit `AppTest` integration tests):

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

*(With an activated virtual environment, `python -m unittest discover -s tests -v` also works.)*

---

## Sample Data Information

Both built-in sample datasets are **synthetic demo data** created solely for demonstration and automated testing, and are clearly labeled as synthetic in the UI:

1. **Synthetic Historical Sales Data (`data/sample_sales_data.csv`)**:
   - **Size**: 360 rows (3 products: `P001` Wireless Mouse, `P002` USB-C Docking Hub, `P003` Mechanical Keyboard; 120 daily records each).
   - **Required CSV Columns**: `Date`, `Product_ID`, `Product_Name`, `Sales`, `Current_Stock`, `Lead_Time`.
2. **Synthetic Supplier Delivery Data (`data/sample_supplier_data.csv`)**:
   - **Size**: 60 rows (6 suppliers: `SUP001`–`SUP006`, 10 orders per supplier).
   - **Required CSV Columns**: `Supplier_ID`, `Supplier_Name`, `Product_ID`, `Order_Date`, `Expected_Delivery_Date`, `Actual_Delivery_Date`, `Order_Quantity`, `Delivered_Quantity`.

Users can download either sample CSV directly from the UI or upload their own UTF-8 CSV files matching these schemas.

---

## Screenshots

> Add captured UI screenshots from your local Streamlit run here before final submission:

- **Overview & Data Upload**: `![Data Upload View](docs/screenshots/data_upload.png)` *(Placeholder)*
- **Demand Forecasting (Random Forest & MAE/RMSE)**: `![Demand Forecasting View](docs/screenshots/demand_forecasting.png)` *(Placeholder)*
- **Inventory Management & Shortage Alerts**: `![Inventory Management View](docs/screenshots/inventory_management.png)` *(Placeholder)*
- **Supplier Performance Analysis**: `![Supplier Performance View](docs/screenshots/supplier_performance.png)` *(Placeholder)*
- **Consolidated Analytics Dashboard**: `![Analytics Dashboard View](docs/screenshots/analytics_dashboard.png)` *(Placeholder)*

---

## Academic Documentation

Detailed specification and design documents are available in `docs/`:
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [Software Design Specification (SDS)](docs/SDS.md)

Jenkins CI automatically checks GitHub for code changes every 5 minutes.

Jenkins CI automatically checks GitHub for code changes every 5 minutes.
