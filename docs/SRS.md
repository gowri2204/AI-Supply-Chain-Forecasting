# Software Requirements Specification (SRS)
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

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional, non-functional, hardware, software, and operational requirements for the **AI-Powered Supply Chain Demand Forecasting and Optimization Platform** as implemented in the working prototype. It serves as an engineering reference for academic evaluation, maintenance, and future enhancements.

### 1.2 Scope of Document
This specification reflects the actual implemented codebase in `app.py`, `modules/`, `data/`, and `tests/`. Planned capabilities that are not yet implemented (such as ARIMA and XGBoost forecasting models) are explicitly identified as future work rather than active features.

### 1.3 Definitions and Acronyms
- **ABL 1**: Activity-Based Learning 1 (academic micro-project framework).
- **CSV**: Comma-Separated Values tabular file format.
- **KPI**: Key Performance Indicator.
- **MAE**: Mean Absolute Error.
- **RF**: Random Forest (`RandomForestRegressor` from scikit-learn).
- **RMSE**: Root Mean Squared Error.
- **SRS / SDS**: Software Requirements Specification / Software Design Specification.
- **UI**: User Interface (built with Streamlit).

---

## 2. Problem Statement
Small and mid-sized supply chain operations frequently rely on static spreadsheets and manual heuristics to estimate future product demand, monitor inventory levels, and evaluate supplier reliability. This approach creates four recurring operational problems:
1. **Inaccurate Demand Visibility**: Manual averages fail to capture weekly seasonality and calendar patterns, causing overstocking or stockouts.
2. **Reactive Replenishment**: Without automated lead-time demand and safety-stock calculations, low-stock risks are discovered only after shortages occur.
3. **Opaque Supplier Reliability**: Delayed deliveries and partial order fulfillments are rarely quantified consistently across suppliers.
4. **Fragmented Reporting**: Sales, inventory, and supplier records reside in separate sheets without unified filtering or visual KPI tracking.

---

## 3. Project Objectives
1. Provide an interactive web prototype using **Streamlit** and **Plotly** for end-to-end supply chain analytics.
2. Support both built-in **synthetic demo datasets** (clearly labeled as synthetic) and **user-uploaded UTF-8 CSV datasets** with strict schema validation.
3. Implement machine learning demand forecasting using scikit-learn's **Random Forest Regressor** on calendar features, evaluated with **MAE** and **RMSE**, to predict the next **7 days** of demand.
4. Automate **inventory shortage detection** (`Critical Stock`, `Low Stock`, `Healthy Stock`), safety-stock sizing, and **reorder quantity recommendations**.
5. Quantify **supplier delivery performance** using on-time delivery rate, delayed order counts, average delivery time, average delay in days, and fulfillment rate.
6. Deliver a consolidated **Analytics Dashboard** with interactive **Product**, **Supplier**, and **Date Range** filters that reuses session data consistently across modules.
7. Maintain high code reliability through automated unit tests and Streamlit `AppTest` integration tests.

---

## 4. Scope of the Project

### 4.1 In-Scope (Implemented Capabilities)
- **Overview Module**: Displays project scope, active vs. planned module status (`IMPLEMENTED_MODULES`), and platform summary.
- **Data Upload Module**: Loads or downloads synthetic demo historical sales data (`data/sample_sales_data.csv`) and uploads/validates custom historical sales CSV files.
- **Demand Forecasting Module**: Trains a `RandomForestRegressor` per product using 5 calendar features, computes test-set **MAE** and **RMSE**, forecasts the next 7 days, and exports forecast CSVs.
- **Inventory Management Module**: Combines 7-day forecasted daily demand with product `Lead_Time`, `Current_Stock`, and configurable `Safety Stock (%)` to classify stock health, raise Critical/Low alerts, and export reorder recommendation CSVs.
- **Supplier Performance Module**: Loads or downloads synthetic demo supplier delivery data (`data/sample_supplier_data.csv`), uploads/validates custom supplier CSVs, computes supply-base and per-supplier reliability/fulfillment metrics, and provides an individual supplier inspector.
- **Analytics Dashboard Module**: Aggregates KPIs and interactive Plotly visualizations across Demand, Inventory, and Supplier analytics with Product, Supplier, and Date Range filters.

### 4.2 Out-of-Scope (Planned / Not Implemented)
- **Additional Forecasting Algorithms**: ARIMA (`statsmodels`) and XGBoost (`xgboost`) are noted as **planned future work** only; they are not implemented in the current source code or included in `requirements.txt`.
- **Persistent Database & Model Storage**: No SQL/NoSQL database is used; `models/` currently contains only `.gitkeep`, and models are trained in-memory on demand.
- **Authentication & External Integrations**: No user login, role-based access control (RBAC), REST APIs, or live ERP/WMS connectors exist.

---

## 5. Existing System
In traditional or manual spreadsheet workflows:
- Historical sales, stock balances, and supplier delivery logs are maintained in disconnected CSV or Excel files.
- Demand forecasts rely on manual moving averages or subjective judgment without quantitative error tracking (`MAE`, `RMSE`).
- Reorder decisions do not dynamically incorporate predicted demand over supplier lead times.
- Supplier evaluation is performed manually by scanning delivery dates rather than computing standardized on-time and fulfillment rates.
- Visual trend analysis requires manual chart creation that does not dynamically update when new CSV files are loaded.

---

## 6. Proposed System
The proposed system is a modular Python web application launched via `streamlit run app.py`:
- **Interactive Multi-Module UI**: Sidebar radio navigation connects six implemented views (`Overview`, `Data Upload`, `Demand Forecasting`, `Inventory Management`, `Supplier Performance`, and `Analytics Dashboard`).
- **Clear Separation of Synthetic vs. Real Data**: Built-in synthetic datasets (`sample_sales_data.csv` with 3 products over 120 days; `sample_supplier_data.csv` with 6 suppliers and 60 orders) are generated reproducibly for demonstration and explicitly labeled in the UI. Users can replace them at any time by uploading their own CSV files.
- **Automated ML & Optimization Pipeline**: A chronological train/test split evaluates Random Forest accuracy (`MAE`, `RMSE`), while a full-series fit generates 7-day demand forecasts that feed directly into inventory safety-stock and reorder calculations.
- **Unified Session State**: Active datasets stored in `st.session_state` (`sales_df`, `supplier_df`) synchronize automatically across Demand Forecasting, Inventory Management, Supplier Performance, and the Analytics Dashboard.

---

## 7. Functional Requirements

### FR-1: Application Navigation and Overview
- **FR-1.1**: The system shall provide sidebar radio navigation across all defined modules (`Overview`, `Data Upload`, `Demand Forecasting`, `Inventory Management`, `Supplier Performance`, `Analytics Dashboard`).
- **FR-1.2**: The Overview view shall list each module along with its implementation status (`Implemented` or `Planned`).

### FR-2: Historical Sales Data Upload and Validation
- **FR-2.1**: Users shall be able to load the built-in synthetic demo sales dataset (`data/sample_sales_data.csv`) or download it as a CSV file.
- **FR-2.2**: Users shall be able to upload a UTF-8 CSV file containing the required columns: `Date`, `Product_ID`, `Product_Name`, `Sales`, `Current_Stock`, and `Lead_Time`.
- **FR-2.3**: The system shall reject empty files, unparseable CSVs, non-UTF-8 files, missing required columns, invalid dates, blank product identifiers, and non-numeric or negative values in `Sales`, `Current_Stock`, or `Lead_Time` by raising `DataValidationError` and displaying an error banner.
- **FR-2.4**: The system shall detect duplicate `(Product_ID, Date)` rows, issue a warning, and aggregate daily sales (`sum`), stock (`last`), and lead time (`mean`) per product.
- **FR-2.5**: The system shall clearly label when synthetic demo data is active and display dataset preview metrics (`Total Rows`, `Unique Products`, `Start Date`, `End Date`) and a per-product summary table.

### FR-3: Demand Forecasting (Random Forest Regressor)
- **FR-3.1**: The system shall allow users to select a product from the active sales dataset and configure `Test Split (%)` (15%–35%, default 20%) and `Random Forest Trees` (50–300, default 100).
- **FR-3.2**: The system shall engineer 5 calendar features from `Date`: `month`, `day`, `day_of_week`, `day_of_year`, and `is_weekend`.
- **FR-3.3**: The system shall require at least `MIN_RECORDS_FOR_FORECAST = 10` daily records for a product, raising `ForecastingError` otherwise.
- **FR-3.4**: The system shall perform a chronological train/test split, compute **MAE** and **RMSE** on the test split, and retrain on the full historical series to predict the next **7 days** (clipped to `>= 0`).
- **FR-3.5**: The system shall render interactive Plotly charts for Historical Sales, Actual vs. Predicted Demand, and Next 7-Day Forecast, plus a CSV download for the 7-day forecast.

### FR-4: Inventory Management and Reorder Recommendations
- **FR-4.1**: Users shall be able to configure `Safety Stock (%)` (0%–100% in UI; validated 0%–200% in `modules/inventory.py`, default 20%), `Forecast Test Split (%)`, and `Random Forest Trees`.
- **FR-4.2**: For each valid product, the system shall compute `Estimated_Daily_Demand` (mean of the 7-day Random Forest forecast), `Lead_Time_Demand`, `Safety_Stock`, `Reorder_Point`, and `Reorder_Quantity`.
- **FR-4.3**: The system shall classify each product as `Critical Stock`, `Low Stock`, or `Healthy Stock`, sorting critical items first.
- **FR-4.4**: The system shall display summary KPIs (`Total Products`, `Critical Stock`, `Low Stock`, `Healthy Stock`, `Total Reorder Qty`), surface Critical and Low stock alert banners, plot Current Stock vs. Estimated Lead-Time Demand, and allow CSV export of reorder recommendations.

### FR-5: Supplier Performance Analysis
- **FR-5.1**: The system shall provide a synthetic demo supplier dataset (`data/sample_supplier_data.csv`) with at least 5 suppliers (6 suppliers, 10 orders each) and clearly label it as synthetic demo data.
- **FR-5.2**: Users shall be able to load/download the synthetic supplier CSV or upload a custom UTF-8 CSV containing `Supplier_ID`, `Supplier_Name`, `Product_ID`, `Order_Date`, `Expected_Delivery_Date`, `Actual_Delivery_Date`, `Order_Quantity`, and `Delivered_Quantity`.
- **FR-5.3**: The system shall validate non-empty identifiers, valid dates, chronological constraints (`Expected_Delivery_Date >= Order_Date` and `Actual_Delivery_Date >= Order_Date`), `Order_Quantity > 0`, and `Delivered_Quantity >= 0`, raising `SupplierError` on violations and warning on over-deliveries or inconsistent supplier names.
- **FR-5.4**: An order shall be classified as on time when `Actual_Delivery_Date <= Expected_Delivery_Date`, and delayed otherwise.
- **FR-5.5**: The system shall compute supply-base and per-supplier `Total_Orders`, `On_Time_Orders`, `Delayed_Orders`, `On_Time_Delivery_Rate_Pct`, `Avg_Delivery_Time_Days`, `Avg_Delay_Days`, and `Fulfillment_Rate_Pct`.
- **FR-5.6**: The system shall display interactive Plotly charts for supplier rate comparison, on-time vs. delayed deliveries, and average delivery time, plus a supplier selector to inspect individual supplier metrics, order timeline chart, and order history table.

### FR-6: Analytics Dashboard
- **FR-6.1**: The dashboard shall read active `sales_df` and `supplier_df` directly from `st.session_state` and reflect updates immediately when new CSVs are uploaded.
- **FR-6.2**: When either dataset is missing from `st.session_state`, the dashboard shall prompt the user gracefully without inventing metrics and offer quick-load buttons for synthetic demo data.
- **FR-6.3**: The dashboard shall provide interactive filters for **Product**, **Supplier**, **Date Range**, **Safety Stock (%)**, and an option to apply the Product filter to supplier orders.
- **FR-6.4**: The dashboard shall display the 10 KPI Summary metrics across Demand, Inventory, and Suppliers (`N/A` if unavailable under current filters), along with Demand Analytics, Inventory Analytics, and Supplier Analytics Plotly charts and shortage alerts.

---

## 8. Non-Functional Requirements

- **NFR-1 (Usability)**: The UI uses Streamlit `layout="wide"`, clear section headings, metric cards, contextual warnings/errors, and methodology expanders explaining formulas.
- **NFR-2 (Interactivity & Visualization)**: All charts are rendered using Plotly (`plotly.graph_objects.Figure`) with hover tooltips, responsive container widths (`width="stretch"`), and consistent color encoding (e.g., green `#2ca02c` for healthy/on-time, orange `#ff7f0e` for low/forecast, red `#d62728` for critical/delayed).
- **NFR-3 (Reliability & Data Validation)**: Invalid inputs never fail silently; custom domain exceptions (`DataValidationError`, `ForecastingError`, `InventoryError`, `SupplierError`) are caught in `modules/views.py` and surfaced cleanly via `st.error` or `st.warning`.
- **NFR-4 (Modularity & Reusability)**: Domain logic (`data_handler.py`, `forecasting.py`, `inventory.py`, `supplier.py`, `analytics.py`) is strictly separated from visualization (`charts.py`) and UI presentation (`views.py`, `app.py`). `analytics.py` reuses existing calculations rather than duplicating them.
- **NFR-5 (Testability & Determinism)**: Random Forest models default to `random_state=42`, and synthetic generators accept deterministic `seed` and `end_date` arguments, enabling reproducible automated testing (47 passing unit and `AppTest` integration tests).

---

## 9. Hardware Requirements

| Component | Minimum Requirement | Recommended Specification |
| :--- | :--- | :--- |
| **Processor (CPU)** | Dual-core x86_64 CPU (2.0 GHz+) | Quad-core CPU (2.5 GHz+) |
| **Memory (RAM)** | 4 GB RAM | 8 GB RAM or higher |
| **Storage** | 500 MB free disk space (for Python environment, packages, and CSVs) | 2 GB free SSD space |
| **Display** | 1280 × 720 resolution | 1920 × 1080 resolution (optimal for wide-layout Plotly dashboards) |

---

## 10. Software Requirements

Verified from `requirements.txt` and the active project virtual environment (`venv`):

| Software / Package | Observed Version / Requirement | Purpose in Project |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (compatible with Linux/macOS) | Host execution environment |
| **Python** | 3.11.9 | Core programming language |
| **Streamlit** | 1.68.0 | Web UI framework, session state, CSV upload/download, `AppTest` |
| **Plotly** | 7.2.0 | Interactive charts (`plotly.graph_objects`) |
| **Pandas** | 3.1.2 | Tabular data loading, cleaning, grouping, date handling |
| **NumPy** | 2.4.6 | Numerical arrays, clipping, synthetic random generation |
| **Scikit-learn** | 1.9.1 | `RandomForestRegressor`, `mean_absolute_error`, `mean_squared_error` |
| **unittest** | Python Standard Library | Automated unit and integration test runner |

*(Note: ARIMA/`statsmodels` and XGBoost/`xgboost` are planned future enhancements and are not installed as active dependencies in `requirements.txt`.)*

---

## 11. User Characteristics
- **Supply Chain / Demand Analyst**: Uploads historical sales CSVs, inspects trends, adjusts train/test split and Random Forest tree counts, and downloads 7-day forecasts.
- **Inventory Planner**: Reviews Critical and Low stock alerts, adjusts safety-stock buffer percentage, and downloads recommended reorder quantity CSVs.
- **Procurement / Vendor Manager**: Uploads supplier delivery records, monitors overall and vendor-specific on-time delivery and fulfillment rates, and inspects delayed orders.
- **Academic Reviewer / Student**: Uses the built-in synthetic demo datasets and Analytics Dashboard filters to demonstrate end-to-end functionality without needing external proprietary data.

---

## 12. System Constraints
1. **No Persistent Database**: All uploaded datasets and computed outputs exist only in `st.session_state` for the active browser session; refreshing or restarting the Streamlit server clears uploaded session data (though sample CSVs remain in `data/`).
2. **Minimum History Length**: Demand forecasting and inventory optimization require at least **10 daily records per product** (`MIN_RECORDS_FOR_FORECAST = 10`). Synthetic sales generation requires at least **14 days** (`num_days >= 14`).
3. **CSV Encoding & Schema**: Uploaded files must be UTF-8 comma-separated CSVs containing exact required column headers.
4. **Synchronous Execution**: Model training runs synchronously per render for each selected product using `RandomForestRegressor`, which assumes small-to-medium CSV datasets suitable for single-machine academic prototyping.
5. **Single-User Local Prototype**: No authentication, authorization, or concurrent multi-tenant storage is provided.

---

## 13. Assumptions and Dependencies
- **Data Accuracy Assumption**: Uploaded `Date` / `Order_Date` values are assumed to be accurate chronological timestamps, and `Current_Stock` and `Lead_Time` on the latest chronological record per product reflect current operational state.
- **Demand Independence Assumption**: Each product's demand is forecasted independently using its own daily series and calendar features without cross-SKU promotional or macroeconomic regressors.
- **Package Dependencies**: Application execution depends on the active packages declared in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `streamlit`, and `plotly`).
- **Browser Support**: Rendering interactive Plotly visualizations and Streamlit widgets assumes a modern JavaScript-enabled web browser.
