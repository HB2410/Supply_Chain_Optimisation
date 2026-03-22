# Supply Chain Management (SCM) Demand Forecasting

This repository contains Python scripts for analyzing supply chain data, forecasting product demand using machine learning and statistical models, and simulating optimal inventory strategies.

## Project Structure

- **`final.py`**
  - Reads the raw dataset (`DataCoSupplyChainDataset.csv`).
  - Aggregates the total order item quantity by date and category.
  - Generates `Aggregated_Daily_Demand.csv`.

- **`optimise.py`**
  - Acts as an inventory optimization simulation.
  - Calculates the **Economic Order Quantity (EOQ)** and **Reorder Point (ROP)** for different product categories.
  - Compares an optimized strategy against a naive baseline strategy (ordering fixed quantities weekly).
  - Outputs cost savings and summary metrics to `Optimization_Simulation_Results.csv`.

- **`predict.py`**
  - Implements **XGBoost** regression to forecast daily demand.
  - Constructs time-series features (lags, rolling means, day/month properties).
  - Uses `GridSearchCV` and `TimeSeriesSplit` to find the best XGBoost hyperparameters for each category.
  - Generates SHAP summary plots (`shap_summary_*.png`) for feature importance.
  - Outputs evaluation metrics (RMSE, MAE) and optimal parameters to `Final_XGBoost_Metrics.csv`.

- **`predict1.py`**
  - Implements **SARIMA** (Seasonal AutoRegressive Integrated Moving Average) modeling via `pmdarima`.
  - Analyzes top product categories by weekly demand.
  - Performs the Augmented Dickey-Fuller (ADF) test for stationarity and Ljung-Box test on residuals.
  - Plots and saves diagnostic charts (`sarima_diagnostics_*.png`).
  - Outputs optimal SARIMA metrics to `SARIMA_Forecasting_Metrics_All.csv`.

## Setup and Installation

1. Make sure you have Python 3.8+ installed.
2. Install the necessary packages using `pip`:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

To run the pipeline from start to finish, execute the scripts in the following order:

1. **Preprocess Data**
   ```bash
   python final.py
   ```
2. **Run Inventory Optimization Simulation**
   ```bash
   python optimise.py
   ```
3. **Run XGBoost Forecasting**
   ```bash
   python predict.py
   ```
4. **Run SARIMA Time-Series Forecasting**
   ```bash
   python predict1.py
   ```

## Output Files

*   `Aggregated_Daily_Demand.csv` - The aggregated historical daily demand data.
*   `Optimization_Simulation_Results.csv` - Comparisons showing savings percentages of EOQ/ROP vs Naive.
*   `Final_XGBoost_Metrics.csv` - XGBoost hyperparameter search results and test accuracy.
*   `SARIMA_Forecasting_Metrics_All.csv` - Optimal SARIMA parameters and evaluation metric tests per category.
*   `*.png` files - SHAP summary dependencies and SARIMA residual diagnostics plots.
