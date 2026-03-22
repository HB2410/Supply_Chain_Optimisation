import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pmdarima as pm
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("Aggregated_Daily_Demand.csv")
df['Order_Date'] = pd.to_datetime(df['Order_Date'])

top_categories = df.groupby('Category Name')['Total_Daily_Demand'].sum().sort_values(ascending=False).index[:5]

results = []

for cat in top_categories:
    print(f"\n{'='*40}")
    print(f"--- SARIMA Pipeline for: {cat} ---")
    print(f"{'='*40}")
    
    cat_df = df[df['Category Name'] == cat].copy()
    cat_df.set_index('Order_Date', inplace=True)

    weekly_demand = cat_df['Total_Daily_Demand'].resample('W').sum()
    weekly_demand = weekly_demand[weekly_demand > 0] 

    if len(weekly_demand) < 110: 
        print(f"Skipping {cat}: Not enough data (needs > 110 weeks, has {len(weekly_demand)}).")
        continue

    train = weekly_demand.iloc[:-8]
    test = weekly_demand.iloc[-8:]

    adf_result = adfuller(train)
    print(f"ADF Statistic: {adf_result[0]:.4f} | p-value: {adf_result[1]:.4f}")
    if adf_result[1] > 0.05:
        print("Warning: Data is NOT stationary. The GridSearch will apply differencing (d > 0).")
    else:
        print("Success: Data is stationary.")

    print("Running GridSearch for optimal SARIMA parameters (this may take a minute):")
    try:
        sarima_model = pm.auto_arima(
            train,
            seasonal=True, m=52,        
            d=None, D=None,             
            start_p=0, start_q=0,
            max_p=3, max_q=3,
            start_P=0, start_Q=0,
            max_P=2, max_Q=2,
            information_criterion='aic',  
            trace=True,                  
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True                 
        )
    except Exception as e:
        print(f"GridSearch failed for {cat}. Error: {e}")
        continue

    best_model_name = str(sarima_model.summary().tables[0].data[1][1])
    print(f"\nBest Model Found: {best_model_name}")

    train_preds = sarima_model.predict_in_sample()
    test_preds = sarima_model.predict(n_periods=len(test))

    train_rmse = np.sqrt(mean_squared_error(train, train_preds))
    test_rmse = np.sqrt(mean_squared_error(test, test_preds))
    train_mae = mean_absolute_error(train, train_preds)
    test_mae = mean_absolute_error(test, test_preds)
    
    print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")

    residuals = sarima_model.resid()
    ljung_box_results = acorr_ljungbox(residuals, lags=[10])
    lb_pvalue = ljung_box_results['lb_pvalue'].iloc[0]

    print(f"Ljung-Box Test p-value: {lb_pvalue:.4f}")
    if lb_pvalue < 0.05:
        print("Failed: Residuals contain patterns. Assumptions NOT completely met.")
    else:
        print("Passed: Residuals are white noise. SARIMA assumptions hold true!")

    sarima_model.plot_diagnostics(figsize=(10, 8))
    clean_cat = cat.replace("/", "_").replace(" ", "_")
    plt.savefig(f'sarima_diagnostics_{clean_cat}.png', bbox_inches='tight')
    plt.close() 
    print(f"Saved diagnostic plot to sarima_diagnostics_{clean_cat}.png")

    results.append({
        'Category': cat,
        'Best_SARIMA_Model': best_model_name,
        'ADF_p_value': adf_result[1],
        'Ljung_Box_p_value': lb_pvalue,
        'Train_RMSE': train_rmse,
        'Test_RMSE': test_rmse,
        'Train_MAE': train_mae,
        'Test_MAE': test_mae
    })

results_df = pd.DataFrame(results)
results_df.to_csv('SARIMA_Forecasting_Metrics_All.csv', index=False)
print("\nPipeline execution complete! All metrics saved to SARIMA_Forecasting_Metrics_All.csv")