import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("Aggregated_Daily_Demand.csv")
df['Order_Date'] = pd.to_datetime(df['Order_Date'])

def create_time_features(data):
    data = data.sort_values('Order_Date').copy()
    data['dayofweek'] = data['Order_Date'].dt.dayofweek
    data['month'] = data['Order_Date'].dt.month
    data['day'] = data['Order_Date'].dt.day
    data['is_weekend'] = data['dayofweek'].isin([5, 6]).astype(int)
    
    for i in [1, 7, 14]:
        data[f'lag_{i}'] = data['Total_Daily_Demand'].shift(i)
        
    data['rolling_mean_7'] = data['Total_Daily_Demand'].shift(1).rolling(window=7).mean()
    
    data.dropna(inplace=True)
    return data

categories = df['Category Name'].unique()
results = []

for cat in categories:
    print(f"\n--- Processing Category: {cat} ---")
    cat_df = df[df['Category Name'] == cat]
    cat_df = create_time_features(cat_df)
    
    if len(cat_df) < 20:
        print(f"Not enough data for {cat}. Skipping.")
        continue
        
    train = cat_df.iloc[:-30]
    test = cat_df.iloc[-30:]
    
    features = [c for c in cat_df.columns if c not in ['Order_Date', 'Category Name', 'Total_Daily_Demand']]
    X_train, y_train = train[features], train['Total_Daily_Demand']
    X_test, y_test = test[features], test['Total_Daily_Demand']
    
    tscv = TimeSeriesSplit(n_splits=3)
    
    param_grid = {
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [50, 100],
        'reg_alpha': [0.1, 1.0],  
        'reg_lambda': [0.1, 1.0]  
    }
    
    xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
    grid_search = GridSearchCV(
        estimator=xgb_model, 
        param_grid=param_grid, 
        cv=tscv, 
        scoring='neg_mean_absolute_error', 
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    print(f"Best Params: {grid_search.best_params_}")
    print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
    
    results.append({
        'Category': cat,
        'Best_Params': str(grid_search.best_params_),
        'Train_RMSE': train_rmse,
        'Test_RMSE': test_rmse,
        'Train_MAE': train_mae,
        'Test_MAE': test_mae
    })
    
    explainer = shap.Explainer(best_model)
    shap_values = explainer(X_train)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_train, show=False)
    plt.title(f"SHAP Feature Importance: {cat}")
    
    clean_cat = cat.replace("/", "_").replace(" ", "_")
    plt.savefig(f'shap_summary_{clean_cat}.png', bbox_inches='tight')
    plt.close()

results_df = pd.DataFrame(results)
results_df.to_csv('Final_XGBoost_Metrics.csv', index=False)
print("\nPipeline complete! All metrics saved to Final_XGBoost_Metrics.csv")