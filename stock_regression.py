"""
PyCaret Regression Example: Stock Market Data
Predicts stock closing price based on market features
"""

import pandas as pd
from pycaret.regression import *

def main():
    print("=" * 60)
    print("Stock Market Regression with PyCaret")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading stock market data...")
    data = pd.read_csv('data/stock_market_data.csv')
    print(f"   Dataset shape: {data.shape}")
    print(f"   Columns: {list(data.columns)}")
    
    # Prepare data for regression
    # We'll predict Close price based on other features
    print("\n2. Preparing data for regression...")
    regression_data = data.copy()
    
    # Select features for regression
    feature_cols = ['Open', 'High', 'Low', 'Volume', 'Daily_Return', 
                    'Price_Change', 'High_Low_Ratio', 'Volume_MA_5']
    
    # Create target variable (next day's closing price)
    # Sort by Ticker and Date if Date column exists, otherwise just by Ticker
    if 'Date' in regression_data.columns:
        regression_data = regression_data.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    else:
        regression_data = regression_data.sort_values('Ticker').reset_index(drop=True)
    
    regression_data['Next_Close'] = regression_data.groupby('Ticker')['Close'].shift(-1)
    regression_data = regression_data.dropna()
    
    # Select relevant columns
    model_data = regression_data[feature_cols + ['Next_Close']].copy()
    
    print(f"   Prepared dataset shape: {model_data.shape}")
    print(f"   Features: {feature_cols}")
    print(f"   Target: Next_Close (next day's closing price)")
    
    # Initialize PyCaret
    print("\n3. Setting up PyCaret regression environment...")
    reg = setup(
        data=model_data,
        target='Next_Close',
        train_size=0.8,
        session_id=42,
        silent=True,
        verbose=False,
        normalize=True,
        transformation=True
    )
    
    # Compare models
    print("\n4. Comparing regression models...")
    best_models = compare_models(
        include=['lr', 'ridge', 'lasso', 'rf', 'gbr', 'xgboost', 'lightgbm'],
        sort='R2',
        n_select=3,
        verbose=False
    )
    
    # Create and tune best model
    print("\n5. Creating and tuning the best model...")
    if isinstance(best_models, list):
        best_model = best_models[0]
    else:
        best_model = best_models
    
    tuned_model = tune_model(best_model, verbose=False)
    
    # Evaluate model
    print("\n6. Evaluating model performance...")
    evaluate_model(tuned_model)
    
    # Finalize model
    print("\n7. Finalizing model...")
    final_model = finalize_model(tuned_model)
    
    # Save model
    print("\n8. Saving model...")
    save_model(final_model, 'models/stock_regressor')
    print("   Model saved to models/stock_regressor.pkl")
    
    # Make predictions on sample data
    print("\n9. Making sample predictions...")
    sample_data = model_data.tail(20)
    predictions = predict_model(final_model, sample_data)
    print("\n   Sample predictions (showing first 5):")
    display_cols = ['Next_Close', 'prediction_label']
    print(predictions[display_cols].head().to_string())
    
    # Calculate error metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae = mean_absolute_error(predictions['Next_Close'], predictions['prediction_label'])
    rmse = mean_squared_error(predictions['Next_Close'], predictions['prediction_label'], squared=False)
    r2 = r2_score(predictions['Next_Close'], predictions['prediction_label'])
    
    print(f"\n   Sample Prediction Metrics:")
    print(f"   MAE: ${mae:.2f}")
    print(f"   RMSE: ${rmse:.2f}")
    print(f"   R²: {r2:.4f}")
    
    print("\n" + "=" * 60)
    print("Regression complete!")
    print("=" * 60)

if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    main()

