"""
Data Download Script
Downloads stock market data and Iris dataset for PyCaret project
"""

import pandas as pd
import yfinance as yf
from sklearn.datasets import load_iris
import os

def download_stock_data():
    """Download stock market data from Yahoo Finance"""
    print("Downloading stock market data from Yahoo Finance...")
    
    # Download data for multiple stocks
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    start_date = '2020-01-01'
    end_date = '2024-12-31'
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Download and save stock data
    stock_data = {}
    for ticker in tickers:
        print(f"  Downloading {ticker}...")
        stock = yf.download(ticker, start=start_date, end=end_date, progress=False)
        stock_data[ticker] = stock
        stock.to_csv(f'data/{ticker}_stock_data.csv')
    
    # Create a combined dataset with features
    combined_data = []
    for ticker, data in stock_data.items():
        df = data.copy()
        df.reset_index(inplace=True)  # Reset index to get Date as a column
        df['Ticker'] = ticker
        df['Daily_Return'] = df['Close'].pct_change()
        df['Price_Change'] = df['Close'] - df['Open']
        df['High_Low_Ratio'] = df['High'] / df['Low']
        df['Volume_MA_5'] = df['Volume'].rolling(window=5).mean()
        df = df.dropna()
        combined_data.append(df)
    
    combined_df = pd.concat(combined_data, ignore_index=True)
    combined_df.to_csv('data/stock_market_data.csv', index=False)
    print(f"  Stock data saved to data/stock_market_data.csv ({len(combined_df)} rows)")
    
    return combined_df

def download_iris_data():
    """Download Iris dataset from sklearn"""
    print("Downloading Iris dataset from sklearn...")
    
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    df.to_csv('data/iris_data.csv', index=False)
    print(f"  Iris data saved to data/iris_data.csv ({len(df)} rows)")
    
    return df

if __name__ == "__main__":
    print("=" * 60)
    print("Data Download Script")
    print("=" * 60)
    
    stock_df = download_stock_data()
    iris_df = download_iris_data()
    
    print("\n" + "=" * 60)
    print("Data download complete!")
    print("=" * 60)
    print(f"\nStock Market Data Shape: {stock_df.shape}")
    print(f"Iris Data Shape: {iris_df.shape}")

