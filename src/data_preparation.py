"""
Data Preparation Module

This module handles fetching stock data from Yahoo Finance and cleaning it.
I'm using yfinance because it's free and has good historical data.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os


class DataPreparation:
    def __init__(self, tickers, start_date=None, end_date=None):
        """
        Initialize data preparation
        
        Args:
            tickers: List of stock ticker symbols
            start_date: Start date for data fetch (default: 5 years ago)
            end_date: End date for data fetch (default: today)
        """
        self.tickers = tickers
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.start_date = start_date or (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        self.data = {}
        
    def fetch_data(self):
        """Fetch OHLC data from Yahoo Finance"""
        print(f"Fetching data for {len(self.tickers)} stocks...")
        
        for ticker in self.tickers:
            try:
                stock = yf.Ticker(ticker)
                df = stock.history(start=self.start_date, end=self.end_date)
                
                if not df.empty:
                    self.data[ticker] = df
                    print(f"✓ {ticker}: {len(df)} records")
                else:
                    print(f"✗ {ticker}: No data available")
                    
            except Exception as e:
                print(f"✗ {ticker}: Error - {str(e)}")
        
        return self.data
    
    def clean_data(self):
        """Clean data: handle missing values, anomalies, and outliers"""
        print("\nCleaning data...")
        
        for ticker, df in self.data.items():
            initial_rows = len(df)
            
            # Remove duplicates if any
            df = df[~df.index.duplicated(keep='first')]
            
            # Handle missing values - forward fill then backward fill
            missing_before = df.isnull().sum().sum()
            df = df.fillna(method='ffill').fillna(method='bfill')  # ffill for time series data
            
            # Remove rows with zero or negative prices
            df = df[(df['Close'] > 0) & (df['Open'] > 0) & 
                   (df['High'] > 0) & (df['Low'] > 0)]
            
            # Detect and handle anomalies (price spikes > 50% in a day)
            df['price_change'] = df['Close'].pct_change()
            anomalies = (df['price_change'].abs() > 0.5).sum()
            
            if anomalies > 0:
                print(f"  {ticker}: Found {anomalies} anomalies")
                # Cap extreme changes
                df.loc[df['price_change'].abs() > 0.5, 'Close'] = np.nan
                df['Close'] = df['Close'].fillna(method='ffill')
            
            df = df.drop('price_change', axis=1)
            
            # Ensure proper datetime index
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            
            self.data[ticker] = df
            
            print(f"  {ticker}: {initial_rows} → {len(df)} rows, "
                  f"{missing_before} missing values handled")
        
        return self.data
    
    def save_data(self, output_dir='data/processed'):
        """Save cleaned data to CSV files"""
        os.makedirs(output_dir, exist_ok=True)
        
        for ticker, df in self.data.items():
            filepath = os.path.join(output_dir, f"{ticker}.csv")
            df.to_csv(filepath)
            print(f"Saved: {filepath}")
    
    def load_data(self, input_dir='data/processed'):
        """Load data from CSV files"""
        for ticker in self.tickers:
            filepath = os.path.join(input_dir, f"{ticker}.csv")
            if os.path.exists(filepath):
                self.data[ticker] = pd.read_csv(filepath, index_col=0, parse_dates=True)
        
        return self.data
    
    def get_summary(self):
        """Get summary statistics for all stocks"""
        summary = []
        
        for ticker, df in self.data.items():
            summary.append({
                'Ticker': ticker,
                'Records': len(df),
                'Start Date': df.index.min().strftime('%Y-%m-%d'),
                'End Date': df.index.max().strftime('%Y-%m-%d'),
                'Avg Close': f"${df['Close'].mean():.2f}",
                'Min Close': f"${df['Close'].min():.2f}",
                'Max Close': f"${df['Close'].max():.2f}"
            })
        
        return pd.DataFrame(summary)


if __name__ == "__main__":
    # Test the module
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    
    dp = DataPreparation(tickers)
    dp.fetch_data()
    dp.clean_data()
    dp.save_data()
    
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)
    print(dp.get_summary().to_string(index=False))
