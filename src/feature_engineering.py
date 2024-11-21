"""
Feature Engineering Module

Creates technical indicators and other features for the ML models.
Based on common trading indicators I researched online.
"""

import pandas as pd
import numpy as np


class FeatureEngineering:
    def __init__(self, data_dict):
        """
        Initialize feature engineering
        
        Args:
            data_dict: Dictionary of {ticker: DataFrame}
        """
        self.data = data_dict
        self.features = {}
    
    def create_lagged_features(self, df, lags=[1, 2, 3, 5, 10]):
        """Create lagged price and return features"""
        # Lagged features help capture temporal dependencies
        for lag in lags:
            df[f'close_lag_{lag}'] = df['Close'].shift(lag)
            df[f'return_lag_{lag}'] = df['Close'].pct_change(lag)
        
        return df
    
    def create_rolling_features(self, df, windows=[5, 10, 20, 50]):
        """Create rolling statistics features"""
        for window in windows:
            # Rolling mean
            df[f'ma_{window}'] = df['Close'].rolling(window=window).mean()
            
            # Rolling standard deviation
            df[f'std_{window}'] = df['Close'].rolling(window=window).std()
            
            # Rolling min/max
            df[f'min_{window}'] = df['Close'].rolling(window=window).min()
            df[f'max_{window}'] = df['Close'].rolling(window=window).max()
        
        return df
    
    def create_technical_indicators(self, df):
        """Create technical analysis indicators"""
        # RSI (Relative Strength Index) - measures momentum
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD (Moving Average Convergence Divergence) - popular trading indicator
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()  # Fast EMA
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()  # Slow EMA
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()  # Signal line
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(window=20).mean()
        df['bb_std'] = df['Close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (df['bb_std'] * 2)
        df['bb_lower'] = df['bb_middle'] - (df['bb_std'] * 2)
        df['bb_width'] = df['bb_upper'] - df['bb_lower']
        
        # Price position relative to Bollinger Bands
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def create_volume_features(self, df):
        """Create volume-based features"""
        # Volume changes
        df['volume_change'] = df['Volume'].pct_change()
        df['volume_ma_5'] = df['Volume'].rolling(window=5).mean()
        df['volume_ma_20'] = df['Volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_ma_20']
        
        # Price-volume relationship
        df['price_volume'] = df['Close'] * df['Volume']
        
        return df
    
    def create_price_features(self, df):
        """Create price-based features"""
        # Daily returns
        df['daily_return'] = df['Close'].pct_change()
        
        # High-Low range
        df['hl_range'] = df['High'] - df['Low']
        df['hl_pct'] = (df['High'] - df['Low']) / df['Close']
        
        # Open-Close relationship
        df['oc_change'] = df['Close'] - df['Open']
        df['oc_pct'] = (df['Close'] - df['Open']) / df['Open']
        
        # Intraday position
        df['intraday_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
        
        return df
    
    def create_time_features(self, df):
        """Create time-based features"""
        # Convert index to datetime if not already
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        df['day_of_week'] = df.index.dayofweek
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        df['day_of_month'] = df.index.day
        df['week_of_year'] = df.index.isocalendar().week.values
        
        return df
    
    def create_all_features(self, ticker):
        """Create all features for a given ticker"""
        df = self.data[ticker].copy()
        
        print(f"Creating features for {ticker}...")
        
        # Apply all feature engineering methods
        df = self.create_price_features(df)
        df = self.create_volume_features(df)
        df = self.create_lagged_features(df)
        df = self.create_rolling_features(df)
        df = self.create_technical_indicators(df)
        df = self.create_time_features(df)
        
        # Drop rows with NaN values (from rolling/lagged features)
        initial_rows = len(df)
        df = df.dropna()
        
        print(f"  Features created: {len(df.columns)} columns")
        print(f"  Rows: {initial_rows} → {len(df)} (after removing NaN)")
        
        self.features[ticker] = df
        
        return df
    
    def create_features_for_all(self):
        """Create features for all stocks"""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60 + "\n")
        
        for ticker in self.data.keys():
            self.create_all_features(ticker)
        
        return self.features
    
    def get_feature_importance_data(self, ticker, target='Close'):
        """Prepare data for feature importance analysis"""
        df = self.features[ticker].copy()
        
        # Separate features and target
        feature_cols = [col for col in df.columns if col not in 
                       ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']]
        
        X = df[feature_cols]
        y = df[target]
        
        return X, y, feature_cols
    
    def save_features(self, output_dir='data/features'):
        """Save engineered features to CSV"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for ticker, df in self.features.items():
            filepath = os.path.join(output_dir, f"{ticker}_features.csv")
            df.to_csv(filepath)
            print(f"Saved: {filepath}")


if __name__ == "__main__":
    from data_preparation import DataPreparation
    
    tickers = ['AAPL', 'MSFT']
    dp = DataPreparation(tickers)
    data = dp.load_data()
    
    fe = FeatureEngineering(data)
    features = fe.create_features_for_all()
    fe.save_features()
    
    # Show sample
    print("\nSample features for AAPL:")
    print(features['AAPL'].head())
