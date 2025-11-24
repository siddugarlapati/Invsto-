"""
Modeling Module

Implements ARIMA for time series and XGBoost for ML prediction.
ARIMA is good for capturing temporal patterns, XGBoost handles non-linear relationships.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class ARIMAModel:
    def __init__(self, data, ticker):
        """
        Initialize ARIMA model
        
        Args:
            data: Time series data (pandas Series or DataFrame)
            ticker: Stock ticker symbol
        """
        self.ticker = ticker
        self.data = data['Close'] if isinstance(data, pd.DataFrame) else data
        self.model = None
        self.forecast = None
        self.best_order = None
    
    def check_stationarity(self):
        """Check if series is stationary using ADF test"""
        result = adfuller(self.data.dropna())
        
        print(f"\n{self.ticker} - Stationarity Test (ADF):")
        print(f"  ADF Statistic: {result[0]:.4f}")
        print(f"  p-value: {result[1]:.4f}")
        print(f"  Critical Values: {result[4]}")
        
        if result[1] <= 0.05:
            print("  → Series is STATIONARY")
            return True
        else:
            print("  → Series is NON-STATIONARY (differencing needed)")
            return False
    
    def plot_acf_pacf(self, output_dir='reports/figures'):
        """Plot ACF and PACF for parameter selection"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        plot_acf(self.data.dropna(), lags=40, ax=axes[0])
        axes[0].set_title(f'{self.ticker} - Autocorrelation Function (ACF)')
        
        plot_pacf(self.data.dropna(), lags=40, ax=axes[1])
        axes[1].set_title(f'{self.ticker} - Partial Autocorrelation Function (PACF)')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{self.ticker}_acf_pacf.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.ticker}_acf_pacf.png")
        plt.close()
    
    def find_best_order(self, p_range=range(0, 4), d_range=range(0, 3), q_range=range(0, 4)):
        """Find optimal ARIMA parameters using grid search"""
        print(f"\n{self.ticker} - Finding optimal ARIMA parameters...")
        
        best_aic = np.inf
        best_order = None
        
        # Try different combinations and pick the one with lowest AIC
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = ARIMA(self.data, order=(p, d, q))
                        fitted = model.fit()
                        
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        # Some combinations don't converge, skip them
                        continue
        
        self.best_order = best_order
        print(f"  Best order: {best_order} (AIC: {best_aic:.2f})")
        
        return best_order
    
    def fit(self, order=None):
        """Fit ARIMA model"""
        if order is None:
            order = self.best_order or self.find_best_order()
        
        print(f"\n{self.ticker} - Fitting ARIMA{order}...")
        
        self.model = ARIMA(self.data, order=order)
        self.fitted_model = self.model.fit()
        
        print(f"  AIC: {self.fitted_model.aic:.2f}")
        print(f"  BIC: {self.fitted_model.bic:.2f}")
        
        return self.fitted_model
    
    def forecast(self, steps=30):
        """Generate forecast"""
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        forecast_result = self.fitted_model.forecast(steps=steps)
        
        # Get confidence intervals
        forecast_df = self.fitted_model.get_forecast(steps=steps).summary_frame()
        
        self.forecast = forecast_df
        
        return forecast_df
    
    def plot_forecast(self, steps=30, output_dir='reports/figures'):
        """Plot actual vs forecast"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.forecast is None:
            self.forecast(steps)
        
        plt.figure(figsize=(14, 6))
        
        # Plot historical data
        plt.plot(self.data.index[-200:], self.data.values[-200:], 
                label='Historical', linewidth=2, color='#2E86AB')
        
        # Plot forecast
        forecast_index = pd.date_range(start=self.data.index[-1], periods=steps+1, freq='D')[1:]
        plt.plot(forecast_index, self.forecast['mean'], 
                label='Forecast', linewidth=2, color='#F18F01', linestyle='--')
        
        # Plot confidence intervals
        plt.fill_between(forecast_index, 
                        self.forecast['mean_ci_lower'], 
                        self.forecast['mean_ci_upper'],
                        alpha=0.3, color='#F18F01', label='95% Confidence Interval')
        
        plt.title(f'{self.ticker} - ARIMA Forecast', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{self.ticker}_arima_forecast.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.ticker}_arima_forecast.png")
        plt.close()


class GradientBoostingModel:
    def __init__(self, X, y, ticker):
        """
        Initialize Gradient Boosting model
        
        Args:
            X: Feature matrix
            y: Target variable
            ticker: Stock ticker symbol
        """
        self.ticker = ticker
        self.X = X
        self.y = y
        self.model = None
        self.scaler = StandardScaler()
        self.predictions = None
    
    def prepare_data(self, test_size=0.2):
        """Split and scale data"""
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, shuffle=False
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\n{self.ticker} - Data prepared:")
        print(f"  Training samples: {len(self.X_train)}")
        print(f"  Testing samples: {len(self.X_test)}")
        print(f"  Features: {self.X_train.shape[1]}")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def fit(self, params=None):
        """Fit XGBoost model"""
        if params is None:
            # Default parameters - tuned these based on initial experiments
            params = {
                'objective': 'reg:squarederror',
                'max_depth': 6,  # Not too deep to avoid overfitting
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42  # For reproducibility
            }
        
        print(f"\n{self.ticker} - Training XGBoost model...")
        
        self.model = xgb.XGBRegressor(**params)
        self.model.fit(self.X_train_scaled, self.y_train,
                      eval_set=[(self.X_test_scaled, self.y_test)],
                      verbose=False)
        
        print("  ✓ Model trained successfully")
        
        return self.model
    
    def optimize_hyperparameters(self):
        """Optimize hyperparameters using grid search"""
        print(f"\n{self.ticker} - Optimizing hyperparameters...")
        
        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [50, 100, 200],
            'subsample': [0.8, 1.0]
        }
        
        xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        
        grid_search = GridSearchCV(xgb_model, param_grid, cv=3, 
                                  scoring='neg_mean_squared_error', n_jobs=-1)
        grid_search.fit(self.X_train_scaled, self.y_train)
        
        print(f"  Best parameters: {grid_search.best_params_}")
        
        self.model = grid_search.best_estimator_
        
        return grid_search.best_params_
    
    def predict(self):
        """Generate predictions"""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        self.predictions = self.model.predict(self.X_test_scaled)
        
        return self.predictions
    
    def plot_feature_importance(self, top_n=20, output_dir='reports/figures'):
        """Plot feature importance"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(importance)), importance['importance'], color='#06A77D')
        plt.yticks(range(len(importance)), importance['feature'])
        plt.xlabel('Importance')
        plt.title(f'{self.ticker} - Top {top_n} Feature Importance', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{self.ticker}_feature_importance.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.ticker}_feature_importance.png")
        plt.close()
        
        return importance
    
    def plot_predictions(self, output_dir='reports/figures'):
        """Plot actual vs predicted values"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.predictions is None:
            self.predict()
        
        plt.figure(figsize=(14, 6))
        
        # Plot actual values
        plt.plot(self.y_test.index, self.y_test.values, 
                label='Actual', linewidth=2, color='#2E86AB')
        
        # Plot predictions
        plt.plot(self.y_test.index, self.predictions, 
                label='Predicted', linewidth=2, color='#F18F01', alpha=0.7)
        
        plt.title(f'{self.ticker} - XGBoost Predictions', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{self.ticker}_xgb_predictions.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.ticker}_xgb_predictions.png")
        plt.close()


if __name__ == "__main__":
    print("Models module - Use main.py to run complete pipeline")
