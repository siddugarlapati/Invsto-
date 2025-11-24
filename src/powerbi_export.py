"""
Power BI Export Module
Exports data in formats suitable for Power BI visualization
"""

import pandas as pd
import numpy as np
import os
import json


class PowerBIExport:
    def __init__(self, data_dict, features_dict=None):
        """
        Initialize Power BI export
        
        Args:
            data_dict: Dictionary of {ticker: DataFrame} with raw data
            features_dict: Dictionary of {ticker: DataFrame} with features
        """
        self.data = data_dict
        self.features = features_dict
        self.output_dir = 'data/powerbi'
        os.makedirs(self.output_dir, exist_ok=True)
    
    def export_price_data(self):
        """Export price data for Power BI"""
        print("\nExporting price data for Power BI...")
        
        # Combine all stocks into single DataFrame
        all_data = []
        
        for ticker, df in self.data.items():
            temp_df = df.copy()
            temp_df['Ticker'] = ticker
            temp_df['Date'] = temp_df.index
            all_data.append(temp_df[['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume']])
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Export to CSV
        filepath = os.path.join(self.output_dir, 'stock_prices.csv')
        combined_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return combined_df
    
    def export_returns_data(self):
        """Export returns and volatility data"""
        print("\nExporting returns data for Power BI...")
        
        all_returns = []
        
        for ticker, df in self.data.items():
            returns = df['Close'].pct_change()
            
            temp_df = pd.DataFrame({
                'Date': df.index,
                'Ticker': ticker,
                'Close': df['Close'],
                'Daily_Return': returns,
                'Cumulative_Return': (1 + returns).cumprod() - 1,
                'Rolling_Volatility_30d': returns.rolling(window=30).std() * np.sqrt(252)
            })
            
            all_returns.append(temp_df)
        
        combined_df = pd.concat(all_returns, ignore_index=True)
        
        filepath = os.path.join(self.output_dir, 'stock_returns.csv')
        combined_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return combined_df
    
    def export_statistics_summary(self):
        """Export statistical summary for each stock"""
        print("\nExporting statistics summary for Power BI...")
        
        summary_data = []
        
        for ticker, df in self.data.items():
            returns = df['Close'].pct_change().dropna()
            
            stats = {
                'Ticker': ticker,
                'Start_Date': df.index.min().strftime('%Y-%m-%d'),
                'End_Date': df.index.max().strftime('%Y-%m-%d'),
                'Total_Days': len(df),
                'Mean_Price': df['Close'].mean(),
                'Median_Price': df['Close'].median(),
                'Std_Price': df['Close'].std(),
                'Min_Price': df['Close'].min(),
                'Max_Price': df['Close'].max(),
                'Mean_Return': returns.mean(),
                'Std_Return': returns.std(),
                'Annualized_Return': returns.mean() * 252,
                'Annualized_Volatility': returns.std() * np.sqrt(252),
                'Sharpe_Ratio': (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0,
                'Max_Drawdown': (df['Close'] / df['Close'].cummax() - 1).min(),
                'Skewness': returns.skew(),
                'Kurtosis': returns.kurtosis(),
                'Mean_Volume': df['Volume'].mean(),
                'Total_Volume': df['Volume'].sum()
            }
            
            summary_data.append(stats)
        
        summary_df = pd.DataFrame(summary_data)
        
        filepath = os.path.join(self.output_dir, 'stock_statistics.csv')
        summary_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return summary_df
    
    def export_correlation_matrix(self):
        """Export correlation matrix"""
        print("\nExporting correlation matrix for Power BI...")
        
        # Create DataFrame with all closing prices
        close_prices = pd.DataFrame({ticker: df['Close'] for ticker, df in self.data.items()})
        
        # Calculate correlation
        corr_matrix = close_prices.corr()
        
        # Convert to long format for Power BI
        corr_long = []
        for ticker1 in corr_matrix.index:
            for ticker2 in corr_matrix.columns:
                corr_long.append({
                    'Ticker_1': ticker1,
                    'Ticker_2': ticker2,
                    'Correlation': corr_matrix.loc[ticker1, ticker2]
                })
        
        corr_df = pd.DataFrame(corr_long)
        
        filepath = os.path.join(self.output_dir, 'stock_correlations.csv')
        corr_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return corr_df
    
    def export_moving_averages(self, windows=[20, 50, 200]):
        """Export moving averages data"""
        print("\nExporting moving averages for Power BI...")
        
        all_ma = []
        
        for ticker, df in self.data.items():
            temp_df = pd.DataFrame({
                'Date': df.index,
                'Ticker': ticker,
                'Close': df['Close']
            })
            
            for window in windows:
                temp_df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
            
            all_ma.append(temp_df)
        
        combined_df = pd.concat(all_ma, ignore_index=True)
        
        filepath = os.path.join(self.output_dir, 'moving_averages.csv')
        combined_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return combined_df
    
    def export_volume_analysis(self):
        """Export volume analysis data"""
        print("\nExporting volume analysis for Power BI...")
        
        all_volume = []
        
        for ticker, df in self.data.items():
            temp_df = pd.DataFrame({
                'Date': df.index,
                'Ticker': ticker,
                'Volume': df['Volume'],
                'Volume_MA_20': df['Volume'].rolling(window=20).mean(),
                'Volume_Change': df['Volume'].pct_change(),
                'Price_Volume_Ratio': df['Close'] * df['Volume']
            })
            
            all_volume.append(temp_df)
        
        combined_df = pd.concat(all_volume, ignore_index=True)
        
        filepath = os.path.join(self.output_dir, 'volume_analysis.csv')
        combined_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return combined_df
    
    def export_model_predictions(self, predictions_dict):
        """
        Export model predictions
        
        Args:
            predictions_dict: Dict with structure {ticker: {model_name: {y_true, y_pred, dates}}}
        """
        print("\nExporting model predictions for Power BI...")
        
        all_predictions = []
        
        for ticker, models in predictions_dict.items():
            for model_name, pred_data in models.items():
                temp_df = pd.DataFrame({
                    'Date': pred_data['dates'],
                    'Ticker': ticker,
                    'Model': model_name,
                    'Actual': pred_data['y_true'],
                    'Predicted': pred_data['y_pred'],
                    'Error': pred_data['y_true'] - pred_data['y_pred'],
                    'Absolute_Error': np.abs(pred_data['y_true'] - pred_data['y_pred']),
                    'Percentage_Error': np.abs((pred_data['y_true'] - pred_data['y_pred']) / pred_data['y_true']) * 100
                })
                
                all_predictions.append(temp_df)
        
        if all_predictions:
            combined_df = pd.concat(all_predictions, ignore_index=True)
            
            filepath = os.path.join(self.output_dir, 'model_predictions.csv')
            combined_df.to_csv(filepath, index=False)
            print(f"✓ Exported: {filepath}")
            
            return combined_df
        
        return None
    
    def export_model_metrics(self, metrics_dict):
        """
        Export model evaluation metrics
        
        Args:
            metrics_dict: Dict with model metrics
        """
        print("\nExporting model metrics for Power BI...")
        
        metrics_df = pd.DataFrame(metrics_dict.values())
        
        filepath = os.path.join(self.output_dir, 'model_metrics.csv')
        metrics_df.to_csv(filepath, index=False)
        print(f"✓ Exported: {filepath}")
        
        return metrics_df
    
    def export_feature_importance(self, importance_dict):
        """
        Export feature importance data
        
        Args:
            importance_dict: Dict with structure {ticker: DataFrame with feature and importance columns}
        """
        print("\nExporting feature importance for Power BI...")
        
        all_importance = []
        
        for ticker, importance_df in importance_dict.items():
            temp_df = importance_df.copy()
            temp_df['Ticker'] = ticker
            all_importance.append(temp_df)
        
        if all_importance:
            combined_df = pd.concat(all_importance, ignore_index=True)
            
            filepath = os.path.join(self.output_dir, 'feature_importance.csv')
            combined_df.to_csv(filepath, index=False)
            print(f"✓ Exported: {filepath}")
            
            return combined_df
        
        return None
    
    def export_all_basic_data(self):
        """Export all basic data for Power BI"""
        print("\n" + "="*60)
        print("EXPORTING DATA FOR POWER BI")
        print("="*60)
        
        self.export_price_data()
        self.export_returns_data()
        self.export_statistics_summary()
        self.export_correlation_matrix()
        self.export_moving_averages()
        self.export_volume_analysis()
        
        print("\n" + "="*60)
        print("POWER BI EXPORT COMPLETED")
        print("="*60)
        print(f"\nAll files saved to: {self.output_dir}/")
        print("\nFiles created:")
        print("  • stock_prices.csv - OHLC data for all stocks")
        print("  • stock_returns.csv - Returns and volatility")
        print("  • stock_statistics.csv - Summary statistics")
        print("  • stock_correlations.csv - Correlation matrix")
        print("  • moving_averages.csv - Moving averages")
        print("  • volume_analysis.csv - Volume metrics")
        print("\nImport these CSV files into Power BI for visualization!")
    
    def create_powerbi_guide(self):
        """Create a guide for using data in Power BI"""
        guide = """
# Power BI Visualization Guide

## Data Files Overview

1. **stock_prices.csv**
   - Contains: Date, Ticker, Open, High, Low, Close, Volume
   - Use for: Price trends, candlestick charts, time series analysis

2. **stock_returns.csv**
   - Contains: Date, Ticker, Daily_Return, Cumulative_Return, Rolling_Volatility_30d
   - Use for: Returns analysis, volatility charts, performance comparison

3. **stock_statistics.csv**
   - Contains: Ticker-level statistics (mean, std, Sharpe ratio, etc.)
   - Use for: Summary cards, KPI tiles, comparison tables

4. **stock_correlations.csv**
   - Contains: Ticker_1, Ticker_2, Correlation
   - Use for: Correlation heatmap, relationship analysis

5. **moving_averages.csv**
   - Contains: Date, Ticker, Close, MA_20, MA_50, MA_200
   - Use for: Moving average overlays, trend analysis

6. **volume_analysis.csv**
   - Contains: Date, Ticker, Volume, Volume_MA_20, Volume_Change
   - Use for: Volume charts, price-volume analysis

7. **model_predictions.csv** (after running models)
   - Contains: Date, Ticker, Model, Actual, Predicted, Error
   - Use for: Model performance visualization, forecast charts

8. **model_metrics.csv** (after running models)
   - Contains: Ticker, Model, RMSE, MAE, MAPE, R²
   - Use for: Model comparison, performance metrics

9. **feature_importance.csv** (after running models)
   - Contains: Ticker, feature, importance
   - Use for: Feature importance bar charts

## Power BI Dashboard Suggestions

### Page 1: Overview Dashboard
- KPI Cards: Total stocks, date range, average return
- Line chart: Price trends for all stocks
- Slicer: Stock ticker selector
- Table: Summary statistics

### Page 2: Performance Analysis
- Line chart: Cumulative returns comparison
- Area chart: Rolling volatility
- Bar chart: Sharpe ratio comparison
- Scatter plot: Risk vs Return

### Page 3: Correlation & Relationships
- Heatmap: Stock correlations (use matrix visual)
- Scatter plot: Stock A vs Stock B prices
- Line chart: Correlation over time

### Page 4: Technical Analysis
- Line chart: Price with moving averages
- Combo chart: Price and volume
- Candlestick chart: OHLC data
- RSI/MACD indicators (if features exported)

### Page 5: Model Performance
- Line chart: Actual vs Predicted prices
- Bar chart: Model metrics comparison (RMSE, MAE, MAPE)
- Scatter plot: Actual vs Predicted
- Bar chart: Feature importance

### Page 6: Volume Analysis
- Bar chart: Daily volume
- Line chart: Volume moving average
- Combo chart: Price and volume overlay
- Heatmap: Volume by day of week

## Power BI Import Steps

1. Open Power BI Desktop
2. Click "Get Data" → "Text/CSV"
3. Navigate to `data/powerbi/` folder
4. Import each CSV file
5. In Power Query Editor:
   - Set correct data types (Date, Decimal, Text)
   - Remove any null values if needed
   - Click "Close & Apply"

6. Create relationships:
   - Link tables using Ticker and Date fields
   - Set up one-to-many relationships

7. Create measures (DAX):
   ```
   Total Return = SUM('stock_returns'[Daily_Return])
   Avg Volatility = AVERAGE('stock_returns'[Rolling_Volatility_30d])
   Best Performer = TOPN(1, VALUES('stock_statistics'[Ticker]), [Annualized_Return], DESC)
   ```

8. Build visualizations using the suggestions above

## Tips for Better Visualizations

- Use consistent color scheme for each stock
- Add tooltips with additional metrics
- Enable drill-through for detailed analysis
- Use bookmarks for different views
- Add filters for date ranges and tickers
- Create calculated columns for custom metrics
- Use conditional formatting for performance indicators

## Advanced Features

- Time intelligence: YTD, MTD, QTD returns
- What-if parameters: Simulate different scenarios
- Forecasting: Use Power BI's built-in forecasting
- Anomaly detection: Highlight unusual price movements
- Custom visuals: Import from AppSource (candlestick, etc.)

## Refresh Data

To update with new data:
1. Run `python main.py` to regenerate CSV files
2. In Power BI, click "Refresh" to reload data
3. All visualizations will update automatically
"""
        
        filepath = os.path.join(self.output_dir, 'POWERBI_GUIDE.md')
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(guide)
        
        print(f"\n✓ Created: {filepath}")


if __name__ == "__main__":
    from data_preparation import DataPreparation
    
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    dp = DataPreparation(tickers)
    data = dp.load_data()
    
    pbi = PowerBIExport(data)
    pbi.export_all_basic_data()
    pbi.create_powerbi_guide()
