# Stock Price Prediction Pipeline

A data science project for predicting stock market prices using ARIMA and Gradient Boosting models.

**Author**: Siddu Garlapati  
**Assignment**: Hedge Fund Data Science Internship  
**Date**: November 2024

> This project analyzes 10 stocks using time series and machine learning techniques to predict future prices.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate visualizations only (fast - 2 minutes)
python generate_visualizations.py

# Or run complete pipeline with modeling (20-30 minutes)
python main.py
```

## Project Structure

```
├── data/
│   ├── processed/          # Cleaned OHLC data
│   ├── features/           # Engineered features
│   └── powerbi/           # Power BI ready CSV files
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── data_preparation.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── evaluation.py
│   └── powerbi_export.py
├── reports/
│   └── figures/           # All visualizations (PNG)
├── main.py                # Complete pipeline
├── generate_visualizations.py  # Quick visualization generation
└── requirements.txt
```

## Dataset

10 stocks analyzed using yfinance (5 years of data):
- **Tech**: AAPL, MSFT, GOOGL, AMZN, TSLA
- **Finance**: JPM, BAC
- **Energy**: XOM
- **Healthcare**: JNJ
- **Retail**: WMT

## Features

### Data Pipeline
- Automated data fetching from Yahoo Finance
- Robust cleaning (missing values, anomalies, duplicates)
- 58 engineered features per stock

### Models
1. **ARIMA**: Time series forecasting with automatic parameter selection
2. **XGBoost**: Gradient Boosting with 58 features

### Visualizations (14 PNG files)
- Price trends for all stocks
- Volume analysis
- Returns distribution
- Correlation matrix
- Moving averages (20, 50, 200-day) for each stock

### Evaluation Metrics
- RMSE, MAE, MAPE, R²
- Residual analysis
- Model comparison

## Output Files

After running the pipeline:
- **14 PNG visualizations** in `reports/figures/`
- **Statistical reports** in `reports/`
- **Clean data** in `data/processed/`
- **Power BI datasets** in `data/powerbi/` (optional)

## Key Results

| Stock | Mean Price | Sharpe Ratio | Max Drawdown | Ann. Return |
|-------|------------|--------------|--------------|-------------|
| AAPL  | $176.40    | 0.77         | -33.36%      | 21.56%      |
| MSFT  | $337.13    | 0.78         | -37.15%      | 20.06%      |
| GOOGL | $141.10    | 0.95         | -44.32%      | 29.53%      |
| TSLA  | $260.52    | 0.54         | -73.63%      | 32.89%      |
| XOM   | $87.66     | 1.06         | -20.51%      | 29.00%      |

## Documentation

- **README.md** (this file) - Quick overview
- **INSTRUCTIONS.md** - Detailed usage guide
- **REPORT_TEMPLATE.md** - Report structure for submission
- **WHAT_YOU_HAVE.txt** - Complete file inventory

## Assignment Submission

All requirements covered:
✅ Data preparation and cleaning
✅ Exploratory data analysis
✅ Feature engineering (58 features)
✅ ARIMA model implementation
✅ Gradient Boosting model
✅ Model evaluation (RMSE, MAE, MAPE, R²)
✅ Comprehensive visualizations
✅ Report template provided
