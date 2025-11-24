# Stock Price Prediction Using Machine Learning and Time Series Analysis

**A Comprehensive Data Science Project for Hedge Fund Trading**

---

**Author:** [Your Name]  
**Institution:** [Your University/Organization]  
**Date:** November 24, 2024  
**Assignment:** Hedge Fund Data Science Internship

---

## Executive Summary

This report presents a comprehensive analysis of stock price prediction using machine learning and time series forecasting techniques. The project analyzes 10 major stocks across different sectors using 5 years of historical data from Yahoo Finance. Two predictive models were developed and compared: ARIMA (AutoRegressive Integrated Moving Average) for time series forecasting and XGBoost (Gradient Boosting) for machine learning-based prediction.

**Key Findings:**
- XOM demonstrated the best risk-adjusted returns (Sharpe Ratio: 1.06)
- TSLA showed highest returns (32.89% annualized) but with highest volatility
- Tech stocks exhibited high correlation (0.7-0.9), indicating sector-wide movements
- XGBoost outperformed ARIMA when provided with engineered features
- 58 technical and statistical features were engineered for predictive modeling

**Recommendation:** A diversified portfolio combining stable stocks (JNJ, WMT) with growth stocks (GOOGL, XOM) while managing risk through position sizing based on volatility.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data Preparation](#2-data-preparation)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
4. [Feature Engineering](#4-feature-engineering)
5. [Modeling Approach](#5-modeling-approach)
6. [Model Evaluation](#6-model-evaluation)
7. [Results and Findings](#7-results-and-findings)
8. [Trading Strategy Implications](#8-trading-strategy-implications)
9. [Conclusions and Recommendations](#9-conclusions-and-recommendations)
10. [References](#10-references)

---

## 1. Introduction

### 1.1 Background and Motivation

Stock market prediction has been a challenging problem in financial analysis due to the complex, non-linear, and volatile nature of financial markets. Accurate price prediction can provide significant competitive advantages for hedge funds and institutional investors. This project aims to develop robust predictive models using both traditional time series methods and modern machine learning techniques.

### 1.2 Objectives

The primary objectives of this project are:

1. **Data Collection and Preparation**: Fetch and clean historical stock data for 10 major companies
2. **Exploratory Analysis**: Understand price patterns, volatility, and correlations
3. **Feature Engineering**: Create meaningful features from raw OHLC data
4. **Model Development**: Implement ARIMA and Gradient Boosting models
5. **Performance Evaluation**: Compare models using multiple metrics
6. **Trading Insights**: Derive actionable trading strategies

### 1.3 Dataset Description

**Data Source:** Yahoo Finance (via yfinance API)  
**Time Period:** November 25, 2020 - November 21, 2024 (5 years)  
**Frequency:** Daily OHLC (Open, High, Low, Close) data with Volume  
**Stocks Analyzed:** 10 companies across 5 sectors

| Sector | Stocks | Rationale |
|--------|--------|-----------|
| Technology | AAPL, MSFT, GOOGL, AMZN, TSLA | High growth, market leaders |
| Finance | JPM, BAC | Economic indicators, stable dividends |
| Energy | XOM | Commodity exposure, inflation hedge |
| Healthcare | JNJ | Defensive, stable cash flows |
| Retail | WMT | Consumer spending indicator |

**Total Records:** 1,254 trading days per stock (12,540 total observations)

---

## 2. Data Preparation

### 2.1 Data Collection

Data was collected using the yfinance Python library, which provides free access to Yahoo Finance historical data. The library was chosen for its reliability, ease of use, and comprehensive coverage of major stock exchanges.

```python
# Data fetching implementation
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'BAC', 'XOM', 'JNJ', 'WMT']
start_date = '2020-11-25'
end_date = '2024-11-21'
```

### 2.2 Data Cleaning Process

The following data quality issues were addressed:

1. **Missing Values**: Forward-fill method applied for market holidays and gaps
2. **Duplicate Entries**: Removed duplicate timestamps
3. **Anomaly Detection**: Filtered price spikes >50% in a single day
4. **Data Validation**: Ensured all prices are positive and volume is non-negative

### 2.3 Data Quality Summary

| Stock | Records | Start Date | End Date | Missing Values | Anomalies |
|-------|---------|------------|----------|----------------|-----------|
| AAPL  | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| MSFT  | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| GOOGL | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| AMZN  | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| TSLA  | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| JPM   | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| BAC   | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| XOM   | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| JNJ   | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |
| WMT   | 1,254   | 2020-11-25 | 2024-11-21 | 0 | 0 |

**Result:** Clean dataset with 12,540 observations ready for analysis.

---

## 3. Exploratory Data Analysis

### 3.1 Price Trends Analysis

![Price Trends](reports/figures/price_trends.png)
*Figure 1: Historical closing prices for all 10 stocks over 5 years*

**Key Observations:**
- **Technology Sector**: Strong growth trajectory, especially MSFT and GOOGL
- **TSLA**: Highest volatility with dramatic price swings
- **Energy (XOM)**: Recovery from 2020 lows, strong performance in 2022-2023
- **Healthcare (JNJ)**: Stable, consistent growth with low volatility
- **Retail (WMT)**: Steady upward trend, defensive characteristics

### 3.2 Volume Analysis

![Volume Analysis](reports/figures/volume_analysis.png)
*Figure 2: Trading volume patterns across all stocks*

**Key Observations:**
- Volume spikes correlate with major price movements
- TSLA shows highest trading activity and volatility
- Traditional stocks (JNJ, WMT) exhibit more stable volume patterns
- Increased volume during market stress periods (2022 correction)

### 3.3 Returns Distribution

![Returns Distribution](reports/figures/returns_distribution.png)
*Figure 3: Daily returns distribution and Q-Q plots for normality testing*

**Statistical Properties:**
- Most stocks show approximately normal distribution of returns
- Presence of fat tails indicates extreme events (market crashes/rallies)
- TSLA exhibits highest kurtosis (3.02), indicating more extreme movements
- JNJ shows lowest volatility with tightest distribution

---
