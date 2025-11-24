"""
Main Pipeline Script
Author: Siddu Garlapati
Date: November 2024

This script runs the complete stock price prediction pipeline for the hedge fund assignment.
It fetches data, performs EDA, engineers features, trains models, and generates reports.
"""

import sys
import os
sys.path.append('src')

from data_preparation import DataPreparation
from eda import EDA
from feature_engineering import FeatureEngineering
from models import ARIMAModel, GradientBoostingModel
from evaluation import ModelEvaluation
from powerbi_export import PowerBIExport
import warnings
warnings.filterwarnings('ignore')


def main():
    """Run complete pipeline"""
    
    print("\n" + "="*70)
    print(" "*15 + "STOCK PRICE PREDICTION PIPELINE")
    print("="*70)
    
    # Configuration - chose these stocks to cover different sectors
    TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'BAC', 'XOM', 'JNJ', 'WMT']
    # Tech, Finance, Energy, Healthcare, Retail
    
    # ========================================================================
    # STEP 1: DATA PREPARATION
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 1: DATA PREPARATION")
    print("="*70)
    
    dp = DataPreparation(TICKERS)
    
    # Check if data already exists
    if os.path.exists('data/processed'):
        print("\nLoading existing data...")
        data = dp.load_data()
        if not data:
            print("No existing data found. Fetching new data...")
            data = dp.fetch_data()
            data = dp.clean_data()
            dp.save_data()
    else:
        data = dp.fetch_data()
        data = dp.clean_data()
        dp.save_data()
    
    print("\n" + dp.get_summary().to_string(index=False))
    
    # ========================================================================
    # STEP 2: EXPLORATORY DATA ANALYSIS
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    eda = EDA(data)
    eda.run_full_analysis()
    
    # ========================================================================
    # STEP 3: FEATURE ENGINEERING
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 3: FEATURE ENGINEERING")
    print("="*70)
    
    fe = FeatureEngineering(data)
    features = fe.create_features_for_all()
    fe.save_features()
    
    # ========================================================================
    # STEP 3.5: EXPORT DATA FOR POWER BI
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 3.5: EXPORT DATA FOR POWER BI")
    print("="*70)
    
    pbi_exporter = PowerBIExport(data, features)
    pbi_exporter.export_all_basic_data()
    pbi_exporter.create_powerbi_guide()
    
    # ========================================================================
    # STEP 4: MODELING
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 4: MODELING")
    print("="*70)
    
    evaluator = ModelEvaluation()
    predictions_dict = {}
    feature_importance_dict = {}
    
    # Select subset of stocks for modeling (to save time)
    MODEL_TICKERS = ['AAPL', 'MSFT', 'GOOGL']
    
    for ticker in MODEL_TICKERS:
        print("\n" + "-"*70)
        print(f"MODELING: {ticker}")
        print("-"*70)
        
        # ====================================================================
        # ARIMA MODEL
        # ====================================================================
        print(f"\n{'='*70}")
        print(f"ARIMA MODEL - {ticker}")
        print(f"{'='*70}")
        
        arima = ARIMAModel(data[ticker], ticker)
        
        # Check stationarity
        arima.check_stationarity()
        
        # Plot ACF/PACF
        arima.plot_acf_pacf()
        
        # Find best parameters and fit
        arima.find_best_order()
        arima.fit()
        
        # Forecast
        forecast_df = arima.forecast(steps=30)
        arima.plot_forecast()
        
        # Evaluate on in-sample data
        fitted_values = arima.fitted_model.fittedvalues
        actual_values = data[ticker]['Close'].iloc[len(data[ticker]) - len(fitted_values):]
        
        arima_metrics = evaluator.calculate_metrics(
            actual_values.values, 
            fitted_values.values, 
            'ARIMA', 
            ticker
        )
        evaluator.print_metrics(arima_metrics)
        
        # ====================================================================
        # GRADIENT BOOSTING MODEL
        # ====================================================================
        print(f"\n{'='*70}")
        print(f"GRADIENT BOOSTING MODEL - {ticker}")
        print(f"{'='*70}")
        
        # Prepare features
        X, y, feature_cols = fe.get_feature_importance_data(ticker)
        
        # Initialize and train model
        gb = GradientBoostingModel(X, y, ticker)
        gb.prepare_data(test_size=0.2)
        gb.fit()
        
        # Generate predictions
        predictions = gb.predict()
        
        # Plot feature importance
        importance_df = gb.plot_feature_importance()
        feature_importance_dict[ticker] = importance_df
        
        # Plot predictions
        gb.plot_predictions()
        
        # Store predictions for Power BI export
        predictions_dict[ticker] = {
            'XGBoost': {
                'dates': gb.y_test.index,
                'y_true': gb.y_test.values,
                'y_pred': predictions
            }
        }
        
        # Evaluate
        gb_metrics = evaluator.calculate_metrics(
            gb.y_test.values, 
            predictions, 
            'XGBoost', 
            ticker
        )
        evaluator.print_metrics(gb_metrics)
        
        # Plot residuals
        evaluator.plot_residuals(gb.y_test.values, predictions, 'XGBoost', ticker)
    
    # ========================================================================
    # STEP 5: MODEL EVALUATION & COMPARISON
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 5: MODEL EVALUATION & COMPARISON")
    print("="*70)
    
    evaluator.compare_models()
    evaluator.plot_model_comparison()
    evaluator.generate_summary_report()
    
    # Export model results to Power BI
    print("\nExporting model results for Power BI...")
    pbi_exporter.export_model_predictions(predictions_dict)
    pbi_exporter.export_model_metrics(evaluator.results)
    pbi_exporter.export_feature_importance(feature_importance_dict)
    
    # ========================================================================
    # COMPLETION
    # ========================================================================
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated outputs:")
    print("  • data/processed/          - Cleaned stock data")
    print("  • data/features/           - Engineered features")
    print("  • data/powerbi/            - Power BI ready CSV files")
    print("  • reports/figures/         - Visualizations (PNG)")
    print("  • reports/                 - Analysis reports")
    print("\nNext steps:")
    print("  1. Review the summary_report.txt for model performance")
    print("  2. Examine visualizations in reports/figures/")
    print("  3. Import data/powerbi/*.csv files into Power BI")
    print("  4. Read data/powerbi/POWERBI_GUIDE.md for dashboard creation")
    print("  5. Use notebooks/ for interactive analysis")
    print("  6. Prepare presentation with findings and recommendations")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
