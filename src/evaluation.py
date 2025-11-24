"""
Model Evaluation Module

Calculates metrics like RMSE, MAE, MAPE to compare model performance.
Also creates comparison charts.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluation:
    def __init__(self):
        """Initialize evaluation"""
        self.results = {}
    
    def calculate_metrics(self, y_true, y_pred, model_name, ticker):
        """Calculate evaluation metrics"""
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        metrics = {
            'Ticker': ticker,
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R²': r2
        }
        
        # Store results
        key = f"{ticker}_{model_name}"
        self.results[key] = metrics
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print metrics in formatted way"""
        print(f"\n{metrics['Ticker']} - {metrics['Model']} Performance:")
        print(f"  RMSE: ${metrics['RMSE']:.4f}")
        print(f"  MAE:  ${metrics['MAE']:.4f}")
        print(f"  MAPE: {metrics['MAPE']:.4f}%")
        print(f"  R²:   {metrics['R²']:.4f}")
    
    def compare_models(self, output_dir='reports'):
        """Compare all models and generate comparison report"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if not self.results:
            print("No results to compare")
            return None
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(self.results.values())
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False))
        
        # Save to CSV
        comparison_df.to_csv(f'{output_dir}/model_comparison.csv', index=False)
        print(f"\n✓ Saved: model_comparison.csv")
        
        return comparison_df
    
    def plot_model_comparison(self, output_dir='reports/figures'):
        """Plot model comparison visualizations"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        comparison_df = pd.DataFrame(self.results.values())
        
        # Group by ticker
        tickers = comparison_df['Ticker'].unique()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        metrics = ['RMSE', 'MAE', 'MAPE', 'R²']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            
            # Prepare data for plotting
            plot_data = comparison_df.pivot(index='Ticker', columns='Model', values=metric)
            
            # Plot
            plot_data.plot(kind='bar', ax=ax, width=0.8)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_xlabel('Stock')
            ax.set_ylabel(metric)
            ax.legend(title='Model')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Rotate x labels
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: model_comparison.png")
        plt.close()
    
    def plot_residuals(self, y_true, y_pred, model_name, ticker, output_dir='reports/figures'):
        """Plot residual analysis"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        
        # Residuals over time
        axes[0].plot(residuals, linewidth=1, color='#2E86AB')
        axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[0].set_title('Residuals Over Time')
        axes[0].set_xlabel('Sample')
        axes[0].set_ylabel('Residual')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals distribution
        axes[1].hist(residuals, bins=50, color='#F18F01', alpha=0.7, edgecolor='black')
        axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1].set_title('Residuals Distribution')
        axes[1].set_xlabel('Residual')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        # Actual vs Predicted
        axes[2].scatter(y_true, y_pred, alpha=0.5, color='#06A77D')
        axes[2].plot([y_true.min(), y_true.max()], 
                    [y_true.min(), y_true.max()], 
                    'r--', linewidth=2, label='Perfect Prediction')
        axes[2].set_title('Actual vs Predicted')
        axes[2].set_xlabel('Actual')
        axes[2].set_ylabel('Predicted')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        fig.suptitle(f'{ticker} - {model_name} Residual Analysis', 
                    fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{ticker}_{model_name}_residuals.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {ticker}_{model_name}_residuals.png")
        plt.close()
    
    def generate_summary_report(self, output_dir='reports'):
        """Generate comprehensive summary report"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        comparison_df = pd.DataFrame(self.results.values())
        
        # Find best model for each ticker
        best_models = []
        for ticker in comparison_df['Ticker'].unique():
            ticker_data = comparison_df[comparison_df['Ticker'] == ticker]
            best_rmse = ticker_data.loc[ticker_data['RMSE'].idxmin()]
            best_models.append({
                'Ticker': ticker,
                'Best Model (RMSE)': best_rmse['Model'],
                'RMSE': best_rmse['RMSE'],
                'MAE': best_rmse['MAE'],
                'MAPE': best_rmse['MAPE']
            })
        
        best_models_df = pd.DataFrame(best_models)
        
        # Create summary report
        report = []
        report.append("="*60)
        report.append("STOCK PRICE PREDICTION - SUMMARY REPORT")
        report.append("="*60)
        report.append("")
        report.append("BEST MODELS BY TICKER (Based on RMSE)")
        report.append("-"*60)
        report.append(best_models_df.to_string(index=False))
        report.append("")
        report.append("="*60)
        report.append("ALL MODEL RESULTS")
        report.append("="*60)
        report.append(comparison_df.to_string(index=False))
        report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open(f'{output_dir}/summary_report.txt', 'w') as f:
            f.write(report_text)
        
        print(f"\n✓ Saved: summary_report.txt")
        print(report_text)
        
        return report_text


if __name__ == "__main__":
    print("Evaluation module - Use main.py to run complete pipeline")
