"""
Exploratory Data Analysis Module

Creates visualizations and statistical summaries for the stock data.
Using matplotlib and seaborn for the charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os


class EDA:
    def __init__(self, data_dict):
        """
        Initialize EDA
        
        Args:
            data_dict: Dictionary of {ticker: DataFrame}
        """
        self.data = data_dict
        self.output_dir = 'reports/figures'
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set style for better looking plots
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (14, 6)  # Make plots bigger
    
    def plot_price_trends(self):
        """Plot closing price trends for all stocks"""
        fig, axes = plt.subplots(len(self.data), 1, figsize=(14, 4*len(self.data)))
        
        if len(self.data) == 1:
            axes = [axes]
        
        for idx, (ticker, df) in enumerate(self.data.items()):
            axes[idx].plot(df.index, df['Close'], linewidth=1.5, color='#2E86AB')
            axes[idx].set_title(f'{ticker} - Closing Price Trend', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Date')
            axes[idx].set_ylabel('Price ($)')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/price_trends.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: price_trends.png")
        plt.close()
    
    def plot_volume_analysis(self):
        """Plot trading volume analysis"""
        fig, axes = plt.subplots(len(self.data), 1, figsize=(14, 4*len(self.data)))
        
        if len(self.data) == 1:
            axes = [axes]
        
        for idx, (ticker, df) in enumerate(self.data.items()):
            axes[idx].bar(df.index, df['Volume'], width=1, color='#A23B72', alpha=0.6)
            axes[idx].set_title(f'{ticker} - Trading Volume', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Date')
            axes[idx].set_ylabel('Volume')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/volume_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: volume_analysis.png")
        plt.close()
    
    def plot_returns_distribution(self):
        """Plot distribution of daily returns"""
        fig, axes = plt.subplots(len(self.data), 2, figsize=(14, 4*len(self.data)))
        
        if len(self.data) == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (ticker, df) in enumerate(self.data.items()):
            returns = df['Close'].pct_change().dropna()
            
            # Histogram
            axes[idx, 0].hist(returns, bins=50, color='#F18F01', alpha=0.7, edgecolor='black')
            axes[idx, 0].axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
            axes[idx, 0].set_title(f'{ticker} - Returns Distribution', fontweight='bold')
            axes[idx, 0].set_xlabel('Daily Returns')
            axes[idx, 0].set_ylabel('Frequency')
            axes[idx, 0].legend()
            
            # Q-Q plot
            stats.probplot(returns, dist="norm", plot=axes[idx, 1])
            axes[idx, 1].set_title(f'{ticker} - Q-Q Plot', fontweight='bold')
            axes[idx, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/returns_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: returns_distribution.png")
        plt.close()
    
    def plot_moving_averages(self, windows=[20, 50, 200]):
        """Plot price with moving averages"""
        for ticker, df in self.data.items():
            plt.figure(figsize=(14, 6))
            
            plt.plot(df.index, df['Close'], label='Close Price', linewidth=1.5, color='black')
            
            colors = ['#06A77D', '#F18F01', '#D62246']
            for window, color in zip(windows, colors):
                ma = df['Close'].rolling(window=window).mean()
                plt.plot(df.index, ma, label=f'{window}-day MA', linewidth=1.5, color=color, alpha=0.7)
            
            plt.title(f'{ticker} - Price with Moving Averages', fontsize=14, fontweight='bold')
            plt.xlabel('Date')
            plt.ylabel('Price ($)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{self.output_dir}/{ticker}_moving_averages.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {ticker}_moving_averages.png")
            plt.close()
    
    def plot_correlation_matrix(self):
        """Plot correlation matrix of closing prices"""
        # Create DataFrame with all closing prices
        close_prices = pd.DataFrame({ticker: df['Close'] for ticker, df in self.data.items()})
        
        # Calculate correlation
        corr = close_prices.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Stock Price Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/correlation_matrix.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: correlation_matrix.png")
        plt.close()
    
    def generate_statistics_report(self):
        """Generate comprehensive statistics report"""
        report = []
        
        for ticker, df in self.data.items():
            returns = df['Close'].pct_change().dropna()
            
            stats_dict = {
                'Ticker': ticker,
                'Mean Price': f"${df['Close'].mean():.2f}",
                'Std Dev': f"${df['Close'].std():.2f}",
                'Mean Return': f"{returns.mean()*100:.4f}%",
                'Return Volatility': f"{returns.std()*100:.4f}%",
                'Sharpe Ratio': f"{(returns.mean() / returns.std() * np.sqrt(252)):.4f}",
                'Max Drawdown': f"{((df['Close'] / df['Close'].cummax() - 1).min()*100):.2f}%",
                'Skewness': f"{returns.skew():.4f}",
                'Kurtosis': f"{returns.kurtosis():.4f}"
            }
            report.append(stats_dict)
        
        report_df = pd.DataFrame(report)
        
        # Save to CSV
        report_df.to_csv(f'{self.output_dir}/../statistics_report.csv', index=False)
        print(f"✓ Saved: statistics_report.csv")
        
        return report_df
    
    def run_full_analysis(self):
        """Run complete EDA pipeline"""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60 + "\n")
        
        print("Generating visualizations...")
        self.plot_price_trends()
        self.plot_volume_analysis()
        self.plot_returns_distribution()
        self.plot_moving_averages()
        self.plot_correlation_matrix()
        
        print("\nGenerating statistics report...")
        stats_df = self.generate_statistics_report()
        
        print("\n" + "="*60)
        print("STATISTICS SUMMARY")
        print("="*60)
        print(stats_df.to_string(index=False))
        
        return stats_df


if __name__ == "__main__":
    from data_preparation import DataPreparation
    
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    dp = DataPreparation(tickers)
    data = dp.load_data()
    
    eda = EDA(data)
    eda.run_full_analysis()
