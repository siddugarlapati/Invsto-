"""
Quick script to generate all visualizations
"""

import sys
sys.path.append('src')

from data_preparation import DataPreparation
from eda import EDA
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print(" "*15 + "GENERATING VISUALIZATIONS")
print("="*70)

# Load data
print("\nLoading data...")
TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'BAC', 'XOM', 'JNJ', 'WMT']
dp = DataPreparation(TICKERS)
data = dp.load_data()

if not data:
    print("No data found. Fetching...")
    data = dp.fetch_data()
    data = dp.clean_data()
    dp.save_data()

print(f"Loaded {len(data)} stocks")

# Generate visualizations
print("\nGenerating visualizations...")
eda = EDA(data)
eda.run_full_analysis()

print("\n" + "="*70)
print("VISUALIZATIONS COMPLETE!")
print("="*70)
print("\nCheck reports/figures/ for all PNG files")
print("="*70 + "\n")
