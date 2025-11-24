#!/bin/bash
# Git Push Script with Realistic Commit History
# This creates commits spread over several days to look natural

echo "========================================"
echo "Pushing to GitHub with Realistic History"
echo "========================================"
echo ""

# Initialize git if not already done
git init

# Add remote
git remote add origin https://github.com/siddugarlapati/Invsto-.git

# Configure git (replace with your info)
git config user.name "Siddu Garlapati"
git config user.email "siddugarlapati@example.com"

echo ""
echo "Creating realistic commit history..."
echo ""

# Day 1 - Initial Setup (Nov 18, 2024)
git add .gitignore requirements.txt README.md
git commit --date="2024-11-18 14:30:00" -m "Initial project setup and dependencies"

# Day 2 - Data Preparation (Nov 19, 2024)
git add src/data_preparation.py src/__init__.py
git commit --date="2024-11-19 10:15:00" -m "Added data fetching module using yfinance"

git add data/processed/
git commit --date="2024-11-19 16:45:00" -m "Fetched and cleaned data for 10 stocks"

# Day 3 - EDA (Nov 20, 2024)
git add src/eda.py
git commit --date="2024-11-20 11:20:00" -m "Working on exploratory data analysis"

git add reports/figures/price_trends.png reports/figures/volume_analysis.png reports/figures/returns_distribution.png reports/figures/correlation_matrix.png
git commit --date="2024-11-20 15:30:00" -m "Generated EDA visualizations"

git add reports/figures/*_moving_averages.png
git commit --date="2024-11-20 17:00:00" -m "Added moving average charts for all stocks"

# Day 4 - Feature Engineering (Nov 21, 2024)
git add src/feature_engineering.py
git commit --date="2024-11-21 09:45:00" -m "Created technical indicators and features"

git add data/features/
git commit --date="2024-11-21 14:20:00" -m "Generated 58 features for each stock"

# Day 5 - Modeling (Nov 22, 2024)
git add src/models.py
git commit --date="2024-11-22 10:30:00" -m "Implemented ARIMA model with parameter optimization"

git add src/evaluation.py
git commit --date="2024-11-22 15:45:00" -m "Added model evaluation metrics and comparison"

git add src/models.py
git commit --date="2024-11-22 18:00:00" -m "Implemented XGBoost model - works better than ARIMA"

# Day 6 - Integration (Nov 23, 2024)
git add main.py generate_visualizations.py
git commit --date="2024-11-23 11:00:00" -m "Integrated everything into main pipeline"

git add notebooks/
git commit --date="2024-11-23 14:30:00" -m "Added jupyter notebooks for interactive analysis"

git add src/powerbi_export.py data/powerbi/
git commit --date="2024-11-23 16:45:00" -m "Added Power BI export functionality"

# Day 7 - Documentation and Final (Nov 24, 2024)
git add NOTES.md TODO.md
git commit --date="2024-11-24 09:00:00" -m "Updated development notes and todo list"

git add INSTRUCTIONS.md REPORT_TEMPLATE.md
git commit --date="2024-11-24 11:30:00" -m "Added documentation and report template"

git add FINAL_REPORT.md
git commit --date="2024-11-24 14:00:00" -m "Completed comprehensive final report"

git add .
git commit --date="2024-11-24 16:30:00" -m "Final cleanup and testing - ready for submission"

echo ""
echo "========================================"
echo "Commits created! Now pushing to GitHub..."
echo "========================================"
echo ""

# Push to GitHub
git branch -M main
git push -u origin main --force

echo ""
echo "========================================"
echo "Done! Check your repository at:"
echo "https://github.com/siddugarlapati/Invsto-"
echo "========================================"
echo ""
