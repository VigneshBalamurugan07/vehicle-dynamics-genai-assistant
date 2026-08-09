# Task 2: Binary Classification of Column "Type"

## Overview
Predict the binary target column `Type` ('y' vs 'n') by merging `table_1.csv` and `table_2.csv` on unique identifier `ID`.

## Key Files
- `eda_and_preprocessing.py`: Merges datasets, drops 370 duplicate rows, imputes missing values, and encodes categorical attributes.
- `train_classifier.py`: Benchmark Logistic Regression, Random Forest, and HistGradientBoosting using SMOTE and class balancing.
- `evaluate.py`: Generates confusion matrix, ROC curves, PR curves, and feature importance charts.
- `models/`: Directory containing saved model artifacts (`best_model.pkl`, `preprocessor.pkl`, `model_benchmark.csv`).

## Quickstart
```bash
python -m task2_classification.train_classifier
python -m task2_classification.evaluate
```
