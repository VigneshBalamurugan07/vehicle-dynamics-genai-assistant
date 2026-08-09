"""
Task 2: Train and Benchmark Machine Learning Classifiers for 'Type' Prediction

Models Evaluated:
1. Logistic Regression (L2 penalized, class_weight='balanced')
2. Random Forest Classifier (100 trees, class_weight='balanced')
3. HistGradientBoosting Classifier (with class weighting & native missing value handling)
4. Random Forest + SMOTE (Synthetic Minority Over-sampling)

Metrics Reported:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC
- Selects best model based on ROC-AUC & F1-Score on imbalanced target.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report
)
from imblearn.over_sampling import SMOTE

from task2_classification.eda_and_preprocessing import preprocess_data


def train_and_evaluate_models(data_dir: str, output_dir: str):
    """Train multiple classifiers, benchmark metrics, save best model and preprocessor."""
    os.makedirs(output_dir, exist_ok=True)

    data = preprocess_data(data_dir)
    X_train_trans = data['X_train_trans']
    X_test_trans = data['X_test_trans']
    y_train = data['y_train']
    y_test = data['y_test']
    preprocessor = data['preprocessor']
    feature_names = data['feature_names']

    # Apply SMOTE for oversampling minority class in training
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_trans, y_train)

    print(f"SMOTE Resampled Train set: {X_train_smote.shape[0]} samples (y=1: {sum(y_train_smote==1)}, y=0: {sum(y_train_smote==0)})")

    models = {
        'LogisticRegression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'RandomForest_Balanced': RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42),
        'RandomForest_SMOTE': RandomForestClassifier(n_estimators=150, random_state=42),
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=42, class_weight='balanced')
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        if 'SMOTE' in name:
            model.fit(X_train_smote, y_train_smote)
        else:
            model.fit(X_train_trans, y_train)

        y_pred = model.predict(X_test_trans)
        y_proba = model.predict_proba(X_test_trans)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)

        results.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-Score': round(f1, 4),
            'ROC-AUC': round(roc_auc, 4),
            'PR-AUC': round(pr_auc, 4)
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False)
    print("\n--- Model Benchmark Results ---")
    print(results_df.to_string(index=False))

    # Save benchmark table to CSV
    benchmark_path = os.path.join(output_dir, "model_benchmark.csv")
    results_df.to_csv(benchmark_path, index=False)

    # Select best model based on F1-Score and ROC-AUC
    best_model_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_model_name]
    print(f"\nBest Performing Model: {best_model_name}")

    # Save best model and preprocessor artifacts
    model_path = os.path.join(output_dir, "best_model.pkl")
    preprocessor_path = os.path.join(output_dir, "preprocessor.pkl")
    metadata_path = os.path.join(output_dir, "metadata.pkl")

    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump({
        'best_model_name': best_model_name,
        'feature_names': feature_names,
        'benchmark': results_df.to_dict(orient='records')
    }, metadata_path)

    print(f"Saved artifacts to {output_dir}:")
    print(f" - Best Model: {model_path}")
    print(f" - Preprocessor: {preprocessor_path}")
    print(f" - Benchmark Metrics: {benchmark_path}")

    return best_model, results_df, data


if __name__ == "__main__":
    base_data = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\bmw_tasks"
    output_dir = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\task2_classification\models"
    train_and_evaluate_models(base_data, output_dir)
