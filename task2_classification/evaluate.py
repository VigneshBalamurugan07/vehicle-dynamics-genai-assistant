"""
Task 2: Classification Model Evaluation & Diagnostic Visualizations

Generates:
1. Confusion Matrix plot (confusion_matrix.png)
2. ROC Curve & Precision-Recall Curve (roc_pr_curves.png)
3. Top 15 Feature Importances plot (feature_importance.png)
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

from task2_classification.eda_and_preprocessing import preprocess_data


def generate_evaluation_artifacts(data_dir: str = None, models_dir: str = None):
    """Load trained best model and generate plots and classification reports."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if data_dir is None:
        data_dir = os.path.join(base_dir, "data")
    if models_dir is None:
        models_dir = os.path.join(base_dir, "task2_classification", "models")

    model_path = os.path.join(models_dir, "best_model.pkl")
    preprocessor_path = os.path.join(models_dir, "preprocessor.pkl")
    metadata_path = os.path.join(models_dir, "metadata.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model artifact missing. Please run train_classifier.py first.")

    best_model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = joblib.load(metadata_path)

    best_model_name = metadata['best_model_name']
    feature_names = metadata['feature_names']

    data = preprocess_data(data_dir)
    X_test_trans = data['X_test_trans']
    y_test = data['y_test']

    y_pred = best_model.predict(X_test_trans)
    y_proba = best_model.predict_proba(X_test_trans)[:, 1] if hasattr(best_model, "predict_proba") else y_pred

    print(f"\n--- Classification Report for {best_model_name} ---")
    report = classification_report(y_test, y_pred, target_names=['n (0)', 'y (1)'])
    print(report)

    # 1. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['n (0)', 'y (1)'], yticklabels=['n (0)', 'y (1)'])
    plt.title(f"Confusion Matrix: {best_model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 2. ROC & PR Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, color='navy', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax1.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('Receiver Operating Characteristic (ROC)')
    ax1.legend(loc='lower right')

    # PR Curve
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    ax2.plot(rec, prec, color='darkgreen', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend(loc='lower left')

    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, "roc_pr_curves.png"), dpi=300)
    plt.close()

    # 3. Feature Importance (if tree-based model)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]

        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_importances, y=top_features, hue=top_features, legend=False, palette='viridis')
        plt.title(f"Top 15 Feature Importances ({best_model_name})")
        plt.xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(os.path.join(models_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print("Generated feature importance plot.")

    print("Evaluation visualizations successfully generated and saved to models directory!")


if __name__ == "__main__":
    generate_evaluation_artifacts()
