"""
Task 2: Data Preprocessing & Feature Engineering for Binary Classification of 'Type'

This module handles:
1. Loading table_1.csv and table_2.csv from the 'data/' directory.
2. Merging tables on unique identifier 'ID'.
3. Deduplication of 370 duplicate records (yielding 3,700 clean unique rows).
4. Imputation of numerical missing values (median) and categorical values ('Missing').
5. Feature scaling and one-hot encoding for model training.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


def load_and_merge_data(data_dir: str = None) -> pd.DataFrame:
    """Load table_1.csv and table_2.csv from data directory, drop duplicate rows, and merge on ID."""
    if data_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base_dir, "data")

    t1_path = os.path.join(data_dir, "table_1.csv")
    t2_path = os.path.join(data_dir, "table_2.csv")

    if not os.path.exists(t1_path) or not os.path.exists(t2_path):
        raise FileNotFoundError(f"Missing data files in {data_dir}. Expected table_1.csv and table_2.csv.")

    t1_df = pd.read_csv(t1_path, sep=';')
    t2_df = pd.read_csv(t2_path, sep=';')

    print(f"Loaded Table 1: {t1_df.shape} rows/cols | Table 2: {t2_df.shape} rows/cols")

    # Drop exact duplicate rows
    t1_clean = t1_df.drop_duplicates().copy()
    t2_clean = t2_df.drop_duplicates().copy()

    print(f"After deduplication -> Table 1: {t1_clean.shape} | Table 2: {t2_clean.shape}")

    # Merge on ID
    merged_df = pd.merge(t1_clean, t2_clean, on='ID', how='inner')
    print(f"Merged dataset shape: {merged_df.shape}")

    return merged_df


def build_preprocessing_pipeline(numerical_cols: list, categorical_cols: list):
    """Construct Sklearn ColumnTransformer pipeline for numeric and categorical features."""
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ])

    return preprocessor


def preprocess_data(data_dir: str = None):
    """Full preprocessing pipeline returning X_train, X_test, y_train, y_test, preprocessor, and feature_names."""
    df = load_and_merge_data(data_dir)

    # Define target
    if 'Type' not in df.columns:
        raise ValueError("Target column 'Type' not found in dataset.")

    # Target binary encoding: 'y' -> 1, 'n' -> 0
    y = df['Type'].map({'y': 1, 'n': 0}).astype(int)
    X = df.drop(columns=['ID', 'Type'])

    # Identify numerical and categorical columns
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"Features -> Numerical ({len(num_cols)}): {num_cols}")
    print(f"Features -> Categorical ({len(cat_cols)}): {cat_cols}")

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Train set: {X_train.shape[0]} samples (y=1: {sum(y_train==1)}, y=0: {sum(y_train==0)})")
    print(f"Test set:  {X_test.shape[0]} samples (y=1: {sum(y_test==1)}, y=0: {sum(y_test==0)})")

    # Fit preprocessor on X_train
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
    cat_feature_names = cat_encoder.get_feature_names_out(cat_cols).tolist()
    feature_names = num_cols + cat_feature_names

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_trans': X_train_trans,
        'X_test_trans': X_test_trans,
        'preprocessor': preprocessor,
        'feature_names': feature_names,
        'num_cols': num_cols,
        'cat_cols': cat_cols
    }


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    data = preprocess_data(data_dir)
    print("Preprocessing completed successfully!")
