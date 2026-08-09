"""
Task 2: Data Preprocessing and Feature Engineering for Binary Classification of 'Type'

Key Data Findings:
1. Semicolon ';' delimiter used in both table_1.csv and table_2.csv.
2. 370 rows are 100% duplicate records across both tables. Deduplication yields 3,700 clean unique rows matching 1-to-1 on 'ID'.
3. Target 'Type' distribution: 'y' = 3,414 (92.3%) vs 'n' = 286 (7.7%). Imbalanced dataset!
4. Missing values present in columns 'ZIK', 'NKJUD', 'LPI', 'UIO', and 'OIN'.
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


def load_and_merge_data(data_dir: str) -> pd.DataFrame:
    """Load table_1.csv and table_2.csv, drop duplicate rows, and merge on ID."""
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


def preprocess_data(data_dir: str):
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
    base_data = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\bmw_tasks"
    data = preprocess_data(base_data)
    print("Preprocessing completed successfully!")
