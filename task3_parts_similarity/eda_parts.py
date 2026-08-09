"""
Task 3: Descriptive Analysis and Findings for Parts.csv

Dataset: Parts.csv (998 rows, 32 columns)

Highlights 3 Key Findings & Difficulties:
1. Missing 'DESCRIPTION' Values: 335 out of 998 parts (33.6%) have empty DESCRIPTION columns.
   - Solution: Generate synthetic text profiles by combining non-null technical specs (Material, Rating, Size, Characteristic, Mounting, Current, Voltage).
2. Heterogeneous Unit Formatting & Noise: Mixed text/numeric strings ('5 X 20mm', '5x20mm', '250VAC', '300VDC', '125Cel').
   - Solution: Regex text normalization, lowercasing, unit standardization.
3. Pipe-separated semi-structured tags in columns like 'Application'.
   - Solution: Tokenize pipe-separated strings into individual attribute keywords.
"""

import os
import pandas as pd
import numpy as np


def analyze_parts_dataset(csv_path: str) -> dict:
    """Perform descriptive analysis on Parts.csv and output key statistical findings."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Parts dataset not found at {csv_path}")

    df = pd.read_csv(csv_path, sep=';')
    total_rows = len(df)
    total_cols = len(df.columns)

    missing_desc_cnt = df['DESCRIPTION'].isna().sum()
    missing_desc_pct = (missing_desc_cnt / total_rows) * 100.0

    print("=== TASK 3: DESCRIPTIVE ANALYSIS OF PARTS.CSV ===")
    print(f"Total Rows (Parts): {total_rows}")
    print(f"Total Attribute Columns: {total_cols}")
    print(f"Missing DESCRIPTION count: {missing_desc_cnt} / {total_rows} ({missing_desc_pct:.2f}%)")

    # Column missingness profile
    missing_by_col = df.isna().sum().sort_values(ascending=False)
    print("\n--- Top 10 Columns by Missing Values ---")
    for col, cnt in missing_by_col.head(10).items():
        pct = (cnt / total_rows) * 100.0
        print(f"  - {col}: {cnt} missing ({pct:.1f}%)")

    findings = [
        {
            "finding_id": 1,
            "title": "High Missingness in DESCRIPTION Column (33.6% missing)",
            "detail": f"335 of 998 parts (e.g., A8, A18, A21) lack a text description.",
            "handling": "Dynamically build a composite text profile by joining available spec columns: Material, Size, Rating, Mounting, Operating Temp, Rated Current/Voltage."
        },
        {
            "finding_id": 2,
            "title": "Inconsistent Formatting & Mixed Unit Formatting",
            "detail": "Varying representations such as '5 X 20mm' vs '5x20mm', '250V' vs '250VAC', and '125Cel'.",
            "handling": "Implement regular expression normalization to standardize dimensions, lowercasing, and whitespace."
        },
        {
            "finding_id": 3,
            "title": "Pipe-Separated Multi-Value Fields in Attributes",
            "detail": "Columns like 'Application' contain strings like 'Power Supply Adapter|Primary Protection in Equipment'.",
            "handling": "Replace pipe '|' separators with spaces during TF-IDF vectorization to allow individual term matching."
        }
    ]

    print("\n--- Key Findings & Handling Strategies ---")
    for f in findings:
        print(f"\nFinding {f['finding_id']}: {f['title']}")
        print(f"  Detail: {f['detail']}")
        print(f"  Handling: {f['handling']}")

    return {
        'total_rows': total_rows,
        'total_cols': total_cols,
        'missing_desc_cnt': missing_desc_cnt,
        'findings': findings,
        'df': df
    }


if __name__ == "__main__":
    parts_path = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\bmw_tasks\Parts.csv"
    analyze_parts_dataset(parts_path)
