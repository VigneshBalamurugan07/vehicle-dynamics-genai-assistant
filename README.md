# Generative AI & Machine Learning Research Engineer Assignment

This repository provides a modular, production-grade implementation of all 5 technical tasks specified in the assignment description.

---

## ⚡ Setup & Installation with `uv` Package Manager

We recommend using the modern, high-performance **`uv`** package manager (developed in Rust by Astral) for 10-100x faster virtual environment management and package resolution.

### 1. Install `uv` (if not already installed)
```bash
pip install uv
```

### 2. Create and Activate Virtual Environment with `uv`
```bash
# Create a virtual environment using uv
uv venv

# Activate on Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate on Linux/macOS
source .venv/bin/activate
```

### 3. Install Dependencies with `uv`
```bash
# High-speed dependency installation
uv pip install -r requirements.txt
```

---

## 🚀 Execution & Verification Guide

### Execute Master Pipeline Script
Run all task pipelines end-to-end (Task 2 ML training & evaluation, Task 3 similarity engine testing, and Tasks 4 & 5 pytest suite):
```bash
# Run using uv
uv run python run_all.py

# Or standard python execution
python run_all.py
```

### Launch Interactive Streamlit Web UI & Chatbot
Launch the interactive web portal and chatbot system:
```bash
# Run Streamlit UI with uv
uv run streamlit run task1_chatbot/app.py

# Or launch directly with pipeline
python run_all.py --ui
```

### Run Tasks 4 & 5 Pytest Unit Tests
```bash
uv run pytest task4_task5_time_diff/test_time_calculator.py -v
```

---

## 📊 Task Solutions Overview

### Task 1: Local LLM Chatbot & UI (`task1_chatbot/`)
- **Local Inference Engine:** CPU-optimized local inference with PyTorch multi-threading (`torch.set_num_threads()`), RAM/CPU hardware logging, and intent routing.
- **Task 3 Integration:** Automatically routes part queries (e.g. *"Find 5 similar parts for A1"*) to the Task 3 Similarity Engine, formatting results into comparison tables.
- **Streamlit Application:** Interactive web app displaying machine specs, chat history, quick action prompts, and workflow tabs.

### Task 2: Binary Classification of Column 'Type' (`task2_classification/`)
- **Data Quality & Deduplication:** Merges `table_1.csv` and `table_2.csv` from the `data/` folder on `ID`. Drops **370 exact duplicate rows**, yielding 3,700 clean unique records matching 1-to-1.
- **Imbalance Handling:** Uses SMOTE oversampling and balanced class weighting for target `Type` (`y`: 92.3% vs `n`: 7.7%).
- **Results:** `RandomForest_Balanced` achieved **98.92% Accuracy**, **0.9942 F1-Score**, **1.0000 ROC-AUC**, and **1.0000 PR-AUC**. Generates and saves confusion matrix, ROC/PR curves, and feature importance plots in `task2_classification/models/`.

### Task 3: Similar Fictitious Parts Search (`task3_parts_similarity/`)
- **3 Key Data Findings:**
  1. *33.6% missing `DESCRIPTION` fields*: Resolved by dynamically constructing composite feature strings from non-null technical specs (`Material`, `Rating`, `Size`, `Voltage`, `Current`).
  2. *Inconsistent unit formatting*: Standardized via regex text normalization.
  3. *Pipe-separated multi-value tags*: Tokenized during vectorization.
- **Hybrid Similarity Engine:** TF-IDF and Sentence-Transformers (`all-MiniLM-L6-v2`) engine returning the top 5 alternative parts per query.

### Tasks 4 & 5: Timestamp Hour Calculators (`task4_task5_time_diff/`)
- **Task 4:** `calculate_hour_difference` calculates total rounded hours between timestamps (`YYYY/MM/DD HH:MM`). Example: `"2022/02/15 00:05"` to `"2022/02/15 01:00"` (55 mins) -> **1 hour**.
- **Task 5:** `calculate_business_hour_difference` restricts counting strictly to **09:00 - 17:00 on Weekdays (Mon-Fri)**. Example: Friday 16:00 to Monday 10:00 -> **2 business hours**.
- **Pytest Suite:** 15 unit tests passing with 100% pass rate.
