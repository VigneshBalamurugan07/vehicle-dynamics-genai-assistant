# BMW TechWorks Coding Assignment: GenAI & ML Research Engineer

Welcome to the repository for the BMW TechWorks Generative AI & Machine Learning Research Engineer coding assignment.

This repository provides a modular, production-grade implementation of all 5 technical tasks specified in the assignment description.

---

## 📁 Repository Structure

```
genai_ml_tasks/
├── pyproject.toml               # Modern Python project configuration (uv compatible)
├── requirements.txt             # Unified requirements file for all tasks
├── .gitignore                   # Git ignore patterns
├── run_all.py                   # Master runner script executing all task pipelines
├── README.md                    # Root documentation & quickstart guide
│
├── bmw_tasks/                   # Provided raw datasets & task description
│   ├── Parts.csv
│   ├── table_1.csv
│   ├── table_2.csv
│   └── task-description.txt
│
├── task1_chatbot/               # Task 1: Local LLM Chatbot System & Streamlit UI
│   ├── app.py                   # Streamlit web application
│   ├── llm_engine.py            # Local hardware sensing & inference engine
│   ├── part_search_tool.py      # Integration bridge to Task 3 search tool
│   └── README.md                # Task 1 documentation
│
├── task2_classification/        # Task 2: Binary Classification of column 'Type'
│   ├── eda_and_preprocessing.py # Merges table_1 & table_2, dedups 370 duplicate rows, imputes & encodes
│   ├── train_classifier.py      # Trains LogisticRegression, RandomForest, HistGradientBoosting (SMOTE/Balanced)
│   ├── evaluate.py              # Evaluates metrics, ROC/PR curves, confusion matrix & feature importances
│   ├── models/                  # Saved trained model artifacts (best_model.pkl, preprocessor.pkl)
│   └── README.md                # Task 2 documentation
│
├── task3_parts_similarity/      # Task 3: Similar Fictitious Parts Search Engine
│   ├── eda_parts.py             # Descriptive analysis highlighting 3 key data findings
│   ├── part_recommender.py      # Hybrid TF-IDF & Dense Transformer Embedding similarity search
│   ├── test_similarity.py       # Verification script
│   └── README.md                # Task 3 documentation
│
├── task4_task5_time_diff/       # Tasks 4 & 5: Timestamp Hour Difference Calculators
│   ├── time_calculator.py       # Task 4 full hours & Task 5 business hours (09:00-17:00 weekdays)
│   ├── test_time_calculator.py  # Pytest test suite (15 test cases, 100% pass rate)
│   └── README.md                # Tasks 4 & 5 documentation
│
└── documentation/               # Submission documentation & machine details
    ├── SOLUTION_DOCUMENTATION.md # In-depth technical report
    └── machine_info.txt          # Hardware & environment specification log
```

---

## ⚡ Quickstart & Execution

### 1. Install Environment & Dependencies
We recommend using the modern, high-performance **`uv`** package manager (or standard `pip`):
```bash
# Using uv (Recommended)
uv pip install -r requirements.txt

# Or using standard pip
pip install -r requirements.txt
```

### 2. Run All Pipelines End-to-End
Execute the master pipeline script to run Task 2 training/evaluation, Task 3 similarity search, and Tasks 4 & 5 unit test suite:
```bash
python run_all.py
```

### 3. Launch Interactive Streamlit Web UI & Chatbot
```bash
streamlit run task1_chatbot/app.py
# Or launch directly with: python run_all.py --ui
```

---

## 📊 Summary of Task Results

### Task 1: Local LLM Chatbot
- CPU-Optimized local inference engine using `torch.set_num_threads()` for Windows Intel multi-core architecture.
- Streamlit interactive web interface displaying machine specs, chat history, quick action prompts, and direct integration with Task 3 search.

### Task 2: Binary Classification of 'Type'
- **Deduplication:** Dropped 370 exact duplicate rows across `table_1.csv` and `table_2.csv` (yielding 3,700 clean unique rows matching 1-to-1 on `ID`).
- **Best Model (`RandomForest_Balanced`):**
  - **Accuracy:** 98.92%
  - **F1-Score:** 0.9942
  - **ROC-AUC:** 1.0000
  - **PR-AUC:** 1.0000

### Task 3: Similar Fictitious Parts Search
- **3 Key Data Findings:**
  1. *33.6% missing `DESCRIPTION` fields*: Resolved via dynamic spec feature concatenation.
  2. *Mixed unit formatting*: Normalized via regular expressions.
  3. *Pipe-separated multi-value tags*: Tokenized during TF-IDF vectorization.
- Hybrid TF-IDF and Sentence-Transformers (`all-MiniLM-L6-v2`) engine returning top 5 similar parts per query.

### Tasks 4 & 5: Timestamp Calculators
- **Task 4:** Full hour rounded difference (`calculate_hour_difference`).
- **Task 5:** Weekday business hours (09:00 - 17:00) difference (`calculate_business_hour_difference`).
- **Unit Tests:** 15 pytest test cases passed successfully.

---

## 🔒 Version Control Note
As requested, this Git repository remains strictly **local** on your machine and is ready to be zipped for submission.
