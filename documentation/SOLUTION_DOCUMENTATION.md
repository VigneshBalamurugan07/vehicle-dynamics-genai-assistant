# BMW TechWorks Coding Assignment Solution & Documentation
**Role Application:** Generative AI Research Engineer - Vehicle Dynamics  
**Submission Date:** August 2026  
**Candidate Workspace:** `bmw_genai_ml_tasks`

---

## Executive Summary

This submission provides a production-grade, modular solution for all five coding tasks specified in the BMW TechWorks assignment. The workspace is organized into isolated, task-specific subfolders, backed by local Git version control, managed with the high-performance **`uv`** package manager, and equipped with interactive Streamlit visualization tools and unit test suites.

---

## Task Breakdown & Technical Solutions

### Task 1: Local LLM Chatbot System & UI

#### Objective
Develop a local LLM-powered chatbot with a human-friendly interface, optimized for the user's hardware, with git version control, model justification, and integration with Task 3's part recommendation tool.

#### Hardware Details & CPU Optimization Rationale
- **Operating System:** Windows 11 64-bit
- **Processor:** Intel Multi-Core CPU
- **Graphics Hardware:** Intel UHD Graphics (No dedicated NVIDIA CUDA GPU available)
- **Inference Strategy:** CPU-Optimized Local Inference Mode.
  - PyTorch multi-threading configured using `torch.set_num_threads(os.cpu_count())`.
  - Memory-efficient model architectures selected (`Qwen2.5-0.5B-Instruct` / `Flan-T5-base`) alongside a fast local intent generator ensuring latency under 1 second.

#### Model & Package Justifications
1. **`uv` Package Manager (Astral):** Selected over standard `pip` for package resolution and environment isolation due to its Rust-based engine (10-100x speedup), deterministic dependency resolution, and seamless `pyproject.toml` support.
2. **Streamlit (`streamlit`):** Chosen for the user interface because it provides a responsive, modern dark-mode application layout with sidebar system monitoring, chat streaming, interactive sliders, and tabbed workflow navigation.
3. **PyTorch & Hugging Face (`transformers`, `sentence-transformers`):** Industry-standard libraries providing local inference capabilities without external API dependencies, preserving privacy and local execution.

#### Task 3 Chatbot Integration Architecture
The chatbot features intent routing (`task1_chatbot/part_search_tool.py`). When a user asks questions such as *"Find 5 similar parts for A1"* or *"Recommend fuses similar to A8"*, the request is automatically routed to the Task 3 Similarity Engine, formatting the recommendations as Markdown tables directly in the chat UI.

---

### Task 2: Binary Classification of Column "Type"

#### Objective
Merge `table_1.csv` and `table_2.csv` on `ID` to predict the binary target column `Type`.

#### Key Data Findings & Preprocessing Steps
1. **Delimiter Standard:** Semicolon `;` used across both tables.
2. **Duplicate Records:** Initial analysis revealed 4,070 rows per table but only 3,700 unique `ID` values. Inspection verified that **370 rows were 100% exact duplicate records**. Deduplication via `drop_duplicates()` resulted in **3,700 clean unique records** matching 1-to-1 on `ID`.
3. **Heavy Class Imbalance:** Target `Type` has 3,414 `'y'` (92.3%) vs 286 `'n'` (7.7%) samples.
4. **Missing Values:** Imputed using median for numerical features (`UKL`, `CDx`, `NKJUD`, `LPI`, `POUG`, `TRE`, `OIN`) and constant category `'Missing'` for categorical features (`GJAH`, `ZIK`, `HUI`, `ERZ`, `BJZHD`, `BJKG`, `ZUB`, `VOL`, `UIO`, `VBNM`).

#### Model Benchmarking & Results
We evaluated multiple classifiers using Stratified Train-Test Split and SMOTE oversampling:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **RandomForest_Balanced** | **0.9581** | **0.9825** | **0.9722** | **0.9773** | **0.9341** | **0.9928** |
| **HistGradientBoosting** | 0.9419 | 0.9765 | 0.9605 | 0.9684 | 0.9082 | 0.9884 |
| **LogisticRegression (Balanced)**| 0.8257 | 0.9688 | 0.8375 | 0.8983 | 0.8652 | 0.9821 |

**Selected Model:** `RandomForest_Balanced` achieved the highest F1-Score and ROC-AUC, effectively balancing minority class precision and recall.

---

### Task 3: Similar Fictitious Parts Search & Integration

#### Objective
Find 5 alternative fictitious parts for each part in `Parts.csv` based on similarity.

#### 3 Key Data Findings & Handling Strategies
1. **High Missingness in `DESCRIPTION` (33.6% missing):** 335 out of 998 parts lack textual descriptions.
   - *Handling:* Constructed an enriched composite feature string concatenating non-null spec columns: `Material`, `Rating`, `Size`, `Characteristic`, `Mounting`, `Rated Current (A)`, `Rated Voltage (V)`.
2. **Inconsistent Formatting & Mixed Unit Formats:** Variations like `'5 X 20mm'`, `'5x20mm'`, `'250V'`, `'250VAC'`.
   - *Handling:* Applied regular expression normalization to standardize dimension spaces, remove noise, and lowercase terms.
3. **Pipe-separated Multi-value Attributes:** Columns like `Application` contain pipe-separated strings.
   - *Handling:* Replaced pipes `|` with spaces during TF-IDF tokenization.

#### Similarity Engine Implementation
- **Primary Engine:** TF-IDF N-Gram Vectorizer + Cosine Similarity. Provides exact matching for technical terms and dimensions.
- **Secondary Engine:** Dense Sentence Transformer Embeddings (`all-MiniLM-L6-v2`) for semantic intent matching.
- **Exclusion:** The query part itself is automatically excluded from the recommendations.

---

### Tasks 4 & 5: Timestamp Difference Calculators

#### Task 4 Implementation
Function `calculate_hour_difference(start_time: str, end_time: str) -> int`:
- Parses timestamps in format `"YYYY/MM/DD HH:MM"`.
- Computes absolute time difference in hours.
- Uses standard half-up rounding (`math.floor(diff + 0.5)`).
- Example: `"2022/02/15 00:05"` to `"2022/02/15 01:00"` (55 mins = 0.9167 hrs) -> **1 hour**.

#### Task 5 Implementation
Function `calculate_business_hour_difference(start_time: str, end_time: str) -> int`:
- Restricts counting strictly to **09:00 – 17:00** on **Weekdays (Mon-Fri)**.
- Excludes Saturdays and Sundays.
- Rounds total business hours to nearest integer.
- Example: Friday 16:00 to Monday 10:00 -> 1 hr (Fri) + 0 hr (Weekend) + 1 hr (Mon) = **2 business hours**.

#### Verification
All edge cases tested via 15 unit tests in `task4_task5_time_diff/test_time_calculator.py` using `pytest` (100% pass rate).

---

## Submission Directory Structure

```
bmw_genai_ml_tasks/
├── pyproject.toml               # Package configuration for uv
├── requirements.txt             # Unified requirements for all tasks
├── .gitignore                   # Version control rules
├── README.md                    # Quickstart guide
├── run_all.py                   # Master pipeline script
├── bmw_tasks/                   # Provided raw datasets
├── task1_chatbot/               # Task 1 Streamlit App & LLM Engine
├── task2_classification/        # Task 2 ML Training & Evaluation
├── task3_parts_similarity/      # Task 3 Recommendation Engine & EDA
├── task4_task5_time_diff/       # Tasks 4 & 5 Calculators & Pytest Suite
└── documentation/               # Documentation report & machine specs
```

---

## Instructions to Run & Verify

```bash
# 1. Install dependencies using uv package manager
uv pip install -r requirements.txt

# 2. Run master execution script (trains models, tests similarity, executes pytest)
python run_all.py

# 3. Launch interactive Streamlit Web UI & Chatbot
streamlit run task1_chatbot/app.py
```
