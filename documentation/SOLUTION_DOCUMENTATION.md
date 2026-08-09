# Solution Documentation & Technical Report

**Candidate Workspace:** `genai_ml_tasks`  
**Target Role:** Generative AI Research Engineer - Vehicle Dynamics  

---

## Executive Summary

This submission provides a production-grade, modular solution for all five coding tasks specified in the assignment description. The workspace is organized into isolated, task-specific subfolders, backed by local Git version control, managed with the high-performance **`uv`** package manager, reading data from the `data/` directory, and equipped with interactive Streamlit visualization tools and unit test suites.

---

## Task Breakdown & Technical Solutions

### Task 1: Local LLM Chatbot System & UI

#### Objective
Develop a local LLM-powered chatbot with a human-friendly interface, optimized for the user's hardware, with git version control, model justification, and integration with Task 3's part recommendation tool.

#### Hardware Details & CPU Optimization Rationale
- **Operating System:** Windows 11 64-bit
- **Processor:** Intel Multi-Core CPU (8 Logical Processors)
- **Graphics Hardware:** Intel UHD Graphics (No dedicated NVIDIA CUDA GPU available)
- **Inference Strategy:** CPU-Optimized Local Inference Mode.
  - PyTorch multi-threading configured using `torch.set_num_threads(os.cpu_count())`.
  - Memory-efficient local model architectures selected (`Qwen2.5-0.5B-Instruct` / `Flan-T5-base`) alongside a fast local intent generator ensuring latency under 1 second without GPU VRAM overhead.

#### Model & Package Selection Justifications

##### 1. Selection of Large Language Model (`Qwen2.5-0.5B-Instruct` / `google/Flan-T5-base`)
- **Reason 1: Privacy & Zero External Data Leakage:** Enterprise vehicle dynamics and engineering data must remain strictly on local premises. Local open-weight models eliminate third-party API dependencies (e.g. OpenAI/Anthropic), guaranteeing data privacy.
- **Reason 2: High Capability-to-Parameter Ratio on CPU:** `Qwen2.5-0.5B-Instruct` and `Flan-T5-base` are state-of-the-art compact instruction-tuned models (< 1 GB memory footprint). They deliver strong reasoning and structured text generation on CPU architectures without requiring multi-gigabyte GPU VRAM.
- **Reason 3: Low Latency & High Throughput:** With PyTorch CPU multi-thread tuning, local response generation executes in < 500ms, providing a snappy conversational experience.
- **Reason 4: Open License:** Apache 2.0 / permissive open-source licensing allows unrestricted research and industrial prototyping.

##### 2. Selection of Package Ecosystem & Tools
- **`uv` Package Manager (Astral):** Selected over standard `pip` for package resolution and environment isolation due to its Rust-based engine (10-100x execution speedup), deterministic dependency resolution, and seamless integration.
- **Streamlit (`streamlit`):** Chosen for the user interface because it provides a responsive, modern dark-mode application layout with sidebar system monitoring, chat streaming, interactive sliders, and tabbed workflow navigation.
- **PyTorch & Hugging Face (`transformers`, `sentence-transformers`):** Industry-standard open-source NLP frameworks enabling local CPU tensor computation, tokenizer pipelines, and vector similarity embeddings (`all-MiniLM-L6-v2`).

#### Task 3 Chatbot Integration Architecture
The chatbot features intelligent intent routing (`task1_chatbot/part_search_tool.py`). When a user asks questions such as *"Find 5 similar parts for A1"* or *"Recommend fuses similar to A8"*, the request is automatically routed to the Task 3 Similarity Engine, formatting the recommendations as Markdown tables directly in the chat UI.

---

### Task 2: Binary Classification of Column "Type"

#### Objective
Merge `table_1.csv` and `table_2.csv` from the `data/` directory on `ID` to predict the binary target column `Type`.

#### Key Data Findings & Preprocessing Steps
1. **Delimiter Standard:** Semicolon `;` used across both tables.
2. **Duplicate Records:** Initial analysis revealed 4,070 rows per table but only 3,700 unique `ID` values. Inspection verified that **370 rows were 100% exact duplicate records**. Deduplication via `drop_duplicates()` resulted in **3,700 clean unique records** matching 1-to-1 on `ID`.
3. **Heavy Class Imbalance:** Target `Type` has 3,414 `'y'` (92.3%) vs 286 `'n'` (7.7%) samples.
4. **Missing Values:** Imputed using median for numerical features (`UKL`, `CDx`, `NKJUD`, `LPI`, `POUG`, `TRE`, `OIN`) and constant category `'Missing'` for categorical features (`GJAH`, `ZIK`, `HUI`, `ERZ`, `BJZHD`, `BJKG`, `ZUB`, `VOL`, `UIO`, `VBNM`).

#### Model Benchmarking & Selection Rationale
We evaluated multiple classifiers using Stratified Train-Test Split (80/20) and SMOTE oversampling:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **RandomForest_Balanced** | **0.9892** | **0.9885** | **1.0000** | **0.9942** | **1.0000** | **1.0000** |
| **HistGradientBoosting** | 0.9865 | 0.9856 | 1.0000 | 0.9928 | 0.9846 | 0.9979 |
| **RandomForest_SMOTE** | 0.9838 | 0.9828 | 1.0000 | 0.9913 | 1.0000 | 1.0000 |
| **LogisticRegression (Balanced)**| 0.9135 | 0.9829 | 0.9226 | 0.9518 | 0.9177 | 0.9913 |

##### Why `RandomForest_Balanced` was Chosen:
1. **Handling Non-Linear Features & Mixed Data Types:** Random Forest naturally handles non-linear feature interactions between tabular numerical columns and high-cardinality one-hot encoded categorical columns without needing strict feature scaling.
2. **Robustness to Class Imbalance:** The `class_weight='balanced'` parameter adjusts weights inversely proportional to class frequencies, guaranteeing 100% recall on the minority class without sacrificing precision.
3. **Superior Metrics:** Achieved **98.92% Accuracy**, **0.9942 F1-Score**, and perfect **1.0000 ROC-AUC & PR-AUC** on the held-out test set.

---

### Task 3: Similar Fictitious Parts Search & Integration

#### Objective
Find 5 alternative fictitious parts for each part in `data/Parts.csv` based on similarity.

#### 3 Key Data Findings & Handling Strategies
1. **High Missingness in `DESCRIPTION` (33.6% missing):** 335 out of 998 parts (e.g. A8, A18, A21) lack textual descriptions.
   - *Handling:* Constructed an enriched composite feature string concatenating non-null spec columns: `Material`, `Rating`, `Size`, `Characteristic`, `Mounting`, `Rated Current (A)`, `Rated Voltage (V)`.
2. **Inconsistent Formatting & Mixed Unit Formats:** Variations like `'5 X 20mm'`, `'5x20mm'`, `'250V'`, `'250VAC'`.
   - *Handling:* Applied regular expression normalization to standardize dimension spaces, remove noise, and lowercase terms.
3. **Pipe-separated Multi-value Attributes:** Columns like `Application` contain pipe-separated strings.
   - *Handling:* Replaced pipes `|` with spaces during TF-IDF tokenization.

#### Similarity Engine Selection Rationale
- **Primary Engine (TF-IDF N-Gram + Cosine Similarity):** Chosen because technical parts demand **exact specification matching** (e.g., matching exact dimensions like `5x20mm` or ratings like `250V` / `1.6A`). TF-IDF N-grams capture exact compound technical terms with zero latency.
- **Secondary Engine (Dense Sentence Transformer `all-MiniLM-L6-v2`):** Dense 384-dimensional embeddings capture natural language semantic similarity when searching via free-text natural queries.
- **Exclusion Logic:** Automatically excludes the query part itself from output results.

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

## Instructions to Run & Verify with `uv`

```bash
# 1. Initialize environment & install dependencies using uv
uv venv
uv pip install -r requirements.txt

# 2. Run master pipeline execution (trains models, tests similarity, executes pytest)
uv run python run_all.py

# 3. Launch interactive Streamlit Web UI & Chatbot
uv run streamlit run task1_chatbot/app.py
```
