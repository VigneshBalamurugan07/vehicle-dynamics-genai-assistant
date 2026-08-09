# Task 1: Local LLM Chatbot System & Streamlit Interface

## Overview
Develops a local LLM-powered chatbot system taking advantage of local CPU hardware (Intel multi-core CPU optimization), featuring an interactive Streamlit web interface, local Git version control, model justifications, and direct integration with Task 3's part recommendation tool.

## Key Files
- `app.py`: Streamlit web interface application displaying hardware specs sidebar, chat history streaming, quick action buttons, and workflow tabs.
- `llm_engine.py`: Local LLM inference engine supporting hardware sensing, CPU thread optimization (`torch.set_num_threads()`), and intent routing.
- `part_search_tool.py`: Integration bridge connecting Task 3 Part Similarity Search into the chatbot.

## Model & Package Justifications

### 1. Selection of Large Language Model (`Qwen2.5-0.5B-Instruct` / `google/Flan-T5-base`)
- **Data Privacy:** Local open-weight models prevent sensitive enterprise data from leaving local premises, avoiding third-party API dependencies (OpenAI/Anthropic).
- **CPU Efficiency & Latency:** Compact instruction-tuned models (< 1 GB memory footprint) deliver fast response generation (< 500ms latency) on multi-core Intel CPUs without requiring dedicated GPU VRAM.
- **Structured Instruction Following:** Optimized for technical domain Q&A and tabular engineering queries.

### 2. Selection of Package Ecosystem & Tools
- **`uv` Package Manager (Astral):** Selected for high-speed package resolution (10-100x faster than `pip`), deterministic locking, and clean virtual environment isolation.
- **Streamlit (`streamlit`):** Chosen for building an interactive, dark-mode user interface with hardware monitoring, streaming chat bubbles, sliders, and tabbed workflow views.
- **PyTorch & Hugging Face (`transformers`, `sentence-transformers`):** Open-source deep learning framework providing local CPU tensor execution and vector similarity embeddings (`all-MiniLM-L6-v2`).

## Quickstart
```bash
# Launch Streamlit app with uv
uv run streamlit run task1_chatbot/app.py

# Standard launch
streamlit run task1_chatbot/app.py
```
