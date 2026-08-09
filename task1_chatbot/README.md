# Task 1: Local LLM Chatbot System & Interface

## Overview
Develop a chatbot system powered by local LLM inference taking advantage of local CPU/GPU hardware, featuring a Streamlit interactive web interface, local Git version control, model justifications, and direct integration with Task 3's part recommendation tool.

## Key Files
- `app.py`: Streamlit web interface application.
- `llm_engine.py`: Local LLM inference engine supporting hardware sensing, CPU thread optimization, and intent routing.
- `part_search_tool.py`: Integration bridge connecting Task 3 Part Similarity Search into the chatbot.

## Quickstart
```bash
streamlit run task1_chatbot/app.py
```
