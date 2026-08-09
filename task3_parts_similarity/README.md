# Task 3: Similar Fictitious Parts Search

## Overview
Find 5 alternative fictitious parts for each part in `Parts.csv` based on similarity in `DESCRIPTION` and technical spec attributes.

## Key Files
- `eda_parts.py`: Descriptive analysis highlighting 3 key findings (33.6% missing descriptions, unit formatting noise, pipe-separated tags).
- `part_recommender.py`: Hybrid TF-IDF and Dense Embedding similarity search engine.
- `test_similarity.py`: Verification harness testing recommendation queries for sample part IDs.

## Quickstart
```bash
python -m task3_parts_similarity.test_similarity
```
