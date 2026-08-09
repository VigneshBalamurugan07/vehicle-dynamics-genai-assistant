"""
Centralized Configuration Loader Module

Loads settings, model parameters, API keys, and file paths from config/config.json
and environment variables.
"""

import os
import json
from typing import Dict, Any

_CONFIG_CACHE = None


def load_config() -> Dict[str, Any]:
    """Load configuration dictionary from config/config.json with environment variable overrides."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, "config", "config.json")

    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        # Fallback default configuration
        config = {
            "llm_config": {
                "primary_model": "google/Flan-T5-base",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "cpu_num_threads": os.cpu_count() or 4
            },
            "paths": {
                "data_dir": os.path.join(base_dir, "data"),
                "parts_csv": os.path.join(base_dir, "data", "Parts.csv"),
                "table_1_csv": os.path.join(base_dir, "data", "table_1.csv"),
                "table_2_csv": os.path.join(base_dir, "data", "table_2.csv"),
                "models_dir": os.path.join(base_dir, "task2_classification", "models")
            }
        }

    # Absolute path resolution
    paths = config.get("paths", {})
    for key, val in paths.items():
        if not os.isabs(val):
            paths[key] = os.path.abspath(os.path.join(base_dir, val))

    # Environment variable overrides for secret keys
    llm_cfg = config.get("llm_config", {})
    if os.getenv("API_KEY"):
        llm_cfg["api_key"] = os.getenv("API_KEY")
    if os.getenv("HF_TOKEN"):
        llm_cfg["hf_token"] = os.getenv("HF_TOKEN")

    _CONFIG_CACHE = config
    return _CONFIG_CACHE


if __name__ == "__main__":
    cfg = load_config()
    print("Configuration Loaded Successfully:")
    print(json.dumps(cfg, indent=2))
