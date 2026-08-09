"""
Prompt Management Layer Module

Decouples all prompt templates, system instructions, and response formatting from python code.
Reads prompt templates from the prompts/ directory.
"""

import os
from typing import Dict, Any

_PROMPT_CACHE: Dict[str, str] = {}


class PromptManager:
    """Prompt Manager class for externalized system and instruction templates."""

    def __init__(self, prompts_dir: str = None):
        if prompts_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            prompts_dir = os.path.join(base_dir, "prompts")

        self.prompts_dir = prompts_dir

    def get_prompt(self, template_name: str, **kwargs) -> str:
        """
        Load and format a prompt template by filename (e.g. 'system_prompt', 'greeting_template').

        Args:
            template_name (str): Name of the prompt file (without extension or with .txt).
            **kwargs: Template format variables.

        Returns:
            str: Processed prompt string.
        """
        if not template_name.endswith(".txt"):
            filename = f"{template_name}.txt"
        else:
            filename = template_name

        file_path = os.path.join(self.prompts_dir, filename)

        if file_path not in _PROMPT_CACHE:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Prompt template missing: {file_path}")

            with open(file_path, 'r', encoding='utf-8') as f:
                _PROMPT_CACHE[file_path] = f.read()

        raw_template = _PROMPT_CACHE[file_path]

        if kwargs:
            try:
                return raw_template.format(**kwargs)
            except KeyError as e:
                print(f"Warning: Missing format variable {e} in prompt template '{filename}'")
                return raw_template

        return raw_template


if __name__ == "__main__":
    pm = PromptManager()
    sys_prompt = pm.get_prompt("system_prompt")
    print("--- System Prompt ---")
    print(sys_prompt)

    greeting = pm.get_prompt("greeting_template", cpu_name="Intel CPU", device_mode="CPU")
    print("\n--- Greeting Template ---")
    print(greeting)
