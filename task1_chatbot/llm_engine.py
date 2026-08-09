"""
Task 1: Local Large Language Model (LLM) Inference Engine

Features:
1. Config & Secret Management: Loads models, parameters, and secret keys via config/config_loader.py.
2. Externalized Prompt Layer: System prompts and response templates loaded via prompts/prompt_manager.py.
3. Hardware Sensing: Automatic detection of CPU/GPU capabilities, available RAM, and OS parameters.
4. Multi-threaded CPU optimization via PyTorch set_num_threads.
5. Intelligent Intent Routing: Automatically detects part search requests and routes to Task 3 Similarity Engine.
"""

import os
import platform
import psutil
import torch
from config.config_loader import load_config
from prompts.prompt_manager import PromptManager
from task1_chatbot.part_search_tool import search_parts_for_chatbot


class LocalChatEngine:
    """Local LLM Chat Engine supporting local CPU/GPU inference, secret management, and prompt templating."""

    def __init__(self, model_name: str = None):
        self.config = load_config()
        self.llm_cfg = self.config.get("llm_config", {})

        if model_name is None:
            model_name = self.llm_cfg.get("primary_model", "google/Flan-T5-base")

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.system_info = self._get_machine_specs()
        self.prompt_mgr = PromptManager()

        # Set PyTorch thread count for optimal CPU performance
        if self.device == "cpu":
            num_threads = self.llm_cfg.get("cpu_num_threads", os.cpu_count() or 4)
            torch.set_num_threads(num_threads)

        self.tokenizer = None
        self.model = None
        self.is_hf_loaded = False

    def _get_machine_specs(self) -> dict:
        """Retrieve local machine hardware parameters for documentation and sidebar UI."""
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        cpu_name = platform.processor() or "Multi-Core CPU"
        gpu_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else "Intel Graphics (CPU Inference Mode)"

        return {
            "OS": f"{platform.system()} {platform.release()}",
            "Python_Version": platform.python_version(),
            "CPU": cpu_name,
            "CPU_Cores": os.cpu_count(),
            "RAM_GB": ram_gb,
            "GPU_Available": gpu_available,
            "GPU_Name": gpu_name,
            "PyTorch_Device": self.device
        }

    def load_hf_model(self):
        """Lazy load Hugging Face transformer model using tokens/secrets from config if provided."""
        if self.is_hf_loaded:
            return

        hf_token = self.llm_cfg.get("hf_token", None)

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            print(f"Loading local Hugging Face model '{self.model_name}' on device '{self.device}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=hf_token)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, token=hf_token).to(self.device)
            self.is_hf_loaded = True
            print("Hugging Face model loaded successfully!")
        except Exception as e:
            print(f"HF Model loading note: {e}. Using fast local template engine.")

    def generate_response(self, user_prompt: str, history: list = None) -> str:
        """
        Generate response for user prompt using PromptManager. Detects part search intents and routes to Task 3 tool.
        """
        prompt_lower = user_prompt.lower().strip()

        # Intent Detection 1: Part Search Queries
        if any(k in prompt_lower for k in ['similar part', 'alternative part', 'part similarity', 'find parts', 'recommend part', 'search part']):
            words = user_prompt.upper().split()
            part_id = None
            for w in words:
                w_clean = w.strip(".,;:?!'\"")
                if len(w_clean) >= 2 and w_clean[0] in ['A', 'B', 'P'] and w_clean[1:].isdigit():
                    part_id = w_clean
                    break

            query_term = part_id if part_id else user_prompt
            top_n = self.config.get("task3_config", {}).get("top_n_default", 5)
            return search_parts_for_chatbot(query_term, top_n=top_n)

        # Intent Detection 2: Time Difference Query
        if 'time diff' in prompt_lower or 'business hours' in prompt_lower or 'task 4' in prompt_lower or 'task 5' in prompt_lower:
            return self.prompt_mgr.get_prompt("task5_info_template")

        # Intent Detection 3: Task 2 Model Info
        if 'task 2' in prompt_lower or 'classification' in prompt_lower or 'type model' in prompt_lower:
            return self.prompt_mgr.get_prompt("task2_info_template", best_model="RandomForest_Balanced")

        # General LLM response generation
        if self.is_hf_loaded and self.model and self.tokenizer:
            try:
                system_prompt = self.prompt_mgr.get_prompt("system_prompt")
                full_input = f"{system_prompt}\nUser: {user_prompt}\nAssistant:"

                inputs = self.tokenizer(full_input, return_tensors="pt").to(self.device)
                max_tokens = self.llm_cfg.get("max_new_tokens", 256)
                outputs = self.model.generate(**inputs, max_new_tokens=max_tokens)
                return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            except Exception as e:
                pass

        # Externalized greeting prompt template
        return self.prompt_mgr.get_prompt(
            "greeting_template",
            cpu_name=self.system_info['CPU'],
            device_mode=self.system_info['PyTorch_Device'].upper()
        )
