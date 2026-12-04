MODEL_SIZE = "4B"
CURRENT_LANG = "en"
MODEL_SPECS = {
    "4B": {
        "gemma": {
            "name": "gemma3-4b",
            "model_id": "google/gemma-3-4b-it",
            "ollama": "gemma3:4b",
        },
        "qwen": {
            "name": "qwen3.5-4b",
            "model_id": "Qwen/Qwen3.5-4B",
            "ollama": "qwen3.5:4b",
        },
    },
    "27B": {
        "gemma": {
            "name": "gemma3-27b",
            "model_id": "google/gemma-3-27b-it",
            "ollama": "gemma3:27b",
        },
        "qwen": {
            "name": "qwen3.5-27b",
            "model_id": "Qwen/Qwen3.5-27B",
            "ollama": "qwen3.5:27b",
        },
    },
}
TRANSLATOR = "utter-project/EuroLLM-9B-Instruct-2512"
LANGS = {
    "en": {"name": "English", "yes": "yes", "no": "no"},
    "ru": {"name": "Russian", "yes": "да",  "no": "нет"},
    "sk": {"name": "Slovak",  "yes": "áno", "no": "nie"},
}
GEMMA = MODEL_SPECS[MODEL_SIZE]["gemma"]
QWEN = MODEL_SPECS[MODEL_SIZE]["qwen"]
SEED = 67
OLLAMA_HOST = "http://localhost:11434"
