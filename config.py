import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PILOT = ROOT / "01_pilot"
ENGLISH = ROOT / "02_english"
MULTILINGUAL = ROOT / "03_multilingual"
MODEL_SIZE = os.environ.get("EXP_SIZE", "4B")
CURRENT_LANG = os.environ.get("EXP_LANG", "en")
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
    "en": {"name": "English", "yes": "yes", "no": "no",  "unknown": "unknown"},
    "ru": {"name": "Russian", "yes": "да",  "no": "нет", "unknown": "неизвестно"},
    "sk": {"name": "Slovak",  "yes": "áno", "no": "nie", "unknown": "neznáme"},
}
PROMPTS = {
    "en": {
        "instruction": "Answer in English. Return only a short answer without explanation. For yes/no questions, return only yes or no.",
        "no_context": "If you do not know, return unknown.",
        "with_context": "Use only the context below. If the context does not contain enough information, return unknown.",
        "context": "Context",
        "question": "Question",
        "answer": "Answer",
    },
    "ru": {
        "instruction": "Отвечай на русском языке. Дай только короткий ответ без объяснений. На вопросы да/нет отвечай только да или нет.",
        "no_context": "Если ты не знаешь ответа, ответь неизвестно.",
        "with_context": "Используй только контекст ниже. Если в контексте недостаточно информации, ответь неизвестно.",
        "context": "Контекст",
        "question": "Вопрос",
        "answer": "Ответ",
    },
    "sk": {
        "instruction": "Odpovedz po slovensky. Uveď iba krátku odpoveď bez vysvetlenia. Na otázky áno/nie odpovedz iba áno alebo nie.",
        "no_context": "Ak nevieš odpoveď, odpovedz neznáme.",
        "with_context": "Použi iba kontext nižšie. Ak kontext neobsahuje dostatok informácií, odpovedz neznáme.",
        "context": "Kontext",
        "question": "Otázka",
        "answer": "Odpoveď",
    },
}
PROMPTS_SQL = {
    "en": {
        "instruction": "Generate one SQLite query for the question using the database schema below. Return only SQL without Markdown or explanation.",
        "examples": "Below are solved examples from other databases. Use them as guidance for constructing SQL. For the target question, use only tables and columns from the target database schema.",
        "example": "Example",
        "target": "Target task",
        "schema": "Schema",
        "primary_keys": "Primary keys",
        "foreign_keys": "Foreign keys",
        "question": "Question",
        "sql": "SQL",
    },
    "ru": {
        "instruction": "Составь один SQLite-запрос для вопроса, используя схему базы данных ниже. Верни только SQL без Markdown и объяснений.",
        "examples": "Ниже приведены решённые примеры из других баз данных. Используй их как подсказку для составления SQL. Для целевого вопроса используй только таблицы и столбцы из схемы целевой базы данных.",
        "example": "Пример",
        "target": "Целевая задача",
        "schema": "Схема",
        "primary_keys": "Первичные ключи",
        "foreign_keys": "Внешние ключи",
        "question": "Вопрос",
        "sql": "SQL",
    },
    "sk": {
        "instruction": "Vytvor jeden SQLite dopyt pre otázku pomocou schémy databázy nižšie. Vráť iba SQL bez Markdownu a bez vysvetlenia.",
        "examples": "Nižšie sú vyriešené príklady z iných databáz. Použi ich ako pomôcku pri tvorbe SQL. Pre cieľovú otázku použi iba tabuľky a stĺpce zo schémy cieľovej databázy.",
        "example": "Príklad",
        "target": "Cieľová úloha",
        "schema": "Schéma",
        "primary_keys": "Primárne kľúče",
        "foreign_keys": "Cudzie kľúče",
        "question": "Otázka",
        "sql": "SQL",
    },
}
GEMMA = MODEL_SPECS[MODEL_SIZE]["gemma"]
QWEN = MODEL_SPECS[MODEL_SIZE]["qwen"]
SEED = 67
OLLAMA_HOST = "http://localhost:11434"
