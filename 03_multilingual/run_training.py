import subprocess, sys, os, json
from pathlib import Path

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent))
import config as cfg

LANGS = ["en", "ru", "sk"]
TASKS = ["qa", "documents", "txt-to-sql"]
MODELS = ["gemma", "qwen"]


def notebook_to_script(notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    script = notebook.parent / f"{notebook.stem}_run.py"
    script.write_text("\n\n".join(code) + "\n", encoding="utf-8")
    return script


def adapter_exists(lang, task, model):
    name = cfg.MODEL_SPECS[cfg.MODEL_SIZE][model]["name"]
    return (STAGE / "LoRa_adapters" / lang / task / name / "adapter_config.json").exists()


print(f"Size: {cfg.MODEL_SIZE}")
failed = []
for lang in LANGS:
    env = {**os.environ, "EXP_LANG": lang}
    for task in TASKS:
        for model in MODELS:
            if adapter_exists(lang, task, model):
                print(f"\n=== {lang} | {task} | {model} === adapter already exists, skipped")
                continue
            notebook = STAGE / "train" / task / f"train_{model}.ipynb"
            script = notebook_to_script(notebook)
            print(f"\n=== {lang} | {task} | {model} ===")
            result = subprocess.run([sys.executable, script.name], cwd=script.parent, env=env)
            if result.returncode != 0:
                failed.append(f"{lang} {task} {model}")

print("\nAll trainings finished.")
if failed:
    print("Failed:", failed)
