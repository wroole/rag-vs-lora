import subprocess, sys, os
from pathlib import Path
import config as cfg

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train" / "language"
LANGS = ["ru", "sk"]
scripts = sorted(TRAIN_DIR.glob("*/train_*.py"))
print(f"Langs: {LANGS}, size: {cfg.MODEL_SIZE}, scripts: {len(scripts)}")

failed = []
for lang in LANGS:
    env = {**os.environ, "EXP_LANG": lang}
    for script in scripts:
        task = f"{lang}: {script.parent.name}/{script.name}"
        print(f"\n=== {task} ===")
        result = subprocess.run([sys.executable, script.name], cwd=script.parent, env=env)
        if result.returncode != 0:
            failed.append(task)

print("\nAll trainings finished.")
if failed:
    print("Failed:", failed)