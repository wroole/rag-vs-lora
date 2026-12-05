import subprocess, sys
from pathlib import Path
import config as cfg

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train" / "language"
scripts = sorted(TRAIN_DIR.glob("*/train_*.py"))
print(f"Lang: {cfg.CURRENT_LANG}, size: {cfg.MODEL_SIZE}, scripts: {len(scripts)}")

failed = []
for script in scripts:
    task = f"{script.parent.name}/{script.name}"
    result = subprocess.run([sys.executable, script.name], cwd=script.parent)
    if result.returncode != 0:
        failed.append(task)

print("\nAll trainings finished.")
if failed:
    print("Failed:", failed)
