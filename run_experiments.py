import subprocess, sys
from pathlib import Path
import config as cfg

ROOT = Path(__file__).resolve().parent
EXP_DIR = ROOT / "experiments" / "language"
EXPERIMENTS = ["documents", "correct_documents", "txt-to-sql"]
scripts = [next((EXP_DIR / name).glob("compare_*.py")) for name in EXPERIMENTS]
print(f"Size: {cfg.MODEL_SIZE}, scripts: {len(scripts)}")

failed = []
for script in scripts:
    task = f"{script.parent.name}/{script.name}"
    print(f"\n=== {task} ===")
    result = subprocess.run([sys.executable, script.name], cwd=script.parent)
    if result.returncode != 0:
        failed.append(task)

print("\nAll experiments finished.")
if failed:
    print("Failed:", failed)
