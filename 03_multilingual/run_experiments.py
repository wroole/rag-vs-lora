import subprocess, sys, json
from pathlib import Path

STAGE = Path(__file__).resolve().parent
EXPERIMENTS = ["qa", "correct_qa", "documents", "correct_documents", "txt-to-sql"]


def notebook_to_script(notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    script = notebook.parent / f"{notebook.stem}_run.py"
    script.write_text("\n\n".join(code) + "\n", encoding="utf-8")
    return script


failed = []
for name in EXPERIMENTS:
    notebook = STAGE / "experiments" / f"{name}_experiment.ipynb"
    script = notebook_to_script(notebook)
    print(f"\n=== {script.name} ===")
    result = subprocess.run([sys.executable, script.name], cwd=script.parent)
    if result.returncode != 0:
        failed.append(name)

print("\nAll experiments finished.")
if failed:
    print("Failed:", failed)
