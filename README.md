# Comparison of RAG and Fine-Tuning of Open-Weight Language Models Across Data Volumes

This repository contains the experiments for my bachelor’s thesis. I tested how retrieval-augmented generation (RAG) and LoRA fine-tuning affect question answering on HotpotQA and SQL generation on Spider. I compared four settings: Base, Base + RAG, LoRA, and LoRA + RAG.

I chose Gemma 3 and Qwen3.5 because both offer 4B and 27B variants. Although the models were released at different times, I evaluated them on the same examples with the same metrics within each experiment. I also measured how long they took to generate an answer and how much GPU memory they used.

## Experiment stages

| Stage | What I tested |
| --- | --- |
| [01 — Pilot experiments](01_pilot/README.md) | I built the first RAG pipeline, compared embedding models, tested how many documents to retrieve per question, and selected LoRA checkpoints. |
| [02 — English experiments](02_english/README.md) | I tested document retrieval and question–answer retrieval on HotpotQA, including control tests with known evidence or answers. I also tested SQL generation on Spider with and without retrieved examples. |
| [03 — Multilingual experiments](03_multilingual/README.md) | I translated the data into Russian and Slovak and kept the same example IDs in all three languages. I repeated the five experiments and measured retrieval quality separately. The English results in this stage use the examples selected for the multilingual dataset. |

Each stage README explains the setup, links to the notebooks, and reports the results.

## How to repeat the experiments

### Setup

Use Python 3.12, an NVIDIA GPU with CUDA, and a running Ollama server. From the repository root, install the Python packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In [config.py](config.py), set `MODEL_SIZE` to `4B` or `27B`. Ollama uses `http://localhost:11434` by default in this project. Pull the model tags used by the experiment you want to run. The English and multilingual experiments use these embedding tags:

```bash
ollama pull embeddinggemma:300m
```

The pilot notebooks list the additional Ollama model tags they use.

### Run and evaluate

- **Pilot and English stages.** For LoRA runs, train the adapters using the notebooks in the stage’s `train/` folder. Then open the notebook you want to run in `experiments/`. The trained adapters are stored locally under `LoRa_adapters/`.
- **Multilingual stage.** The prepared datasets are already in [03_multilingual/data](03_multilingual/data/). Run the following commands from the repository root. Repeat them with the other `MODEL_SIZE` to compare both sizes.

```bash
python 03_multilingual/run_training.py
python 03_multilingual/run_experiments.py
```

Run the matching notebook in the stage’s `analysis/` folder to calculate the metrics. For the separate multilingual retrieval test, run the [retrieval notebook](03_multilingual/experiments/rag_experiment.ipynb) and then its [analysis notebook](03_multilingual/analysis/rag_analysis.ipynb).

The repository includes saved answers and metric summaries in each stage’s `results/` folder. To recalculate metrics from those answers, start with the analysis notebooks. For a fresh generation run, use an empty output folder because several experiment notebooks append to `answers.csv`.