#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from ollama import Client
from datasets import load_dataset
from pathlib import Path
import pandas as pd
import numpy as np
from urllib.request import urlretrieve
urlretrieve("https://raw.githubusercontent.com/hotpotqa/hotpot/master/hotpot_evaluate_v1.py", "hotpot_evaluate_v1.py")
from hotpot_evaluate_v1 import normalize_answer, exact_match_score, f1_score
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, Qwen3_5ForConditionalGeneration
from peft import PeftModel
import sys
sys.path.insert(0, str(Path("../..").resolve()))
import config as cfg


# In[ ]:


client = Client(host=cfg.OLLAMA_HOST)
models = [cfg.GEMMA["ollama"], cfg.QWEN["ollama"]]
embed_model = "nomic-embed-text:v1.5"
result_dir = Path(f"../../results/{cfg.MODEL_SIZE.lower()}/data")
result_dir.mkdir(parents=True, exist_ok=True)
n_samples = 100
data = load_dataset("hotpotqa/hotpot_qa", 'distractor', split=f"validation[:{n_samples}]")
df = pd.DataFrame(data)
top_k = 3
options = {"temperature": 0, "num_ctx": 8192, "num_predict": 256}
output = result_dir / "answers.csv"


# In[ ]:


results = []

for i, sample in enumerate(data):
    question = sample['question']
    texts = []
    for title, sentences in zip(sample['context']['title'], sample['context']['sentences']):
        texts.append(title + "\n" + " ".join(sentences))
    document_response = client.embed(
        model=embed_model,
        input=["search_document: " + text for text in texts],
        truncate=False
    )
    question_response = client.embed(
        model=embed_model,
        input="search_query: " + question,
        truncate=False
    )
    document_vectors = np.array(document_response.embeddings)
    question_vector = np.array(question_response.embeddings[0])
    scores = document_vectors @ question_vector
    top_indices = np.argsort(scores)[::-1][:top_k]
    selected_texts = [texts[index] for index in top_indices]
    context = "\n\n".join(selected_texts)
    selected_titles = [
        sample["context"]["title"][index]
        for index in top_indices
    ]

    instruction = (
        "Answer in English. Return only a short answer without explanation. "
        "For yes/no questions, return only yes or no. "
    )

    prompt_without_rag = (
        instruction
        + "If you do not know, return unknown.\n\n"
        + f"Question: {question}"
    )

    prompt_with_rag = (
        instruction
        + "Use only the context below. "
        + "If the context does not contain enough information, return unknown.\n\n"
        + f"Context:\n{context}\n\nQuestion: {question}"
    )
    for model in models:
        thinking = False if model.startswith("qwen") else None
        response_without_rag = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt_without_rag}],
            options=options,
            think=thinking
        )

        response_with_rag = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt_with_rag}],
            options=options,
            think=thinking
        )
        answer_without_rag = response_without_rag.message.content.strip()
        answer_with_rag = response_with_rag.message.content.strip()

        results.append({
            "id": sample["id"],
            "model": model,
            "question": question,
            "correct_answer": sample["answer"],
            "without_rag": answer_without_rag,
            "with_rag": answer_with_rag,
            "selected_titles": " | ".join(selected_titles),
            "context": context
        })
        print(f"{i + 1}/{len(data)} | {model}")
        print("Correct:", sample["answer"])
        print("Without RAG:", answer_without_rag)
        print("With RAG:", answer_with_rag)
        print()

pd.DataFrame(results).to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)



# In[ ]:


results_df = pd.read_csv(result_dir/"answers.csv", keep_default_na=False)

for mode in ["without_rag", "with_rag"]:
    results_df[f"em_{mode}"] = results_df.apply(
        lambda row: int(exact_match_score(row[mode], row["correct_answer"])),
        axis=1
    )

    results_df[f"f1_{mode}"] = results_df.apply(
        lambda row: f1_score(row[mode], row["correct_answer"])[0],
        axis=1
    )

    results_df[f"unknown_{mode}"] = (
        results_df[mode].map(normalize_answer) == "unknown"
    )

results_df[[
    "model",
    "correct_answer",
    "without_rag",
    "with_rag",
    "em_without_rag",
    "em_with_rag",
    "f1_without_rag",
    "f1_with_rag"
]].head(10)


# In[ ]:


metric_columns = [
    "em_without_rag",
    "em_with_rag",
    "f1_without_rag",
    "f1_with_rag",
    "unknown_without_rag",
    "unknown_with_rag"
]
summary = (
    results_df.groupby("model")[metric_columns]
    .mean()
    .mul(100)
    .round(2)
)
summary["questions"] = results_df.groupby("model").size()

summary = summary.reset_index()

summary
