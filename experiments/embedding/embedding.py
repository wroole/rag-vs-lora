#!/usr/bin/env python
# coding: utf-8

# In[12]:


import numpy as np
from datasets import load_dataset
from ollama import Client
import csv
from pathlib import Path

import sys
sys.path.insert(0, str(Path("../..").resolve()))
import config as cfg


# In[13]:


EMBED_MODELS = [
    'nomic-embed-text:v1.5',
    'embeddinggemma:latest',
    'qwen3-embedding:0.6b'
]
TOP_K = [2,3,5]
n_samples = 10
client = Client(host=cfg.OLLAMA_HOST)
data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n_samples}]")
result_dir = Path("../../results/embedding")
result_dir.mkdir(parents=True, exist_ok=True)


# In[14]:


prepared_data = []
for i, sample in enumerate(data):
    prepared_data.append(
        {
        "id": sample['id'],
        "question": sample['question'],
        "correct_context_names" : sample['supporting_facts']['title'],
        "context_names": sample['context']['title'],
        "context_texts": [" ".join(sentences) for sentences in sample['context']['sentences']],
        }
    )
    print(f"{i + 1}/{n_samples} samples processed")


# In[15]:


def save_results_to_csv(results, output):
    is_new = not output.exists()
    with open(output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(results)


# In[16]:


output = result_dir / "results.csv"
for model in EMBED_MODELS:
    if model.startswith('nomic'):
        doc_prefix = "search_document: "
        question_prefix = "search_query: "
    elif model.startswith('embeddinggemma'):
        doc_prefix = "title: none | text: "
        question_prefix = "task: search result | query: "
    elif model.startswith('qwen'):
        doc_prefix = ""
        question_prefix = (
            "Instruct: Given a web search query, "
            "retrieve relevant passages that answer the query\n"
            "Query: "
        )
    for i, sample in enumerate(prepared_data):
        question = sample["question"]
        texts = []
        for title, text in zip(sample["context_names"], sample["context_texts"]):
            texts.append(title + "\n" + text)
        document_response = client.embed(
            model=model,
            input=[doc_prefix + text for text in texts],
            truncate=False,
        )
        question_response = client.embed(
            model=model,
            input=question_prefix + question,
            truncate=False,
        )
        document_vectors = np.array(document_response.embeddings)
        question_vector = np.array(question_response.embeddings[0])
        scores = document_vectors @ question_vector
        ranked_indices = np.argsort(scores)[::-1]
        document_time_ms = document_response.total_duration / 1_000_000
        question_time_ms = question_response.total_duration / 1_000_000
        load_time_ms = ((document_response.load_duration or 0)+ (question_response.load_duration or 0)) / 1_000_000
        model_vram_mib = None
        for loaded_model in client.ps().models:
            if loaded_model.model == model:
                model_vram_mib = loaded_model.size_vram / (1024 ** 2)
                break
        for k in TOP_K:
            top_indices = ranked_indices[:k]
            selected_titles = [
                sample["context_names"][index]
                for index in top_indices
            ]
            save_results_to_csv(
                [{
                    "id": sample["id"],
                    "model": model,
                    "k": k,
                    "question": question,
                    "correct_context_names": sample["correct_context_names"],
                    "selected_context_names": selected_titles,
                    "document_time_ms": document_time_ms,
                    "question_time_ms": question_time_ms,
                    "load_time_ms": load_time_ms,
                    "model_vram_mib": model_vram_mib,
                }], output
            )
        print(f"{i + 1}/{n_samples} samples processed for model {model}")
    client.embed(
        model=model,
        input="",
        keep_alive=0,
    )
