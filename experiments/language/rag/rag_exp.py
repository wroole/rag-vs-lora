#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
from ollama import Client
import csv, json
from pathlib import Path
from time import perf_counter
import sys
sys.path.insert(0, str(Path("../../..").resolve()))
import config as cfg


# In[ ]:


LANGS = ["en", "ru", "sk"]
TOP_K = [1, 3, 5]
embed_model = "embeddinggemma:300m"
batch_size = 8
client = Client(host=cfg.OLLAMA_HOST)
result_dir = Path("../../../results/language/rag")
result_dir.mkdir(parents=True, exist_ok=True)


# In[ ]:


def embed_documents(texts):
    vectors = []
    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start:batch_start + batch_size]
        response = client.embed(
            model=embed_model,
            input=["title: none | text: " + text for text in batch],
            truncate=True,
        )
        vectors.extend(response.embeddings)
        print(f"{len(vectors)}/{len(texts)} documents embedded", end="\r")
    print()
    vectors = np.array(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

def search(question, document_vectors):
    start = perf_counter()
    response = client.embed(
        model=embed_model,
        input="task: search result | query: " + question,
        truncate=True,
    )
    question_vector = np.array(response.embeddings[0], dtype=np.float32)
    question_vector = question_vector / np.linalg.norm(question_vector)
    ranked_indices = np.argsort(document_vectors @ question_vector)[::-1]
    return ranked_indices, (perf_counter() - start) * 1000


# In[ ]:


def paragraphs(data, only_correct):
    texts = []
    for _, sample in data.iterrows():
        correct_titles = set(json.loads(sample["supporting_titles"]))
        titles = json.loads(sample["context_titles"])
        sentences_list = json.loads(sample["context_sentences"])
        for title, sentences in zip(titles, sentences_list):
            if only_correct and title not in correct_titles:
                continue
            text = " ".join(s.strip() for s in sentences).strip()
            texts.append(title + "\n" + text)
    return list(dict.fromkeys(texts))

def build_corpora(lang):
    P = cfg.PROMPTS[lang]
    df = pd.read_csv(f"../../../data/{lang}/hotpotQA.csv", keep_default_na=False)
    validation = df[df["split"] == "validation"]
    train = df[df["split"] == "train"]
    corpora = {}
    texts = paragraphs(validation, only_correct=False)
    corpora["documents"] = {"data": validation, "texts": texts, "names": [text.split("\n", 1)[0] for text in texts]}
    texts = paragraphs(train, only_correct=True)
    corpora["correct_documents"] = {"data": train, "texts": texts, "names": [text.split("\n", 1)[0] for text in texts]}
    texts = [f"{P['question']}: {row['question']}\n{P['answer']}: {row['answer']}" for _, row in train.iterrows()]
    corpora["correct_qa"] = {"data": train, "texts": texts, "names": train["id"].tolist()}
    return corpora

def correct_names(corpus, sample):
    if corpus == "correct_qa":
        return [sample["id"]]
    return json.loads(sample["supporting_titles"])


# In[ ]:


def save_results_to_csv(results, output):
    is_new = not output.exists()
    with open(output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(results)


# In[ ]:


output = result_dir / "results.csv"
for lang in LANGS:
    corpora = build_corpora(lang)
    for corpus, c in corpora.items():
        print(f"{lang} | {corpus}: {len(c['texts'])} documents")
        document_vectors = embed_documents(c["texts"])
        results = []
        for i, (_, sample) in enumerate(c["data"].iterrows()):
            ranked_indices, retrieval_time_ms = search(sample["question"], document_vectors)
            for k in TOP_K:
                results.append({
                    "id": sample["id"],
                    "lang": lang,
                    "corpus": corpus,
                    "k": k,
                    "question": sample["question"],
                    "correct_context_names": correct_names(corpus, sample),
                    "selected_context_names": [c["names"][index] for index in ranked_indices[:k]],
                    "retrieval_time_ms": retrieval_time_ms,
                })
            print(f"{lang} | {corpus} | {i + 1}/{len(c['data'])} questions", end="\r")
        print()
        save_results_to_csv(results, output)
client.embed(model=embed_model, input="", keep_alive=0)

