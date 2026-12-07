#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from pathlib import Path
import pandas as pd
import numpy as np
from ollama import Client
import torch, gc, csv, json
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, Qwen3_5ForConditionalGeneration
from peft import PeftModel
from time import perf_counter
import sys
sys.path.insert(0, str(Path("../../..").resolve()))
import config as cfg


# In[ ]:


MODELS = [
    {
        "name": cfg.GEMMA["name"],
        "model_id": cfg.GEMMA["model_id"],
        "model_class": Gemma3ForConditionalGeneration,
        "adapter_dir": "../../../LoRa_adapters/{lang}/document/" + cfg.GEMMA["name"],
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "model_class": Qwen3_5ForConditionalGeneration,
        "adapter_dir": "../../../LoRa_adapters/{lang}/document/" + cfg.QWEN["name"],
    },
]
LANGS = ["en", "ru", "sk"]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
embed_model = "embeddinggemma:300m"
client = Client(host=cfg.OLLAMA_HOST)
top_k = 5
batch_size = 8
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../../results/{cfg.MODEL_SIZE.lower()}/language/correct_documents")
result_dir.mkdir(exist_ok=True, parents=True)


# In[ ]:


prepared_data = {}
indexing_time_s = {}
for lang in LANGS:
    df = pd.read_csv(f"../../../data/{lang}/hotpotQA.csv", keep_default_na=False)
    data = df[df["split"] == "train"]
    texts = []
    for _, sample in data.iterrows():
        correct_titles = set(json.loads(sample["supporting_titles"]))
        titles = json.loads(sample["context_titles"])
        paragraphs = json.loads(sample["context_sentences"])
        for title, sentences in zip(titles, paragraphs):
            if title in correct_titles:
                text = " ".join(s.strip() for s in sentences).strip()
                texts.append(title + "\n" + text)
    texts = list(dict.fromkeys(texts))
    print(f"{lang}: {len(texts)} documents")

    document_vectors = []
    start = perf_counter()
    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start:batch_start + batch_size]
        document_response = client.embed(
            model=embed_model,
            input=["title: none | text: " + text for text in batch],
            truncate=True,
        )
        document_vectors.extend(document_response.embeddings)
        print(f"{lang}: {len(document_vectors)}/{len(texts)} documents embedded", end="\r")
    print()
    document_vectors = np.array(document_vectors, dtype=np.float32)
    document_vectors = document_vectors / np.linalg.norm(document_vectors, axis=1, keepdims=True)
    indexing_time_s[lang] = perf_counter() - start

    prepared_data[lang] = []
    for i, (_, sample) in enumerate(data.iterrows()):
        question = sample["question"]
        start = perf_counter()
        question_response = client.embed(
            model=embed_model,
            input="task: search result | query: " + question,
            truncate=True,
        )
        question_vector = np.array(question_response.embeddings[0], dtype=np.float32)
        question_vector = question_vector / np.linalg.norm(question_vector)
        scores = document_vectors @ question_vector
        ranked_indices = np.argsort(scores)[::-1]
        top_indices = ranked_indices[:top_k]
        selected_texts = [texts[index] for index in top_indices]
        selected_titles = [text.split("\n", 1)[0] for text in selected_texts]
        retrieval_time_ms = (perf_counter() - start) * 1000
        prepared_data[lang].append({
            "id": sample["id"],
            "question": question,
            "answer": sample["answer"],
            "selected_texts": selected_texts,
            "selected_titles": selected_titles,
            "retrieval_time_ms": retrieval_time_ms,
        })
        print(f"{lang}: {i + 1}/{len(data)} samples processed", end="\r")
    print()
client.embed(model=embed_model, input="", keep_alive=0)


# In[ ]:


def build_prompt(question, selected_texts, lang):
    P = cfg.PROMPTS[lang]
    if selected_texts:
        context = "\n\n".join(selected_texts)
        return (
            f"{P['instruction']} {P['with_context']}\n\n"
            f"{P['context']}:\n{context}\n\n"
            f"{P['question']}: {question}"
        )
    return (
        f"{P['instruction']} {P['no_context']}\n\n"
        f"{P['question']}: {question}"
    )


# In[7]:


def load_model(model_config):
    model_class = model_config["model_class"]
    tokenizer = AutoTokenizer.from_pretrained(model_config["model_id"])
    model = model_class.from_pretrained(
        model_config["model_id"],
        quantization_config=quantization_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


# In[8]:


@torch.inference_mode()
def generate_answer(model, tokenizer, model_config, prompt):
    kwargs = {}
    if model_config["name"].startswith("qwen"):
        kwargs["enable_thinking"] = False
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **kwargs
    ).to(model.device)
    input_length = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id
    )
    generated_tokens = outputs[0, input_length:]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


# In[9]:


def save_results_to_csv(results, output):
    is_new = not output.exists()
    with open(output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(results)


# In[ ]:


output = result_dir / "answers.csv"
for model_config in MODELS:
    model, tokenizer = load_model(model_config)
    for lang in LANGS:
        for variant in ["base", "lora"]:
            if variant == "lora":
                adapter_dir = Path(model_config["adapter_dir"].format(lang=lang))
                model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
                model.eval()
            for use_rag in [False, True]:
                for i, example in enumerate(prepared_data[lang]):
                    prompt = build_prompt(example["question"], example["selected_texts"] if use_rag else None, lang)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = perf_counter()
                    answer = generate_answer(model, tokenizer, model_config, prompt)
                    torch.cuda.synchronize()
                    answer_time_ms = (perf_counter() - start) * 1000
                    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    save_results_to_csv([{
                        "id": example["id"],
                        "lang": lang,
                        "model": model_config["name"],
                        "variant": variant,
                        "use_rag": use_rag,
                        "question": example["question"],
                        "correct_answer": example["answer"],
                        "answer_time_ms": answer_time_ms,
                        "peak_memory_mb": peak_memory_mb,
                        "prediction": answer,
                    }], output)
                    print(f"{lang} | Example {i} | {model_config['name']} | {variant} | {'RAG' if use_rag else 'No RAG'}")
        model = model.unload()
        model.eval()
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

