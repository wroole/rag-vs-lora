#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from pathlib import Path
import pandas as pd
from datasets import load_dataset
import numpy as np
from ollama import Client
import torch, gc, csv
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
        "adapter_dir": "../../../LoRa_adapters/{lang}/txt-to-sql/" + cfg.GEMMA["name"],
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "model_class": Qwen3_5ForConditionalGeneration,
        "adapter_dir": "../../../LoRa_adapters/{lang}/txt-to-sql/" + cfg.QWEN["name"],
    },
]
LANGS = ["en", "ru", "sk"]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
schema_data = load_dataset("richardr1126/spider-schema", split="train")
schemas = {sample["db_id"]: sample for sample in schema_data}
embed_model = "embeddinggemma:latest"
client = Client(host=cfg.OLLAMA_HOST)
top_k = 5
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../../results/{cfg.MODEL_SIZE.lower()}/language/txt-to-sql")
result_dir.mkdir(exist_ok=True, parents=True)


# In[ ]:


def schema_text(db_id, P):
    schema = schemas[db_id]
    return (
        f"{P['schema']}:\n{schema['Schema (values (type))']}\n\n"
        f"{P['primary_keys']}:\n{schema['Primary Keys']}\n\n"
        f"{P['foreign_keys']}:\n{schema['Foreign Keys']}"
    )

prepared_data = {}
for lang in LANGS:
    P = cfg.PROMPTS_SQL[lang]
    df = pd.read_csv(f"../../../data/{lang}/spider.csv", keep_default_na=False)
    data = df[df["split"] == "validation"]
    corpus_data = df[df["split"] == "train"]
    texts = []
    for _, sample in corpus_data.iterrows():
        texts.append(
            f"{schema_text(sample['db_id'], P)}\n\n"
            f"{P['question']}: {sample['question']}\n"
            f"{P['sql']}: {sample['query']}"
        )
    document_response = client.embed(
        model=embed_model,
        input=["title: none | text: " + question for question in corpus_data["question"]],
        truncate=False,
    )
    document_vectors = np.array(document_response.embeddings)
    document_vectors = document_vectors / np.linalg.norm(document_vectors, axis=1, keepdims=True)
    prepared_data[lang] = []
    for i, (_, sample) in enumerate(data.iterrows()):
        question_response = client.embed(
            model=embed_model,
            input="task: search result | query: " + sample["question"],
            truncate=False,
        )
        question_vector = np.array(question_response.embeddings[0])
        scores = document_vectors @ question_vector
        ranked_indices = np.argsort(scores)[::-1]
        top_indices = ranked_indices[:top_k]
        selected_texts = [texts[index] for index in top_indices]
        prepared_data[lang].append({
            "id": sample["id"],
            "db_id": sample["db_id"],
            "question": sample["question"],
            "answer": sample["query"],
            "selected_texts": selected_texts,
        })
        print(f"{lang}: processed {i + 1}/{len(data)} samples", end="\r")
    print()
client.embed(model=embed_model, input="", keep_alive=0)


# In[ ]:


def build_prompt(question, db_id, selected_texts, lang):
    P = cfg.PROMPTS_SQL[lang]
    examples = ""
    if selected_texts:
        examples = (
            f"{P['examples']}\n\n"
            + "\n\n".join(
                f"{P['example']} {i + 1}:\n{text}"
                for i, text in enumerate(selected_texts)
            )
            + f"\n\n{P['target']}:\n\n"
        )
    return (
        f"{P['instruction']}\n\n"
        + examples
        + f"{schema_text(db_id, P)}\n\n"
        + f"{P['question']}: {question}"
    )


# In[ ]:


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


# In[ ]:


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


# In[ ]:


def save_results_to_csv(results, output):
    is_new = not output.exists()
    with open(output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(results)


# In[ ]:


def load_done(output):
    if not output.exists():
        return set()
    old = pd.read_csv(output, keep_default_na=False, dtype=str)
    return set(zip(old["id"], old["lang"], old["model"], old["variant"], old["use_rag"]))


# In[ ]:


output = result_dir / "answers.csv"
done = load_done(output)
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
                    if (str(example["id"]), lang, model_config["name"], variant, str(use_rag)) in done:
                        continue
                    prompt = build_prompt(example["question"], example["db_id"], example["selected_texts"] if use_rag else None, lang)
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
                        "db_id": example["db_id"],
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

