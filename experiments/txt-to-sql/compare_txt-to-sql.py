#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
from datasets import load_dataset
import numpy as np
from ollama import Client
import torch, gc, csv
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, Qwen3_5ForConditionalGeneration
from peft import PeftModel
from time import perf_counter
import sys
sys.path.insert(0, str(Path("../..").resolve()))
import config as cfg


# In[ ]:


MODELS = [
    {
        "name": cfg.GEMMA["name"],
        "model_id": cfg.GEMMA["model_id"],
        "model_class": Gemma3ForConditionalGeneration,
        "adapter_dir": Path(f"../../LoRa_adapters/txt-to-sql/{cfg.GEMMA['name']}"),
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "model_class": Qwen3_5ForConditionalGeneration,
        "adapter_dir": Path(f"../../LoRa_adapters/txt-to-sql/{cfg.QWEN['name']}"),
    },
]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
n_train_samples = 1000
data = load_dataset("xlangai/spider", split="validation",)
corpus_data = load_dataset("xlangai/spider", split=f"train[:{n_train_samples}]",)
schema_data = load_dataset("richardr1126/spider-schema", split="train")
schemas = {sample["db_id"]: sample for sample in schema_data}
n_samples = len(data)
embed_model = "embeddinggemma:latest"
client = Client(host=cfg.OLLAMA_HOST)
top_k = 5
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../results/{cfg.MODEL_SIZE.lower()}/txt-to-sql")
result_dir.mkdir(exist_ok=True, parents=True)
print(n_samples)


# In[14]:


texts = []
for sample in corpus_data:
    schema = schemas[sample["db_id"]]
    texts.append(
        f"Schema:\n{schema['Schema (values (type))']}\n\n"
        f"Primary keys:\n{schema['Primary Keys']}\n\n"
        f"Foreign keys:\n{schema['Foreign Keys']}\n\n"
        f"Question: {sample['question']}\n"
        f"SQL: {sample['query']}"
    )
document_response = client.embed(
    model=embed_model,
    input=["title: none | text: " + sample["question"] for sample in corpus_data],
    truncate=False,
)
document_vectors = np.array(document_response.embeddings)
document_vectors = document_vectors / np.linalg.norm(document_vectors, axis=1, keepdims=True)
prepared_data = []
for i, sample in enumerate(data):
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
    prepared_data.append({
        "id": i,
        "db_id": sample["db_id"],
        "question": sample["question"],
        "answer": sample["query"],
        "selected_texts": selected_texts,
    })
    print(f"Processed {i + 1}/{len(data)} samples", end="\r")
client.embed(model=embed_model, input="", keep_alive=0)


# In[18]:


def build_prompt(question, db_id, selected_texts):
    instruction = (
        "Generate one SQLite query for the question "
        "using the database schema below. "
        "Return only SQL without Markdown or explanation.\n\n"
    )
    examples = ""
    if selected_texts:
        examples = (
            "Below are solved examples from other databases. "
            "Use them as guidance for constructing SQL. "
            "For the target question, use only tables and columns "
            "from the target database schema.\n\n"
            + "\n\n".join(
                f"Example {i + 1}:\n{text}"
                for i, text in enumerate(selected_texts)
            )
            + "\n\nTarget task:\n\n"
        )
    schema = schemas[db_id]
    return (
        instruction
        + examples
        + f"Schema:\n{schema['Schema (values (type))']}\n\n"
        + f"Primary keys:\n{schema['Primary Keys']}\n\n"
        + f"Foreign keys:\n{schema['Foreign Keys']}\n\n"
        + f"Question: {question}"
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


# In[21]:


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
    for variant in ["base", "lora"]:
        if model_config["name"] == "gemma3-27b":
            continue
        if variant == "base":
            continue
        if variant == "lora":
            model = PeftModel.from_pretrained(model, model_config["adapter_dir"], is_trainable=False)
            model.eval()
        for use_rag in [False, True]:
            if not use_rag:
                continue
            for i, example in enumerate(prepared_data):
                if i <= 860:
                    continue
                prompt = build_prompt(example["question"], example["db_id"], example["selected_texts"] if use_rag else None)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                answer = generate_answer(model, tokenizer, model_config, prompt)
                torch.cuda.synchronize()
                answer_time_ms = (perf_counter() - start) * 1000
                peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                save_results_to_csv([{
                    "id": example["id"],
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
                print(f"Example {i} | {model_config['name']} | {variant} | {'RAG' if use_rag else 'No RAG'}")
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

