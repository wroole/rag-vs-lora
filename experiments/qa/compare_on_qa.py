#!/usr/bin/env python
# coding: utf-8

# In[9]:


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
        "adapter_dir": Path(f"../../LoRa_adapters/qa/{cfg.GEMMA['name']}"),
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "model_class": Qwen3_5ForConditionalGeneration,
        "adapter_dir": Path(f"../../LoRa_adapters/qa/{cfg.QWEN['name']}"),
    },
]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
n_samples = 1000
data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n_samples}]")
corpus_data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{n_samples}]")
embed_model = "embeddinggemma:latest"
client = Client(host=cfg.OLLAMA_HOST)
top_k = 5
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../results/{cfg.MODEL_SIZE.lower()}/qa")
result_dir.mkdir(exist_ok=True, parents=True)


# In[ ]:


texts = []
for sample in corpus_data:
    texts.append(
        f"Question: {sample['question']}\n"
        f"Answer: {sample['answer']}"
    )
prepared_data = []
document_response = client.embed(
    model=embed_model,
    input=["title: none | text: " + text for text in texts],
    truncate=True,
)
document_vectors = np.array(document_response.embeddings)
document_vectors = document_vectors / np.linalg.norm(
    document_vectors, axis=1, keepdims=True
)
for i, sample in enumerate(data):
    question = sample["question"]
    question_response = client.embed(
        model=embed_model,
        input="task: search result | query: " + question,
        truncate=True,
    )
    question_vector = np.array(question_response.embeddings[0])
    scores = document_vectors @ question_vector
    ranked_indices = np.argsort(scores)[::-1]
    top_indices = ranked_indices[:top_k]
    selected_texts = [texts[index] for index in top_indices]
    prepared_data.append({
        "id": sample["id"],
        "question": question,
        "answer": sample["answer"],
        "selected_texts": selected_texts,
    })
    print(f"Processed {i + 1}/{len(data)} samples", end="\r")


# In[ ]:


def build_prompt(question, selected_texts):
    instruction = (
        "Answer in English. Return only a short answer without explanation. "
        "For yes/no questions, return only yes or no. "
    )
    if selected_texts:
        context = "\n\n".join(selected_texts)
        return (
            instruction
            + "Use only the context below. "
            + "If the context does not contain enough information, return unknown.\n\n"
            + f"Context:\n{context}\n\n"
            + f"Question: {question}"
        )
    return (
        instruction
        + "If you do not know, return unknown.\n\n"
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


# In[ ]:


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
        if variant == "lora":
            model = PeftModel.from_pretrained(model, model_config["adapter_dir"], is_trainable=False)
            model.eval()
        for use_rag in [False, True]:
            for i, example in enumerate(prepared_data):
                prompt = build_prompt(example["question"], example["selected_texts"] if use_rag else None)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                answer = generate_answer(model, tokenizer, model_config, prompt)
                torch.cuda.synchronize()
                answer_time_ms = (perf_counter() - start) * 1000
                peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                save_results_to_csv([{
                    "id": example["id"],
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

