#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from pathlib import Path
from datasets import load_dataset
import numpy as np
from ollama import Client
import torch, gc, csv
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, Qwen3_5ForConditionalGeneration
from peft import PeftModel
import sys
sys.path.insert(0, str(Path("../..").resolve()))
import config as cfg


# In[ ]:


MODELS = [
    {
        "name": cfg.GEMMA["name"],
        "model_id": cfg.GEMMA["model_id"],
        "adapter_dir": Path(f"../../LoRa_adapters/{cfg.GEMMA['name']}"),
        "model_class": Gemma3ForConditionalGeneration,
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "adapter_dir": Path(f"../../LoRa_adapters/{cfg.QWEN['name']}"),
        "model_class": Qwen3_5ForConditionalGeneration,
    },
]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
n_samples = 100
data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n_samples}]")
embed_model = "nomic-embed-text:v1.5"
client = Client(host=cfg.OLLAMA_HOST)
top_k = 3
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../results/{cfg.MODEL_SIZE.lower()}/base")
result_dir.mkdir(exist_ok=True, parents=True)


# In[ ]:


prepared_data = []
for i, sample in enumerate(data):
    question = sample["question"]
    texts = []
    for title, sentences in zip(sample["context"]["title"], sample["context"]["sentences"]):
        texts.append(title + "\n" + " ".join(sentences))
    document_response = client.embed(
        model=embed_model,
        input=["search_document: " + text for text in texts],
        truncate=False,
    )
    question_response = client.embed(
        model=embed_model,
        input="search_query: " + question,
        truncate=False,
    )
    document_vectors = np.array(document_response.embeddings)
    question_vector = np.array(question_response.embeddings[0])
    scores = document_vectors @ question_vector
    top_indices = np.argsort(scores)[::-1][:top_k]
    selected_texts = [texts[i] for i in top_indices]
    selected_titles = [sample["context"]["title"][i] for i in top_indices]
    prepared_data.append(
        {
            "id": sample["id"],
            "question": question,
            "answer": sample["answer"],
            "selected_texts": selected_texts,
            "selected_titles": selected_titles,
        }
    )
    print(f"{i + 1}/{n_samples} samples processed")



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
    for use_lora in [False, True]:
        if use_lora:
            model = PeftModel.from_pretrained(model, model_config["adapter_dir"], is_trainable=False)
            model.eval()
        for use_rag in [False, True]:
            for i, example in enumerate(prepared_data):
                prompt = build_prompt(
                    question=example["question"],
                    selected_texts=example["selected_texts"] if use_rag else None,
                )

                answer = generate_answer(
                    model=model,
                    tokenizer=tokenizer,
                    model_config=model_config,
                    prompt=prompt
                )
                save_results_to_csv(
                    [
                        {
                            "id": example["id"],
                            "model": model_config["name"],
                            "variant": "lora" if use_lora else "base",
                            "use_rag": "with_rag" if use_rag else "without_rag",
                            "question": example["question"],
                            "correct_answer": example["answer"],
                            "prediction": answer,
                        }
                    ],
                    output,
                )
                print(f"Processed {i + 1}/{len(prepared_data)} samples for model {model_config['name']} {'with LoRA' if use_lora else 'base'} and {'RAG' if use_rag else 'no RAG'}")


    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
