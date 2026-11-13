#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from pathlib import Path
from datasets import load_dataset
import torch, gc, csv, json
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
        "adapter_dir": Path(f"../../LoRa_adapters/exp/{cfg.GEMMA['name']}"),
        "model_class": Gemma3ForConditionalGeneration,
    },
    {
        "name": cfg.QWEN["name"],
        "model_id": cfg.QWEN["model_id"],
        "adapter_dir": Path(f"../../LoRa_adapters/exp/{cfg.QWEN['name']}"),
        "model_class": Qwen3_5ForConditionalGeneration,
    },
]
LORA_ADAPTERS = [
    {"name": "r8_lr1e-4", "r": 8, "learning_rate": 1e-4},
    {"name": "r16_lr1e-4", "r": 16, "learning_rate": 1e-4},
    {"name": "r32_lr1e-4", "r": 32, "learning_rate": 1e-4},
    {"name": "r8_lr5e-5", "r": 8, "learning_rate": 5e-5},
    {"name": "r8_lr2e-4", "r": 8, "learning_rate": 2e-4},
]
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
n_samples = 1000
data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n_samples}]")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
max_tokens = 256
result_dir = Path(f"../../results/{cfg.MODEL_SIZE.lower()}/lora")
result_dir.mkdir(exist_ok=True, parents=True)


# In[ ]:


def build_prompt(question):
    instruction = (
        "Answer in English. Return only a short answer without explanation. "
        "For yes/no questions, return only yes or no. "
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
    for lora in LORA_ADAPTERS:
        adapter_dir = model_config["adapter_dir"] / lora["name"]
        checkpoints = sorted(
            adapter_dir.glob("checkpoint-*"),
            key=lambda path: int(path.name.split("-")[-1]),
        )
        for checkpoint in checkpoints:
            with open(checkpoint / "trainer_state.json", encoding="utf-8") as file:
                state = json.load(file)
            epoch = state["epoch"]
            model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False)
            model.eval()
            for i, example in enumerate(data):
                prompt = build_prompt(
                    question=example["question"],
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
                            "variant": lora["name"],
                            "r": lora["r"],
                            "learning_rate": lora["learning_rate"],
                            "checkpoint": checkpoint.name,
                            "epoch": epoch,
                            "question": example["question"],
                            "correct_answer": example["answer"],
                            "prediction": answer,
                        }
                    ],
                    output,
                )
                print(f"Processed {i + 1}/{n_samples} samples for model {model_config['name']} {lora['name']}, epoch {epoch}")
            model = model.unload()
            model.eval()
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
