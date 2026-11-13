#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch, gc
from datasets import load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from pathlib import Path
import sys
sys.path.insert(0, str(Path("../..").resolve()))
import config as cfg


# In[ ]:


MODEL = cfg.QWEN["model_id"]
experiments = [
    {"name": "r8_lr1e-4", "r": 8, "learning_rate": 1e-4},
    {"name": "r16_lr1e-4", "r": 16, "learning_rate": 1e-4},
    {"name": "r32_lr1e-4", "r": 32, "learning_rate": 1e-4},
    {"name": "r8_lr5e-5", "r": 8, "learning_rate": 5e-5},
    {"name": "r8_lr2e-4", "r": 8, "learning_rate": 2e-4},
]
n_samples = 1000
data = load_dataset("hotpotqa/hotpot_qa", 'distractor', split=f"train[:{n_samples}]")
SEED = cfg.SEED
set_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
output_dir = Path("../../LoRa_adapters/exp")
output_dir.mkdir(parents=True, exist_ok=True)


# In[ ]:


def prepare_sample(sample):
    supporting_titles = set(sample["supporting_facts"]["title"])
    selected_documents = []
    for title, sentences in zip(
        sample["context"]["title"],
        sample["context"]["sentences"],
    ):
        if title in supporting_titles:
            document = title + "\n" + " ".join(sentences)
            selected_documents.append(document)
    return {
        "context_text": "\n\n".join(selected_documents)
    }

def format_sample(sample):
    user_message = (
        "Answer in English using only the context below. "
        "Return only a short answer without explanation. "
        "For yes/no questions, return only yes or no.\n\n"
        f"Context: {sample['context_text']}\n\n"
        f"Question: {sample['question']}"
    )
    return {
        "messages": [
            {
                "role": "user",
                "content": user_message,
            },
            {
                "role": "assistant",
                "content": sample["answer"],
            },
        ]
    }

def prepare_for_trainer(sample):
    return {
        "prompt": [sample["messages"][0]],
        "completion": [sample["messages"][1]],
        "chat_template_kwargs": {"enable_thinking": False},
    }

filtered_data = data.map(prepare_sample)
messages_data = filtered_data.map(format_sample, remove_columns=filtered_data.column_names)
data_for_trainer = messages_data.map(prepare_for_trainer, remove_columns=messages_data.column_names)
split_data = data_for_trainer.train_test_split(test_size=0.2, seed=SEED)
train_data = split_data["train"]
test_data = split_data["test"]


# In[ ]:


tokenizer = AutoTokenizer.from_pretrained(MODEL)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)


# In[ ]:


for i in experiments:
    set_seed(SEED)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache=False
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
    r=i["r"],
    lora_alpha=2 * i["r"],
    lora_dropout=0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=(
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|"
        r"in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|"
        r"gate_proj|up_proj|down_proj)$"
        ),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    training_conf = SFTConfig(
        output_dir=str(output_dir / cfg.QWEN["name"] / i["name"]),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=i["learning_rate"],
        num_train_epochs=3,
        max_steps=-1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        bf16=True,
        completion_only_loss=True,
        max_length=None,
        logging_steps=10,
        report_to="none",
        seed=SEED
    )
    trainer = SFTTrainer(
        model=model,
        args=training_conf,
        train_dataset=train_data,
        eval_dataset=test_data,
        processing_class=tokenizer
    )
    trainer.train()
    adapter_dir = output_dir / cfg.QWEN["name"] / i["name"]
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished experiment: {i['name']}.")
