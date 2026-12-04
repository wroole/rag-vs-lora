#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch, gc
import pandas as pd
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from pathlib import Path
import sys
sys.path.insert(0, str(Path("../../..").resolve()))
import config as cfg


# In[ ]:


MODEL = cfg.QWEN["model_id"]
name = cfg.QWEN["name"]
LANG = cfg.CURRENT_LANG
PROMPT = cfg.PROMPTS_SQL[LANG]
r = 16
lr = 1e-4
df = pd.read_csv(f"../../../data/{LANG}/spider.csv", keep_default_na=False)
data = df[df["split"] == "train"]
print(LANG, len(data))
schema_data = load_dataset("richardr1126/spider-schema", split="train")
schemas = {sample["db_id"]: sample for sample in schema_data}
SEED = cfg.SEED
set_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
output_dir = Path(f"../../../LoRa_adapters/{LANG}/txt-to-sql")
output_dir.mkdir(parents=True, exist_ok=True)


# In[ ]:


def build_prompt(question, db_id):
    schema = schemas[db_id]
    return (
        f"{PROMPT['instruction']}\n\n"
        f"{PROMPT['schema']}:\n{schema['Schema (values (type))']}\n\n"
        f"{PROMPT['primary_keys']}:\n{schema['Primary Keys']}\n\n"
        f"{PROMPT['foreign_keys']}:\n{schema['Foreign Keys']}\n\n"
        f"{PROMPT['question']}: {question}"
    )

def prepare_for_trainer(sample):
    return {
        "prompt": [{"role": "user", "content": build_prompt(sample["question"], sample["db_id"])}],
        "completion": [{"role": "assistant", "content": sample["query"]}],
        "chat_template_kwargs": {"enable_thinking": False},
    }

train_data = Dataset.from_list([
    prepare_for_trainer(sample) for _, sample in data.iterrows()
])
print(train_data)
print(train_data[0])


# In[ ]:


tokenizer = AutoTokenizer.from_pretrained(MODEL)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)


# In[ ]:


adapter_dir = output_dir / name
set_seed(SEED)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL,
    quantization_config=quantization_config,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora_config = LoraConfig(
    r=r,
    lora_alpha=2 * r,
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
    output_dir=str(adapter_dir),
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,
    learning_rate=lr,
    num_train_epochs=3,
    max_steps=-1,
    eval_strategy="no",
    save_strategy="epoch",
    save_total_limit=3,
    bf16=True,
    completion_only_loss=True,
    max_length=None,
    logging_steps=10,
    report_to="none",
    seed=SEED,
    tf32=True,
    dataloader_num_workers=4,
)
trainer = SFTTrainer(
    model=model,
    args=training_conf,
    train_dataset=train_data,
    processing_class=tokenizer,
)
trainer.train()
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
del trainer, model
gc.collect()
torch.cuda.empty_cache()
print("Train finished.")

