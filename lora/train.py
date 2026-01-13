from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import torch
import json

model_path = "/data00/models/Qwen3-8B"
data_path = "/data00/tjx/lora/r1_data_example.jsonl"
save_path = "/data00/tjx/lora/result"


model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def build_prompt(sample):
    instruction = sample.get("instruction", "")
    question = sample.get("question", "")
    think = sample.get("think", "")
    answer = sample.get("answer", "")

    prompt = (
        "<|im_start|>system\n"
        "你是一个有帮助的 AI 助手。\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{instruction}\n{question}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{think}\n{answer}\n"
        "<|im_end|>"
    )
    return prompt


samples = []
with open(data_path, "r", encoding="utf-8") as f:
    for line in f:
        samples.append({"text": build_prompt(json.loads(line))})

dataset = Dataset.from_list(samples)

def tokenize_fn(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=2048,   # Qwen3-8B 可以给大一点
        padding=False
    )
    # tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(
    tokenize_fn,
    remove_columns=["text"],
    num_proc=4
)

lora_target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=lora_target_modules,
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
    inference_mode=False
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir=save_path,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    max_steps=200,
    logging_steps=10,
    save_steps=50,
    fp16=True,
    optim="adamw_torch_fused",
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    report_to="none",
    save_total_limit=3,
    remove_unused_columns=False
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

trainer.train()
