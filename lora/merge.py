import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_path = "/data00/models/Qwen3-8B"
lora_checkpoint = "/data00/tjx/lora/result/checkpoint-150"
save_path = "/data00/tjx/lora/merged_model"

tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载 base model
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# 加载 LoRA adapter
model = PeftModel.from_pretrained(
    model,
    lora_checkpoint,
    torch_dtype=torch.float16
)

model = model.merge_and_unload()
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)