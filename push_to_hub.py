from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "meta-llama/Llama-3.2-3B-Instruct"
adapter_path = "./sql-lora-output/checkpoint-27993"
repo_name = "BY-ALF/llama-3.2-3b-sql-lora" 

tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_path)


model.push_to_hub(repo_name)
tokenizer.push_to_hub(repo_name)

print(f"Pushed to https://huggingface.co/{repo_name}")
