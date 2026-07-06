import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset

model_name = "meta-llama/Llama-3.2-3B-Instruct"
adapter_path = "./sql-lora-output/checkpoint-27993"

tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")

finetuned_model = PeftModel.from_pretrained(base_model, adapter_path)

dataset = load_dataset("b-mc2/sql-create-context")
eval_samples = dataset["train"].select(range(50, 60))

def generate_sql(model, context, question):
    prompt = f"""### Context:
{context}

### Question:
{question}

### SQL:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    return full_text.split("### SQL:")[-1].strip()

for ex in eval_samples:
    print("="*50)
    print("QUESTION:", ex["question"])
    print("CONTEXT:", ex["context"])
    print("GROUND TRUTH:", ex["answer"])
    
    finetuned_sql = generate_sql(finetuned_model, ex["context"], ex["question"])
    print("FINE-TUNED OUTPUT:", finetuned_sql)
    
    with finetuned_model.disable_adapter():
        base_sql = generate_sql(finetuned_model, ex["context"], ex["question"])
    print("BASE OUTPUT:", base_sql)
