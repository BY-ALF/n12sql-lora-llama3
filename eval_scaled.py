import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset

model_name = "meta-llama/Llama-3.2-3B-Instruct"
adapter_path = "./sql-lora-output/checkpoint-27993"

tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
finetuned_model = PeftModel.from_pretrained(base_model, adapter_path)

dataset = load_dataset("b-mc2/sql-create-context")
eval_samples = dataset["train"].select(range(500, 600))  # 100 fresh examples, different range than before

def generate_sql(model, context, question):
    prompt = f"""### Context:
{context}

### Question:
{question}

### SQL:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    return full_text.split("### SQL:")[-1].strip()

def extract_sql_only(text):
    # Pull SQL out of markdown fences if present, else return as-is
    match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Otherwise take first line/statement before any explanation text
    return text.split("\n\n")[0].strip()

def normalize(sql):
    return re.sub(r"\s+", " ", sql.strip().lower()).rstrip(";")

finetuned_correct = 0
base_correct = 0
total = len(eval_samples)

for i, ex in enumerate(eval_samples):
    ground_truth = normalize(ex["answer"])

    ft_raw = generate_sql(finetuned_model, ex["context"], ex["question"])
    ft_sql = normalize(extract_sql_only(ft_raw))
    if ft_sql == ground_truth:
        finetuned_correct += 1

    with finetuned_model.disable_adapter():
        base_raw = generate_sql(finetuned_model, ex["context"], ex["question"])
    base_sql = normalize(extract_sql_only(base_raw))
    if base_sql == ground_truth:
        base_correct += 1

    if (i + 1) % 10 == 0:
        print(f"Progress: {i+1}/{total}")

print("="*50)
print(f"Fine-tuned exact match accuracy: {finetuned_correct}/{total} = {finetuned_correct/total*100:.1f}%")
print(f"Base model exact match accuracy: {base_correct}/{total} = {base_correct/total*100:.1f}%")
