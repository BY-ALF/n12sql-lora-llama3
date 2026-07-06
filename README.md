# NL2SQL-LoRA: Fine-Tuning Llama 3.2 for Text-to-SQL

Fine-tuned Llama-3.2-3B-Instruct using LoRA to convert natural language questions into SQL queries, given a database schema.

## Problem

General-purpose LLMs can often write correct SQL, but their output isn't reliable for automated pipelines — responses come wrapped in markdown, explanations, and inconsistent formatting. This project fine-tunes a small open model to produce clean, directly-executable SQL from a question + schema, with no extra text.

## Method

- **Base model:** Llama-3.2-3B-Instruct
- **Technique:** LoRA (rank=16, alpha=32, target modules: q_proj, v_proj)
- **Dataset:** [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) — ~75K examples of (schema, question, SQL) triples
- **Training:** 3 epochs, local training on AMD Radeon RX 7900 XTX using ROCm + PyTorch (no CUDA/bitsandbytes — trained at bf16 instead of 4-bit quantization due to ROCm compatibility)
- **Frameworks:** `transformers`, `peft`, `trl`

## Results

Evaluated on 100 held-out examples, exact-match accuracy:


Base Llama-3.2-3B-Instruct   30%
Fine-tuned (LoRA)            76%

**Note:** manual review showed the base model's SQL *logic* was often correct, but it consistently wrapped output in markdown code fences and added explanations — which fails exact-match scoring even when the query itself is right. The fine-tuned model learned to output clean, directly-executable SQL matching the expected format. This is a real, practical improvement for automated use, though it partly reflects a formatting win rather than pure reasoning improvement.

## Example outputs

**Correct case:**

Question: Find distinct cities of addresses of people?
Schema: CREATE TABLE addresses (city VARCHAR, address_id VARCHAR); CREATE TABLE people_addresses (address_id VARCHAR)
Fine-tuned:  SELECT DISTINCT T1.city FROM addresses AS T1 JOIN people_addresses AS T2 ON T1.address_id = T2.address_id
Ground truth: SELECT DISTINCT T1.city FROM addresses AS T1 JOIN people_addresses AS T2 ON T1.address_id = T2.address_id

**Failure case :** 

Question: Find distinct cities of address of students?
Fine-tuned:   ...JOIN people_addresses AS T2 ON T1.student_id = T2.address_id...   (wrong join condition)
Ground truth: ...JOIN people_addresses AS T2 ON T1.address_id = T2.address_id...

More complex 3-table joins remain the main failure mode — an area for future improvement (e.g., more join-heavy examples in training data).

See [examples/sample_outputs.md](examples/sample_outputs.md) for more comparisons.

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login
python3 train.py
python3 evaluate.py
```

## Model

Fine-tuned adapter available on HuggingFace Hub: []

## Limitations

- Trained on a single dataset style (mostly simple schemas); may not generalize to very complex, deeply nested real-world schemas.
- Exact-match metric is strict — doesn't credit semantically equivalent queries with different structure.
- No execution-based evaluation (yet) — would be a good next step for more rigorous accuracy testing.
