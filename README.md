# Qwen2.5-1.5B-Instruct-FC

> **Small model, big tool use.** Fine-tuned Qwen2.5-1.5B for reliable function calling — **85.65% BFCL v4 Non-Live**, beating 71 models including 685B.

**Model:** [`sagnik3788/Qwen2.5-1.5B-Instruct-FC`](https://huggingface.co/sagnik3788/Qwen2.5-1.5B-Instruct-FC) — merged bf16, no PEFT needed.

```
pip install transformers torch
# tokenizer.apply_chat_template(..., tools=tools) -> <tool_call>JSON</tool_call>
```

[![BFCL 85.65%](https://img.shields.io/badge/BFCL%20v4-85.65%25%20Non--Live-brightgreen)](https://gorilla.cs.berkeley.edu/leaderboard.html)
[![Base Qwen2.5-1.5B](https://img.shields injected)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Method QLoRA](https://img.shields.io/badge/method-QLoRA%20SFT%20r16-orange)](#training)

---

## Why this exists

Sub-2B models usually fail at tool use (Llama-3.2-1B: 38% BFCL Non-Live). Agents need cheap, fast, *accurate* `<tool_call>` generation at the edge.

This repo shows a **1.5B** can beat **72B–685B** on the core task:

| Model | Size | BFCL Non-Live |
|-------|------|---------------|
| **Qwen2.5-1.5B-Instruct-FC (this)** | **1.5B** | **85.65%** |
| DeepSeek-V3.2-Exp | 685B | 85.52% |
| Qwen2.5-72B-Instruct | 72B | 84.9% |
| GPT-4o | — | 82.1% |
| Llama-3.2-1B-Instruct | 1B | 38.38% |

See full leaderboard in [`serve/templates/index.html`](serve/templates/index.html) — ★ #1 Non-Live, beats 71/109.

---

## Quickstart — Function Calling

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch, json, re

model_id = "sagnik3788/Qwen2.5-1.5B-Instruct-FC"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True)

query = "What is 235 × 47?"
tools = [{"type":"function","function":{
    "name":"calculate","description":"Evaluate a math expression",
    "parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}
}}]

prompt = tokenizer.apply_chat_template([{"role":"user","content":query}], tools=tools, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
text = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=False)
tool_call = json.loads(re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL).group(1))
print(tool_call)  # {'name': 'calculate', 'arguments': {'expression': '235*47'}}
```

**More ways:** `vLLM`, 4-bit `bitsandbytes`, and a local Flask playground — see [Model Card](outputs/qwen1.5b-lora-10k/README.md#how-to-use-function-calling) and [`serve/`](serve/).

**Input/output:**

- Input: `tools` = OpenAI-style `{"type":"function","function":{"name","description","parameters":{...}}}` + `query` string
- Output: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` — always valid JSON inside

---

## How it was trained

### Pipeline at a glance

```
500 tools → 30k raw (APIGen) → 10k verified → Qwen chat template → QLoRA SFT (3 epochs) → bf16 merged model
```

| Stage | Detail |
|-------|--------|
| **Base** | `Qwen/Qwen2.5-1.5B-Instruct` (Qwen2ForCausalLM, 28L, 32768 ctx) via `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` |
| **Data** | APIGen 3-stage synthetic: Stage1 tool gen → Stage2 30k raw (2–4 tools/ex, 1 gold + distractors, `response_format=json_object`) → Stage3 jsonschema verification → **10k verified** |
| **Split** | 9500 train / 500 eval (seed 42 shuffle) — `data_30k/train.jsonl`, `eval.jsonl` |
| **Format** | `tokenizer.apply_chat_template(msgs, tools=qwen_tools)` with `<tools>` + `<tool_call>` — see `prep.py` |
| **Method** | **QLoRA SFT** via Unsloth `FastLanguageModel` + `trl.SFTTrainer` |
| **LoRA** | `r=16, alpha=32, dropout=0, bias=none`, targets `q/k/v/o + gate/up/down`, `use_gradient_checkpointing="unsloth"` |
| **Train** | `max_seq=2048, batch 2×4=8 eff, lr 2e-4 cosine warmup 0.05, 3 epochs, adamw_8bit, wd 0.01, bf16` |
| **Steps** | 3564 steps (~3.3h, 1.28e17 FLOPs), eval/save every 200, keep 2 ckpts, `load_best_model_at_end` on `eval_loss` |
| **Loss** | `train 1.65→0.07`, `eval 0.099` (best) — see `training_metrics.csv` |
| **Merge** | `model.save_pretrained_merged(..., save_method="merged_16bit")` → **2.9G bf16** `model.safetensors` (no PEFT at inference) |

Full hparams: [`train.py`](train.py), [`prep.py`](prep.py), [`generate_synthetic.py`](generate_synthetic.py).

---

## Benchmarks — BFCL v4

> Official harness, AST accuracy. Non-Live = single-turn synthetic (trained); Live = real APIs; Multi-Turn/Memory/WebSearch = out-of-scope.

| Split | This model | Note |
|-------|------------|------|
| **Non-Live Overall** | **85.65%** | **Specialist — trained for this** |
| ├─ Simple Python | 75.08% | |
| ├─ Multiple | 87.00% | |
| ├─ Parallel | 91.00% | |
| └─ Parallel Multiple | 89.50% | |
| **Live** | 73.58% (Live Simple 75.97%) | Zero-shot generalization |
| **Multi-Turn / Memory / Web Search** | 0% | Not in mix — single-turn only |
| **Overall BFCL** | 25.92% | Dragged by untrained splits — compare Non-Live like-for-like |

Raw results: [`benchmarks/result/Qwen_Qwen2.5-1.5B-Instruct/`](benchmarks/result/Qwen_Qwen2.5-1.5B-Instruct/), [`data_overall.csv`](data_overall.csv).

---

## Repo layout

```
slm-tune/
├── train.py                 # QLoRA SFT — full TrainingArguments
├── prep.py                  # -> train.jsonl / eval.jsonl via apply_chat_template
├── generate_synthetic.py    # APIGen 3-stage pipeline (30k -> 10k)
├── data_30k/
│   ├── raw_30k.jsonl        # 30k raw
│   ├── my_10k_verified.jsonl# 10k verified (source for SFT)
│   ├── train.jsonl          # 9.5k formatted
│   └── eval.jsonl           # 0.5k formatted
├── outputs/qwen1.5b-lora-10k/ # HF model (push this)
│   ├── README.md            # Model card (for HF Hub)
│   ├── model.safetensors    # 2.9G bf16 merged
│   ├── tokenizer.json       # Qwen2 tokenizer + <tool_call> template
│   ├── config.json
│   └── generation_config.json
├── training_metrics.csv     # Full curves (2945 rows)
├── data_overall.csv         # BFCL leaderboard slice
├── benchmarks/              # BFCL harness outputs
└── serve/
    ├── app.py               # Flask 4-bit fallback server
    ├── requirements.txt
    └── templates/index.html # Playground + Non-Live leaderboard
```

---

## Repro

```bash
# 1) Synthetic data (needs OPENAI_BASE_URL, e.g. opencode/muse-spark-1.2 on :4096)
python generate_synthetic.py --model opencode/muse-spark-1.2

# 2) Qwen formatting
python prep.py

# 3) Train (16GB VRAM OK)
pip install unsloth trl transformers datasets accelerate bitsandbytes
python train.py

# 4) Serve / test
pip install -r serve/requirements.txt
python serve/app.py  # http://localhost:8000

# 5) BFCL eval
# Use official BFCL harness with tools passed via apply_chat_template — see benchmarks/
```

---

## Limitations

- Single-turn only; multi-turn/memory/web-search score 0% — extend the data mix if you need those.
- May call a tool when none fits (no irrelevance tuning) — add a confidence gate in your agent.
- Synthetic 500-tool distribution ≠ your schema — few-shot or DPO on your tools recommended for production.

---

## Citation

```bibtex
@misc{qwen2.5-1.5b-fc2026,
  title  = {Qwen2.5-1.5B-Instruct-FC: 1.5B Function Calling via QLoRA SFT},
  author = {Sagnik},
  year   = {2026},
  url    = {https://huggingface.co/sagnik3788/Qwen2.5-1.5B-Instruct-FC}
}
```

See model card for full APIGen / BFCL / Qwen citations.

## License

Apache-2.0 (inherits Qwen). Commercial use OK.

## Acknowledgements

Qwen team · Unsloth · Hugging Face TRL/Transformers · Microsoft APIGen · Berkeley Gorilla BFCL
