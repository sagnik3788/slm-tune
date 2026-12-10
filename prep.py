import json, random
from pathlib import Path
base = Path.home() / "slm-tune/data_30k"
inp = base / "my_10k_verified.jsonl"
if not inp.exists():
    inp = base / "shard3/my_10k_verified.jsonl"
try:
    from unsloth import FastLanguageModel
    _, tokenizer = FastLanguageModel.from_pretrained("unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", load_in_4bit=False)
except Exception:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen2.5-1.5B-Instruct")
try:
    from unsloth.chat_templates import get_chat_template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
except Exception:
    pass

def to_qwen_tools(tools):
    out = []
    for t in tools:
        if "type" in t and "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}})
    return out

def to_text(ex):
    qwen_tools = to_qwen_tools(ex["tools"])
    a = ex["answers"][0]
    args = a["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    #loss masking
    msgs = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": ex["query"]},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": a["name"], "arguments": args}}]},
    ]
    # args must be dict when passed to apply_chat_template
    return tokenizer.apply_chat_template(msgs, tools=qwen_tools, tokenize=False, add_generation_prompt=False)

rows = [json.loads(l) for l in open(inp)]
random.seed(42)
random.shuffle(rows)
texts = [{"text": to_text(r)} for r in rows]
train, eval_ = texts[:9500], texts[9500:]
for p, d in [(base / "train.jsonl", train), (base / "eval.jsonl", eval_)]:
    with open(p, "w") as f:
        for r in d:
            f.write(json.dumps(r) + "\n")
print(f"input {len(rows)} -> train {len(train)} eval {len(eval_)}")
if texts:
    print(texts[0]["text"][:800])
