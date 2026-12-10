# Qwen 1.5B Tool-Calling — Minimal Serve

Minimal Flask app serving `~/slm-tune/outputs/qwen1.5b-lora-10k` (Qwen2.5 1.5B LoRA) with 4-bit quantization.

## Setup

```bash
cd ~/slm-tune/serve
pip install -r requirements.txt
```

## Run

```bash
python app.py
# → http://localhost:8000
```

Model loads **lazily on first request** via `BitsAndBytesConfig` 4-bit. If 4-bit fails (no GPU / no bitsandbytes), it falls back to CPU `float32`.

## API

`POST /generate`

```json
{
  "query": "What is 235 × 47?",
  "tools": [{ "name": "calculate", "description": "...", "parameters": {...} }]
}
```

Response:

```json
{
  "text": "<tool_call>{\"name\": \"calculate\", \"arguments\": {\"expression\": \"235*47\"}}</tool_call>",
  "tool_call": {"name": "calculate", "arguments": {"expression": "235*47"}},
  "raw": "{\"name\": \"calculate\", \"arguments\": {\"expression\": \"235*47\"}}"
}
```

- Uses `tokenizer.apply_chat_template(..., tools=tools)` + `generate(max_new_tokens=256)`
- Parses `<tool_call>JSON</tool_call>` and pretty-prints.

## Files

```
serve/
  app.py              — Flask backend (<50 lines)
  templates/index.html — Minimal white research UI (700px centered, mono JSON)
  requirements.txt
  README.md
```
