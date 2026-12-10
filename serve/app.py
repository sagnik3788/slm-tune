import json, re, os
try:
    import unsloth  # for Colab T4, optional locally
except: pass
from flask import Flask, request, jsonify, render_template
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = os.environ.get("MODEL_ID", "sagnik3788/Qwen2.5-1.5B-Instruct-FC")
model, tokenizer = None, None

def load():
    global model, tokenizer
    if model is not None: return
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    try:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    except Exception as e:
        print(f"4-bit failed ({e}), CPU fallback")
        kwargs = {"dtype": torch.float16 if torch.cuda.is_available() else torch.float32, "trust_remote_code": True}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    model.eval()

app = Flask(__name__)

@app.route("/")
def index(): return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    try:
        load()
        d = request.get_json(force=True)
        query = d.get("query", "").strip()
        tools = d.get("tools", [])
        if isinstance(tools, str):
            try: tools = json.loads(tools)
            except: return jsonify(error="Invalid tools JSON"), 400
        if not query: return jsonify(error="Empty query"), 400
        msgs = [{"role": "user", "content": query}]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, tools=tools)
        inp = tokenizer(txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=256, do_sample=False, temperature=0.0, pad_token_id=tokenizer.eos_token_id)
        dec = tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=False)
        m = re.search(r"<tool_call>(.*?)</tool_call>", dec, re.DOTALL)
        raw = m.group(1).strip() if m else dec.strip()
        try: parsed = json.loads(raw)
        except: parsed = {"_raw": raw}
        return jsonify(text=dec.strip(), tool_call=parsed, raw=raw)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify(error=str(e)), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
