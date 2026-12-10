import os
import inspect
import getpass
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
# Observability: set TRACKIO_SPACE_ID=your-hf-user/slm-tune-live and HF_TOKEN before run for live dashboard.
# When TRACKIO_SPACE_ID is set -> report_to=["trackio","tensorboard"]; otherwise "tensorboard" only. No W&B required.
# Do not hardcode HF username/token/space; Trackio reads TRACKIO_SPACE_ID and TRACKIO_PROJECT from env.
os.environ.setdefault("TRACKIO_PROJECT", "slm-tune")
# Set TRACKIO_SPACE_ID=your-hf-user/slm-tune-live and HF_TOKEN in your shell/env before run.
# Never hardcode tokens here — they leak to git. Example:
#   export HF_TOKEN=hf_...; export TRACKIO_SPACE_ID=sagnik3788/slm-tune-live; python train.py
from pathlib import Path
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments, EarlyStoppingCallback
from transformers.trainer_utils import get_last_checkpoint

BASE = Path.home() / "slm-tune/data_30k"
OUT = Path.home() / "slm-tune/outputs/qwen1.5b-lora-10k"

# 4-bit load saves VRAM; 2048 fits tool-call seqs; dtype None auto-selects bf16/fp16
model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    max_seq_length=2048,  # context length for tool+query+call
    dtype=None,  # auto bf16/fp16 for speed/precision
    load_in_4bit=True,  # QLoRA 4-bit base
    load_in_8bit=False,  # avoid 8-bit conflict
)
# dataset already formatted to Qwen2.5 <tools> but ensure tokenizer template
try:
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
except Exception:
    pass

# LoRA r=16 good capacity/cost; alpha 32 = 2*r stable scaling; dropout 0 for small data
# target all attn+mlp for function-calling; bias none saves params; unsloth GC saves VRAM
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407,
)

train_ds = load_dataset("json", data_files=str(BASE/"train.jsonl"), split="train")
eval_ds = load_dataset("json", data_files=str(BASE/"eval.jsonl"), split="train")

bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
# effective batch 8 (2*4) balances memory/throughput; cosine decay smooth convergence
# warmup 5% avoids early instability; 3 epochs enough for 9.5k SFT; adamw_8bit saves mem
# wd 0.01 regularizes; eval/save 200 ~ epoch fraction; limit 2 saves disk
_trackio_space = os.environ.get("TRACKIO_SPACE_ID")
_has_trackio_param = "trackio_space_id" in inspect.signature(TrainingArguments.__init__).parameters
_report_to = ["trackio", "tensorboard"] if _trackio_space else "tensorboard"
_trackio_kwargs = {"trackio_space_id": _trackio_space} if (_trackio_space and _has_trackio_param) else {}
args = TrainingArguments(
    output_dir=str(OUT),
    per_device_train_batch_size=2,  # fits 4-bit 1.5B on 16GB
    gradient_accumulation_steps=4,  # effective batch 8
    per_device_eval_batch_size=2,  # eval fits same VRAM
    learning_rate=2e-4,  # standard LoRA LR for 1-2B
    lr_scheduler_type="cosine",  # smooth decay to 0
    warmup_ratio=0.05,  # 5% warmup for stability
    num_train_epochs=3,  # 3 passes over 9.5k
    optim="adamw_8bit",  # 8-bit optimizer saves VRAM
    weight_decay=0.01,  # L2 regularization
    logging_steps=5,  # prod frequent logs
    save_strategy="steps",  # step-based checkpointing
    save_steps=200,  # checkpoint ~few hundred steps
    eval_strategy="steps",  # step-based eval
    eval_steps=200,  # eval aligned with save
    save_total_limit=2,  # keep last 2 ckpts
    load_best_model_at_end=True,  # select best eval_loss
    metric_for_best_model="eval_loss",  # best by eval loss
    greater_is_better=False,  # lower loss is better
    report_to=_report_to,  # dual trackio+tensorboard when TRACKIO_SPACE_ID set, else tensorboard
    run_name="qwen1.5b-lora-10k",  # tensorboard/trackio run name
    push_to_hub=False,  # don't require HF token by default
    seed=42,  # reproducibility
    bf16=bf16_ok,  # use bf16 if Ampere+
    fp16=not bf16_ok,  # fallback fp16
    **_trackio_kwargs,  # trackio_space_id only if supported; else env fallback
)

trainer = SFTTrainer(
    model=model, processing_class=tokenizer,
    train_dataset=train_ds, eval_dataset=eval_ds,
    args=args,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0)],
)
last_ckpt = get_last_checkpoint(str(OUT)) if os.path.isdir(str(OUT)) else None
trainer.train(resume_from_checkpoint=last_ckpt)

# save LoRA adapter + tokenizer for inference
model.save_pretrained(str(OUT))
tokenizer.save_pretrained(str(OUT))
# optional merged 16-bit for vLLM/hf without peft
try:
    model.save_pretrained_merged(str(OUT / "merged"), tokenizer, save_method="merged_16bit")
except Exception as e:
    print(f"merged save skipped: {e}")
