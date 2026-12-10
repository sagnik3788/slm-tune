#!/usr/bin/env python3
import time, os, glob, subprocess, re
from pathlib import Path

BASE = Path("/home/sagnik/slm-tune/data_30k")
for i in range(5):
    p = BASE / f"shard{i}"
    p.mkdir(exist_ok=True)

def get_info(shard):
    log = BASE / f"shard{shard}.log"
    if not log.exists():
        return {"status": "no log"}
    txt = log.read_text()[-3000:] if log.stat().st_size>0 else ""
    # Find progress like 26/500 [01:07
    m = re.findall(r"(\d+)/500.*?\[(\d+:\d+)", txt)
    tools = m[-1][0] if m else "0"
    m2 = re.findall(r"(\d+)/6000|(\d+)/\d+.*query\+tool", txt)
    # Check Stage 2
    if "Stage 2" in txt:
        m3 = re.findall(r"(\d+)/\d+.*query", txt)
        stage = "Stage2"
    elif "Stage 1" in txt:
        stage = "Stage1"
    else:
        stage = "starting"
    ckpts = len(glob.glob(str(BASE/f"shard{shard}/checkpoint*.jsonl")))
    raw = BASE/f"shard{shard}/raw_30k.jsonl"
    raw_n = sum(1 for _ in open(raw)) if raw.exists() else 0
    last = txt.strip().splitlines()[-1][-90:] if txt.strip() else ""
    return {"stage": stage, "tools": tools, "ckpts": ckpts, "raw": raw_n, "last": last}

while True:
    os.system("clear")
    print("="*70)
    print(" SLM-TUNE 5-SHARD MONITOR  (mimo-v2.5 30k→10k)   Ctrl+C to exit")
    print("="*70)
    running = subprocess.getoutput("ps aux | grep generate_synthetic | grep -v grep | wc -l")
    print(f" Running shards: {running}/5   |   {time.strftime('%H:%M:%S')}  |  Est. done: ~22:30 (3.5h)")
    print("-"*70)
    print(f"{'Shard':<8} {'Stage':<8} {'Tools':<7} {'Ckpts':<6} {'Raw':<6} Last line")
    print("-"*70)
    for i in range(5):
        info = get_info(i)
        rng = f"{i*6000}-{(i+1)*6000}"
        print(f" {i} {rng:<11} {info.get('stage','?'):<8} {info.get('tools','0')+'/500':<7} {str(info.get('ckpts',0)):<6} {str(info.get('raw',0)):<6} {info.get('last','')[:38]}")
    print("-"*70)
    print(" Shard0 log tail:")
    try:
        print("  "+open(BASE/"shard0.log").read().strip().splitlines()[-1][:75])
    except: print("  (no log yet)")
    print("\n Commands:  tail -f ~/slm-tune/data_30k/shard0.log  |  ps aux | grep generate")
    print(" If stuck >5min no ckpt: kill PID + resume with --resume checkpoint_XXX.jsonl")
    print("="*70)
    time.sleep(5)
