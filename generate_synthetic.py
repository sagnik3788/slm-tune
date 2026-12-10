"""
generate_xlam_synthetic.py — APIGen 3-stage synthetic function-calling data pipeline
for xLAM format (query / tools / answers).

Base implementation: Azure-Samples/function-calling-data-synthesizer
  https://github.com/Azure-Samples/function-calling-data-synthesizer
  — Microsoft's official open-source re-implementation of the APIGen pipeline
    (Paper: APIGen: Automated Pipeline for Generating Verifiable and Diverse
     Function-Coupling Datasets, arXiv:2406.18518).

Adapted for opencode-go/muse-spark-1.2-contributor via an OpenAI-compatible API:
  • Uses `response_format={"type":"json_object"}` (json_mode) for guaranteed
    valid JSON — no `outlines` / constrained-decoding dependency needed.
  • Checkpoint / resume every 500 examples to `checkpoint_{n}.jsonl`.
  • Model switching supported: resume from any checkpoint with a different
    `--model` and continue from `len(checkpoint)`.
  • 429 rate-limit handling with exponential backoff + jitter.

Pipeline overview (mirrors APIGen 3-stage design):
  Stage 1 — Tool Generation:        500 diverse REST API tool definitions
  Stage 2 — Query+ToolCall Gen:     30k raw examples (query + tool_call) with
                                    2-4 tools per example (1 ground-truth +
                                    1-3 distractors), JSON-mode validated
  Stage 3 — Verification:           jsonschema validation + execution simulation
                                    (flags invalid, does not discard); ~33%
                                    semantic-filter simulation → 10k verified

Output (xLAM format):
  raw_30k.jsonl          → 30k raw examples  {query, tools, answers}
  my_10k_verified.jsonl  → 10k verified slice {query, tools, answers, _verified}

Dependencies (minimal):
  pip install openai jsonschema tqdm python-dotenv

Environment:
  OPENAI_API_KEY  — API key (or any string for local opencode server)
  OPENAI_BASE_URL — OpenAI-compatible endpoint
                    default: http://localhost:4096/v1  (opencode default)

Usage:
  # Full 30k generation with default opencode model
  python generate_xlam_synthetic.py --model opencode/muse-spark-1.2

  # Resume from checkpoint (and optionally switch model)
  python generate_xlam_synthetic.py --model gpt-4o-mini --resume checkpoint_1500.jsonl

  # Generate a slice (e.g. for debugging)
  python generate_xlam_synthetic.py --start 0 --end 100 --model opencode/muse-spark-1.2

  # Custom base URL via env or flag is also supported via OPENAI_BASE_URL
  OPENAI_BASE_URL=http://localhost:4096/v1 python generate_xlam_synthetic.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()

try:
    from openai import OpenAI
except ImportError as e:
    raise ImportError("Missing dependency: pip install openai") from e

try:
    import jsonschema  # type: ignore
except ImportError as e:
    raise ImportError("Missing dependency: pip install jsonschema") from e

try:
    from tqdm import tqdm  # type: ignore
except ImportError:
    # fallback if tqdm not installed
    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable


# ---------------------------------------------------------------------------
# Config / constants
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "http://localhost:4096/v1"
DEFAULT_MODEL = "opencode/muse-spark-1.2"
NUM_TOOLS = 500
NUM_RAW = 30_000
NUM_VERIFIED = 10_000  # ~33% of 30k
CHECKPOINT_EVERY = 500

# xLAM tool JSON-Schema skeleton — every tool follows this shape
# {"name": str, "description": str, "parameters": {"type":"object","properties":{},"required":[]}}

# A small curated seed of domains to encourage diversity in Stage 1.
TOOL_DOMAINS = [
    "calendar", "email", "weather", "finance", "travel", "e-commerce",
    "healthcare", "education", "music", "sports", "food_delivery",
    "ride_sharing", "hotel_booking", "task_management", "file_storage",
    "social_media", "news", "maps", "translation", "smart_home",
    "banking", "crypto", "real_estate", "job_search", "recipe",
]


# ---------------------------------------------------------------------------
# OpenAI client helper + 429 backoff
# ---------------------------------------------------------------------------

def get_client() -> OpenAI:
    """Build OpenAI client from env vars.

    Uses OPENAI_BASE_URL (fallback to opencode default) and OPENAI_API_KEY.
    For local opencode servers any non-empty key is accepted.
    """
    base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.environ.get("OPENAI_API_KEY", "sk-opencode-local")
    if not api_key:
        api_key = "sk-opencode-local"
    return OpenAI(base_url=base_url, api_key=api_key)


def chat_completion_with_backoff(
    client: OpenAI,
    *,
    model: str,
    messages: List[Dict[str, str]],
    response_format: Dict[str, str] | None = None,
    max_retries: int = 8,
    **kwargs: Any,
) -> str:
    """Call chat.completions.create with exponential backoff on 429.

    Returns the message content string (empty string if no content).
    """
    delay = 2.0
    for attempt in range(max_retries):
        try:
            params: Dict[str, Any] = dict(model=model, messages=messages, **kwargs)
            if response_format is not None:
                params["response_format"] = response_format
            resp = client.chat.completions.create(**params)
            content = resp.choices[0].message.content
            return content or ""
        except Exception as exc:  # noqa: BLE001
            # Detect 429 / rate-limit from string or status_code attr
            msg = str(exc)
            is_429 = "429" in msg or "rate_limit" in msg.lower() or "rate limit" in msg.lower()
            status = getattr(exc, "status_code", None)
            if status == 429:
                is_429 = True
            if is_429 and attempt < max_retries - 1:
                jitter = random.uniform(0, 0.5 * delay)
                sleep_s = delay + jitter
                print(f"  [429] rate-limited, retry {attempt+1}/{max_retries} after {sleep_s:.1f}s ...")
                time.sleep(sleep_s)
                delay = min(delay * 2, 60)
                continue
            raise
    return ""


# ---------------------------------------------------------------------------
# Stage 1 — Generate diverse tools
# ---------------------------------------------------------------------------

STAGE1_SYSTEM = (
    "You are a diverse REST API designer. "
    "Generate useful, realistic API tool definitions."
)

def _stage1_prompt(batch_size: int, existing_names: List[str]) -> str:
    avoid = ""
    if existing_names:
        avoid = f"Avoid these existing tool names: {', '.join(existing_names[-30:])}.\n"
    return (
        f"{avoid}"
        f"Generate {batch_size} diverse REST API tools. "
        f"Domains to cover: {', '.join(random.sample(TOOL_DOMAINS, min(6, len(TOOL_DOMAINS)) ))}.\n"
        "Return a JSON object with a single key \"tools\" which is an array of tool objects.\n"
        "Each tool MUST have this exact shape:\n"
        '  {"name": "snake_case_name", "description": "one sentence description", '
        '"parameters": {"type": "object", "properties": {"param_name": {"type": "string|integer|number|boolean", "description": "..."}}, "required": ["..."]}}\n'
        "Requirements:\n"
        "- name: snake_case, unique, verb_noun style (e.g. get_weather, book_flight)\n"
        "- description: concise, human-readable\n"
        "- parameters.properties: 1-5 params with JSON Schema type + description\n"
        "- parameters.required: subset of properties (may be empty)\n"
        "- Be diverse across domains; avoid duplicates.\n"
        'Example wrapper: {"tools": [{"name":"get_weather","description":"Get current weather for a location",'
        '"parameters":{"type":"object","properties":{"location":{"type":"string","description":"City name"}},"required":["location"]}}]}'
    )


def generate_tools(client: OpenAI, model: str, num_tools: int = NUM_TOOLS) -> List[Dict[str, Any]]:
    """Stage 1: generate `num_tools` diverse tool definitions via the LLM.

    Falls back to rule-based synthetic tools if the LLM is unavailable.
    """
    tools: List[Dict[str, Any]] = []
    batch = 25  # request 25 at a time → 20 batches for 500

    pbar = tqdm(total=num_tools, desc="Stage 1: tools")
    while len(tools) < num_tools:
        need = min(batch, num_tools - len(tools))
        existing = [t["name"] for t in tools]
        try:
            content = chat_completion_with_backoff(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": STAGE1_SYSTEM},
                    {"role": "user", "content": _stage1_prompt(need, existing)},
                ],
                response_format={"type": "json_object"},
                temperature=0.9,
            )
            data = json.loads(content)
            batch_tools = data.get("tools", data.get("data", []))
            if isinstance(batch_tools, dict):
                batch_tools = [batch_tools]
            for t in batch_tools:
                if not isinstance(t, dict) or "name" not in t:
                    continue
                # Normalise to xLAM shape
                if "parameters" not in t:
                    t["parameters"] = {"type": "object", "properties": {}, "required": []}
                if "type" not in t["parameters"]:
                    t["parameters"]["type"] = "object"
                if "properties" not in t["parameters"]:
                    t["parameters"]["properties"] = {}
                if "required" not in t["parameters"]:
                    t["parameters"]["required"] = []
                # dedupe by name
                if t["name"] not in {x["name"] for x in tools}:
                    tools.append(t)
                    pbar.update(1)
                    if len(tools) >= num_tools:
                        break
        except Exception as exc:  # noqa: BLE001
            print(f"  [Stage1] batch failed ({exc}), using synthetic fallback for {need} tools")
            for _ in range(need):
                tools.append(_synthetic_tool(existing=[x["name"] for x in tools]))
                pbar.update(1)
            break  # avoid infinite retry loop on persistent failure

    pbar.close()
    # Ensure exactly num_tools
    while len(tools) < num_tools:
        tools.append(_synthetic_tool(existing=[x["name"] for x in tools]))
    return tools[:num_tools]


def _synthetic_tool(existing: List[str]) -> Dict[str, Any]:
    """Deterministic fallback tool when LLM is unavailable."""
    verbs = ["get", "search", "create", "update", "delete", "list", "send", "book", "calculate", "translate"]
    nouns = ["weather", "flight", "hotel", "email", "task", "event", "order", "invoice", "profile", "notification",
             "playlist", "recipe", "stock", "article", "location", "reminder", "file", "message", "account", "report"]
    for _ in range(100):
        name = f"{random.choice(verbs)}_{random.choice(nouns)}_{random.randint(100,999)}"
        if name not in existing:
            break
    else:
        name = f"synthetic_tool_{len(existing)}"
    props: Dict[str, Any] = {
        "query": {"type": "string", "description": "Search query or identifier"},
        "limit": {"type": "integer", "description": "Max results to return"},
    }
    return {
        "name": name,
        "description": f"Synthetic tool for {name.replace('_',' ')} operations.",
        "parameters": {"type": "object", "properties": props, "required": ["query"]},
    }


# ---------------------------------------------------------------------------
# Stage 2 — Generate query + tool_call with distractors
# ---------------------------------------------------------------------------

STAGE2_SYSTEM = (
    "You are a synthetic data generator for function calling. "
    "Given a set of available tools, you create a realistic user query and the correct tool call."
)

def _stage2_prompt(tools_for_example: List[Dict[str, Any]]) -> str:
    tools_str = json.dumps(tools_for_example, indent=2)
    # Pick the first tool as the intended ground-truth (model should choose correctly)
    gt = tools_for_example[0]["name"]
    return (
        f"Available tools (one of these must be called):\n{tools_str}\n\n"
        f"Task: Create a realistic user query that requires calling the `{gt}` tool, "
        f"and provide the exact tool call.\n"
        "Return a JSON object with exactly these keys:\n"
        '  "query": string  — natural user utterance (10-30 words)\n'
        '  "tool_call": {"name": string, "arguments": object} — arguments must satisfy the tool JSON Schema\n'
        f'  The tool_call.name should typically be "{gt}" but may be another provided tool if the query fits better.\n'
        "Ensure arguments use correct types per the tool schema.\n"
        'Example: {"query": "What is the weather in Paris tomorrow?", "tool_call": {"name": "get_weather", "arguments": {"location": "Paris", "date": "2026-09-06"}}}'
    )


def generate_examples(
    client: OpenAI,
    model: str,
    tools_pool: List[Dict[str, Any]],
    *,
    start: int = 0,
    end: int = NUM_RAW,
    resume_data: List[Dict[str, Any]] | None = None,
    output_dir: Path = Path("."),
) -> List[Dict[str, Any]]:
    """Stage 2: generate raw examples in xLAM format.

    Each example: {"query": str, "tools": [tool,...], "answers": [{"name":..., "arguments":{}}]}
    Uses 2-4 tools per example (ground truth + distractors) and
    `response_format={"type":"json_object"}` for valid JSON.

    Checkpointing:
      Every CHECKPOINT_EVERY examples the current `raw_30k.jsonl` slice is
      flushed and a `checkpoint_{n}.jsonl` snapshot is written.  On resume
      (`--resume checkpoint_*.jsonl`) generation continues from len(checkpoint).
    """
    if resume_data is not None:
        examples: List[Dict[str, Any]] = list(resume_data)
        print(f"[resume] loaded {len(examples)} examples from checkpoint")
        # Adjust start to continue after checkpoint
        start = start + len(examples) if start == 0 else max(start, len(examples))
    else:
        examples = []

    total_needed = end - start
    if total_needed <= 0:
        print("[Stage2] nothing to generate (start >= end after resume offset)")
        return examples

    pbar = tqdm(total=total_needed, desc="Stage 2: query+tool_call")
    # If we already have some examples from resume, reflect in pbar
    # (pbar starts at 0, but we track index separately)
    idx = start
    while idx < end:
        # Build tool set for this example: 1 ground truth + 1-3 distractors
        n_tools = random.randint(2, 4)
        chosen = random.sample(tools_pool, n_tools)
        # Shuffle so ground truth is not always first (but prompt hints at chosen[0])
        # Keep chosen as-is for prompt; shuffle a copy for the stored `tools` field
        tools_for_prompt = list(chosen)
        stored_tools = list(chosen)
        random.shuffle(stored_tools)

        try:
            content = chat_completion_with_backoff(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": STAGE2_SYSTEM},
                    {"role": "user", "content": _stage2_prompt(tools_for_prompt)},
                ],
                response_format={"type": "json_object"},
                temperature=0.85,
            )
            data = json.loads(content)
            query = data.get("query", data.get("user_query", "")).strip()
            tool_call = data.get("tool_call", data.get("answer", data.get("toolCall")))
            if not query or not tool_call:
                raise ValueError(f"missing query/tool_call in: {content[:300]}")
            # Normalise tool_call
            if isinstance(tool_call, list):
                tool_call = tool_call[0]
            tc_name = tool_call.get("name", "")
            tc_args = tool_call.get("arguments", tool_call.get("parameters", {}))
            if isinstance(tc_args, str):
                tc_args = json.loads(tc_args)
            example = {
                "query": query,
                "tools": stored_tools,
                "answers": [{"name": tc_name, "arguments": tc_args}],
            }
        except Exception as exc:  # noqa: BLE001
            # Synthetic fallback — keeps pipeline runnable without LLM
            gt_tool = tools_for_prompt[0]
            query = _synthetic_query(gt_tool)
            args = _synthetic_args(gt_tool)
            print(f"  [Stage2 idx={idx}] fallback due to: {exc}")
            example = {
                "query": query,
                "tools": stored_tools,
                "answers": [{"name": gt_tool["name"], "arguments": args}],
            }

        examples.append(example)
        pbar.update(1)
        idx += 1

        # Checkpoint every CHECKPOINT_EVERY
        n_generated = len(examples)
        # Use global index for checkpoint naming
        if n_generated % CHECKPOINT_EVERY == 0 or idx >= end:
            ckpt_path = output_dir / f"checkpoint_{n_generated}.jsonl"
            _write_jsonl(ckpt_path, examples)
            print(f"\n  [checkpoint] wrote {n_generated} examples → {ckpt_path}")

    pbar.close()
    return examples


def _synthetic_query(tool: Dict[str, Any]) -> str:
    name = tool["name"]
    desc = tool.get("description", name)
    props = tool.get("parameters", {}).get("properties", {})
    hint = ", ".join(list(props.keys())[:2]) if props else "general request"
    return f"Please {desc.lower().rstrip('.')} using {hint}."


def _synthetic_args(tool: Dict[str, Any]) -> Dict[str, Any]:
    props = tool.get("parameters", {}).get("properties", {})
    required = tool.get("parameters", {}).get("required", [])
    args: Dict[str, Any] = {}
    for k in required:
        ptype = props.get(k, {}).get("type", "string")
        if ptype == "string":
            args[k] = f"example_{k}"
        elif ptype == "integer":
            args[k] = 42
        elif ptype == "number":
            args[k] = 3.14
        elif ptype == "boolean":
            args[k] = True
        else:
            args[k] = f"example_{k}"
    # optionally fill one optional param
    for k, v in props.items():
        if k not in args and random.random() < 0.3:
            ptype = v.get("type", "string")
            args[k] = "optional_value" if ptype == "string" else 1
            break
    return args


# ---------------------------------------------------------------------------
# Stage 3 — Verification (jsonschema + execution simulation)
# ---------------------------------------------------------------------------

def verify_examples(
    examples: List[Dict[str, Any]],
    *,
    keep_ratio: float = 0.33,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stage 3: verify each example.

    • jsonschema validation of arguments against tool schema
    • execution simulation (type/coercion checks, required-field checks)
    • Flags invalid examples with `_verified: false` / `_error` instead of
      discarding — mirrors APIGen verifier that keeps feedback.
    • Semantic-filter simulation: randomly keep `keep_ratio` (~33%) to
      simulate the LLM-based semantic filter that reduces 30k → 10k.

    Returns (all_flagged, verified_slice)
    """
    random.seed(42)  # reproducible sampling for the semantic filter
    flagged: List[Dict[str, Any]] = []

    for ex in tqdm(examples, desc="Stage 3: verify"):
        query = ex.get("query", "")
        tools = ex.get("tools", [])
        answers = ex.get("answers", [])
        tool_map = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}

        verified = True
        error: str | None = None

        if not query or not answers:
            verified = False
            error = "missing query or answers"
        else:
            for ans in answers:
                tname = ans.get("name")
                args = ans.get("arguments", {})
                if tname not in tool_map:
                    verified = False
                    error = f"tool '{tname}' not in provided tools"
                    break
                schema = tool_map[tname].get("parameters", {})
                # Ensure schema is a valid JSON Schema for jsonschema lib
                json_schema: Dict[str, Any] = {
                    "type": "object",
                    "properties": schema.get("properties", {}),
                    "required": schema.get("required", []),
                    "additionalProperties": False,
                }
                # Allow additionalProperties if tool has no property constraints?
                # For xLAM we are strict, but be lenient for synthetic tools
                if not json_schema["properties"]:
                    json_schema["additionalProperties"] = True
                try:
                    jsonschema.validate(instance=args, schema=json_schema)
                except jsonschema.ValidationError as ve:
                    verified = False
                    error = f"schema validation: {ve.message}"
                    break
                except jsonschema.SchemaError as se:
                    verified = False
                    error = f"schema error: {se.message}"
                    break

                # Execution simulation: required types already checked; simulate
                # a mock execution that would fail on obviously hallucinated values
                for k, v in args.items():
                    if isinstance(v, str) and len(v) > 500:
                        verified = False
                        error = f"arg '{k}' suspiciously long string"
                        break

        ex_out = dict(ex)
        ex_out["_verified"] = verified
        if error:
            ex_out["_error"] = error
        flagged.append(ex_out)

    # Semantic filter simulation: keep ~keep_ratio of the verified ones,
    # plus fill from unverified if needed to reach NUM_VERIFIED?  The spec
    # says "keep ~33% after semantic filter simulation" → simple random sample.
    verified_only = [e for e in flagged if e.get("_verified")]
    # Deterministically sample keep_ratio
    n_keep = int(len(examples) * keep_ratio)
    n_keep = min(n_keep, len(verified_only))
    # If not enough verified, top-up from flagged (still flagged false but included)
    if len(verified_only) < int(len(examples) * keep_ratio):
        print(f"  [verify] only {len(verified_only)} verified, sampling {n_keep} for 10k slice")
    sampled = random.sample(verified_only, n_keep) if verified_only else []
    # If spec expects ~10k and we have 30k raw, n_keep ≈ 9900
    # When running smaller slices, this scales proportionally
    return flagged, sampled


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate xLAM synthetic function-calling data (APIGen 3-stage pipeline)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL,
                   help="OpenAI-compatible model id (supports switching on resume)")
    p.add_argument("--start", type=int, default=0,
                   help="Start index for generation (inclusive)")
    p.add_argument("--end", type=int, default=NUM_RAW,
                   help="End index for generation (exclusive, default 30000)")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint jsonl to resume from (e.g. checkpoint_1500.jsonl)")
    p.add_argument("--output-dir", type=str, default=".",
                   help="Directory to write raw_30k.jsonl / my_10k_verified.jsonl / checkpoints")
    p.add_argument("--num-tools", type=int, default=NUM_TOOLS,
                   help="Number of diverse tools to generate in Stage 1")
    p.add_argument("--no-verify", action="store_true",
                   help="Skip Stage 3 verification (only generate raw)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = get_client()
    print(f"[config] base_url={client.base_url} model={args.model} "
          f"range=[{args.start},{args.end}) resume={args.resume}")

    # ---- Resume handling ----
    resume_data: List[Dict[str, Any]] | None = None
    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            # also try relative to output_dir
            ckpt_path = output_dir / args.resume
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {args.resume}")
        resume_data = _read_jsonl(ckpt_path)
        print(f"[resume] loaded {len(resume_data)} records from {ckpt_path} "
              f"(switching model to {args.model} if different)")

    # ---- Stage 1: tools ----
    print("\n=== Stage 1: Generate tools ===")
    tools = generate_tools(client, model=args.model, num_tools=args.num_tools)
    tools_path = output_dir / "tools_500.json"
    with open(tools_path, "w", encoding="utf-8") as f:
        json.dump(tools, f, indent=2, ensure_ascii=False)
    print(f"[Stage 1] wrote {len(tools)} tools → {tools_path}")

    # ---- Stage 2: query + tool_call ----
    print("\n=== Stage 2: Generate query + tool_call ===")
    examples = generate_examples(
        client,
        model=args.model,
        tools_pool=tools,
        start=args.start,
        end=args.end,
        resume_data=resume_data,
        output_dir=output_dir,
    )

    raw_path = output_dir / "raw_30k.jsonl"
    _write_jsonl(raw_path, examples)
    print(f"\n[Stage 2] wrote {len(examples)} raw examples → {raw_path}")

    if args.no_verify:
        print("[done] --no-verify set, skipping Stage 3")
        return

    # ---- Stage 3: verification ----
    print("\n=== Stage 3: Verify (jsonschema + execution simulation) ===")
    flagged, verified_slice = verify_examples(examples, keep_ratio=NUM_VERIFIED / NUM_RAW)

    # Overwrite raw with flagged version? No — keep raw as-is and write verified slice.
    # Also write a flagged full file for debugging.
    flagged_path = output_dir / "raw_30k_flagged.jsonl"
    _write_jsonl(flagged_path, flagged)
    print(f"[Stage 3] wrote flagged {len(flagged)} → {flagged_path}")

    verified_path = output_dir / "my_10k_verified.jsonl"
    _write_jsonl(verified_path, verified_slice)
    n_verified = sum(1 for e in flagged if e.get("_verified"))
    print(f"[Stage 3] verified {n_verified}/{len(flagged)} | "
          f"sampled {len(verified_slice)} → {verified_path}")
    print(f"\n[done] xLAM outputs in {output_dir.resolve()}:")
    print(f"  - {raw_path.name} ({len(examples)} raw)")
    print(f"  - {flagged_path.name} ({len(flagged)} flagged)")
    print(f"  - {verified_path.name} ({len(verified_slice)} verified, ~33%)")
    print(f"  xLAM format per record: {{\"query\": str, \"tools\": [...], \"answers\": [{{\"name\": str, \"arguments\": {{}}}}]}}")


if __name__ == "__main__":
    """
    Example usage:

    # 1) Full 30k generation via local opencode server (default http://localhost:4096/v1)
    #    Requires: OPENAI_API_KEY set (any value for local) and opencode server running
    python generate_xlam_synthetic.py --model opencode/muse-spark-1.2

    # 2) Quick smoke test — generate 100 examples only
    python generate_xlam_synthetic.py --model opencode/muse-spark-1.2 --start 0 --end 100

    # 3) Resume after interruption (and optionally switch model)
    python generate_xlam_synthetic.py --model gpt-4o-mini --resume checkpoint_1500.jsonl

    # 4) Resume with custom output dir
    python generate_xlam_synthetic.py --model opencode/muse-spark-1.2 --resume ./checkpoint_500.jsonl --output-dir ./data

    # 5) Generate raw only (skip verification)
    python generate_xlam_synthetic.py --start 0 --end 500 --no-verify

    # 6) Point at a different OpenAI-compatible endpoint
    OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=sk-... python generate_xlam_synthetic.py --model my-model

    Install deps:
    pip install openai jsonschema tqdm python-dotenv
    """
    main()
