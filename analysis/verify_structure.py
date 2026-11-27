"""Structural verification of the raw results (no accuracy is computed here)."""
from pathlib import Path
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
MODELS = ["Qwen2.5-3B-Instruct", "Phi-4-mini-instruct", "Llama-3.2-3B-Instruct"]

config = json.load(open(f"{DATA}/config.json"))
sel, main = config["selection_ids"], config["main_ids"]

# Re-create the split independently and compare with config
import random
ids = [i for i in range(1319) if i not in config["pilot_ids"]]
random.Random(config["seed"]).shuffle(ids)
print("Split recomputed == config:", ids[:50] == sel and ids[50:250] == main)
print("Selection/main overlap:", len(set(sel) & set(main)), "| pilot overlap:", len(set(sel + main) & set(config["pilot_ids"])))

# Same extraction rule as in the notebook, re-applied to check stored values
NUMBER_PATTERN = r"-?\d[\d,]*(?:\.\d+)?"

def normalize_number(text):
    if text is None:
        return None
    cleaned = text.replace(",", "").replace("$", "").strip()
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")

def extract_answer(response):
    m = re.findall(r"FINAL ANSWER[\s*]*:\s*(.*)", response, flags=re.IGNORECASE)
    if m:
        nums = re.findall(NUMBER_PATTERN, m[-1])
        if nums:
            return normalize_number(nums[0]), "final_answer"
    b = re.findall(r"\\boxed\{([^{}]*)\}", response)
    if b:
        nums = re.findall(NUMBER_PATTERN, b[-1])
        if nums:
            return normalize_number(nums[0]), "boxed"
    return None, "invalid"

for name in MODELS:
    recs = [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
    qids = [r["question_id"] for r in recs]
    splits = Counter(r["split"] for r in recs)
    ok_ids = set(qids) == set(sel + main) and len(qids) == len(set(qids)) == 250
    split_ok = all((r["split"] == "selection") == (r["question_id"] in sel) for r in recs)
    seeds_ok = all(r["seed"] == 42 + r["question_id"] for r in recs)
    n_samples = Counter(len(r["samples"]) for r in recs)
    samples = [s for r in recs for s in r["samples"]]
    trunc = sum(s["truncated"] for s in samples)
    methods = Counter(s["extraction_method"] for s in samples)
    trunc_methods = Counter(s["extraction_method"] for s in samples if s["truncated"])
    reextract_mismatch = sum(extract_answer(s["response"]) != (s["extracted_answer"], s["extraction_method"]) for s in samples)
    max_tok = max(s["tokens"] for s in samples)
    print("=" * 60)
    print(name)
    print(f"  records: {len(recs)} | ids match config: {ok_ids} | split labels ok: {split_ok} | seeds ok: {seeds_ok}")
    print(f"  splits: {dict(splits)} | samples per record: {dict(n_samples)} | total answers: {len(samples)}")
    print(f"  truncated (hit 512): {trunc} | max tokens: {max_tok}")
    print(f"  extraction methods (all): {dict(methods)}")
    print(f"  extraction methods (truncated only): {dict(trunc_methods)}")
    print(f"  re-extraction mismatches vs stored: {reextract_mismatch}")
