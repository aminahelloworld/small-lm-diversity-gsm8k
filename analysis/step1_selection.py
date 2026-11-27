"""Step 1: select the best model using ONLY the 50 selection tasks (strict parser, per-sample accuracy)."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
OUT = ROOT / "results"
MODELS = ["Qwen2.5-3B-Instruct", "Phi-4-mini-instruct", "Llama-3.2-3B-Instruct"]

rows = []
for name in MODELS:
    recs = [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
    sel = [r for r in recs if r["split"] == "selection"]
    assert len(sel) == 50
    answers = [(s, r["reference"]) for r in sel for s in r["samples"]]
    assert len(answers) == 300
    correct = sum(s["extracted_answer"] == ref for s, ref in answers)
    invalid = sum(s["extraction_method"] == "invalid" for s, _ in answers)
    mean_tokens = sum(s["tokens"] for s, _ in answers) / len(answers)
    rows.append({"model": name, "correct": correct, "accuracy": correct / 300,
                 "invalid": invalid, "mean_tokens": round(mean_tokens, 1)})

# Fixed rule: highest accuracy, then fewer invalid, then fewer mean tokens
ranked = sorted(rows, key=lambda r: (-r["accuracy"], r["invalid"], r["mean_tokens"]))
for r in ranked:
    print(f"{r['model']:24s} accuracy {r['correct']}/300 = {r['accuracy']:.1%} | invalid {r['invalid']} | mean tokens {r['mean_tokens']}")
tie = ranked[0]["accuracy"] == ranked[1]["accuracy"]
print("\nSELECTED MODEL:", ranked[0]["model"], "(tie-break used)" if tie else "(no tie)")

json.dump({"ranking": ranked, "selected_model": ranked[0]["model"], "tie_break_used": tie},
          open(OUT / "step1_selection_result.json", "w"), indent=2)
