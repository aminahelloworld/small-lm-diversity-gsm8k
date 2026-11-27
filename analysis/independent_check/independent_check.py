#!/usr/bin/env python3
"""Independent audit of A/B/C results from the three model JSONL files.

Uses the saved strict-parser outputs (extracted_answer); invalid outputs cast no vote.
Voting follows the implemented rule: plurality (most frequent valid answer).
A tie for the top count, or no valid answers, is treated as incorrect.

Run from the repository root:
    python analysis/independent_check.py
or pass paths explicitly:
    python independent_check.py --data-dir data/raw --config data/raw/config.json
"""
from __future__ import annotations
import argparse, json, math
from collections import Counter
from pathlib import Path

MODELS = ["Phi-4-mini-instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"]
SELECTED = "Phi-4-mini-instruct"


def load_records(data_dir: Path, model: str):
    records = {}
    with (data_dir / f"{model}.jsonl").open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r["question_id"]
            if qid in records:
                raise ValueError(f"Duplicate task {qid} in {model}, line {line_no}")
            samples = r["samples"]
            if len(samples) != 6 or sorted(s["sample_id"] for s in samples) != list(range(6)):
                raise ValueError(f"Expected sample_id 0..5 for {model}, task {qid}")
            records[qid] = r
    return records


def plurality_vote(answers):
    valid = [a for a in answers if a is not None and str(a).strip() != ""]
    if not valid:
        return None, False
    counts = Counter(valid)
    top = max(counts.values())
    winners = [a for a, n in counts.items() if n == top]
    if len(winners) != 1:
        return None, True
    return winners[0], False


def exact_mcnemar(x, y):
    # x and y are lists of task-level booleans, paired in the same task order.
    b = sum(a and not c for a, c in zip(x, y))
    c = sum(c and not a for a, c in zip(x, y))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--config", type=Path, default=Path("data/raw/config.json"))
    ap.add_argument("--out", type=Path, default=Path("independent_check_results.json"))
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    main_ids = cfg["main_ids"]
    if len(main_ids) != 200 or len(set(main_ids)) != 200:
        raise ValueError("config must contain exactly 200 unique main_ids")
    data = {m: load_records(args.data_dir, m) for m in MODELS}
    for m in MODELS:
        if set(data[m]) != set(cfg["selection_ids"]) | set(main_ids):
            raise ValueError(f"Task IDs in {m} do not match selection_ids + main_ids")
        if len(data[m]) != 250:
            raise ValueError(f"Expected 250 tasks for {m}, got {len(data[m])}")

    refs = {}
    for q in main_ids:
        vals = {data[m][q]["reference"] for m in MODELS}
        if len(vals) != 1:
            raise ValueError(f"Reference answer mismatch across models for task {q}: {vals}")
        refs[q] = next(iter(vals))

    correct = {k: [] for k in "ABC"}
    ties = {"B": 0, "C": 0}
    per_model = {}
    token_cost = {"A": [], "B": [], "C": []}
    invalids = {}

    for m in MODELS:
        samples = [s for q in main_ids for s in data[m][q]["samples"]]
        invalids[m] = sum(s["extraction_method"] == "invalid" or s["extracted_answer"] is None for s in samples)
        per_model[m] = {
            "individual_sample_correct": sum(s["extracted_answer"] == data[m][q]["reference"]
                for q in main_ids for s in data[m][q]["samples"]),
            "responses": len(samples),
            "invalid": invalids[m],
            "truncated": sum(bool(s["truncated"]) for s in samples),
            "mean_tokens_per_response": sum(s["tokens"] for s in samples) / len(samples),
        }

    for q in main_ids:
        phi = data[SELECTED][q]["samples"]
        ref = refs[q]
        a = phi[0]["extracted_answer"] == ref
        pred_b, tie_b = plurality_vote([s["extracted_answer"] for s in phi])
        b = pred_b == ref
        mixed = [s["extracted_answer"] for m in MODELS for s in data[m][q]["samples"][:2]]
        pred_c, tie_c = plurality_vote(mixed)
        c = pred_c == ref
        correct["A"].append(a); correct["B"].append(b); correct["C"].append(c)
        ties["B"] += tie_b; ties["C"] += tie_c
        token_cost["A"].append(phi[0]["tokens"])
        token_cost["B"].append(sum(s["tokens"] for s in phi))
        token_cost["C"].append(sum(s["tokens"] for m in MODELS for s in data[m][q]["samples"][:2]))

    summary = {}
    for cond in "ABC":
        n = sum(correct[cond]); summary[cond] = {"correct": n, "total": 200, "accuracy_percent": 100*n/200}
    for cond in "BC":
        summary[cond]["ties"] = ties[cond]
        n_non_tied = 200 - ties[cond]
        summary[cond]["accuracy_non_tied_percent"] = 100*sum(correct[cond])/n_non_tied if n_non_tied else None
    b_only, c_only, p = exact_mcnemar(correct["B"], correct["C"])
    result = {
        "voting_rule": "plurality: most frequent valid extracted answer; top-count tie/no valid votes => incorrect",
        "main_split_tasks": 200,
        "conditions": summary,
        "B_vs_C_mcnemar": {"B_correct_C_wrong": b_only, "C_correct_B_wrong": c_only, "two_sided_exact_p": p},
        "per_model_main_split": per_model,
        "mean_generated_tokens_per_task": {k: sum(v)/len(v) for k, v in token_cost.items()},
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {args.out}")

if __name__ == "__main__":
    main()
