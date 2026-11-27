"""Step 2: main analysis on the 200 main tasks, following analysis_plan.md exactly."""
from pathlib import Path
import json
import re
import random
import itertools
from collections import Counter
from decimal import Decimal, InvalidOperation
from math import comb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
OUT = ROOT / "results"
MODELS = ["Phi-4-mini-instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"]
SELECTED = json.load(open(f"{OUT}/step1_selection_result.json"))["selected_model"]
assert SELECTED == "Phi-4-mini-instruct"
config = json.load(open(f"{DATA}/config.json"))
MAIN = config["main_ids"]

# ---------------------------------------------------------------- data
recs = {}
for m in MODELS:
    recs[m] = {}
    for line in open(f"{DATA}/{m}.jsonl"):
        r = json.loads(line)
        recs[m][r["question_id"]] = r
REF = {q: recs[SELECTED][q]["reference"] for q in MAIN}
for m in MODELS:
    assert all(recs[m][q]["reference"] == REF[q] for q in MAIN)

# ---------------------------------------------------------------- parsers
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

def first_number(text):
    nums = re.findall(NUMBER_PATTERN, text)
    return normalize_number(nums[0]) if nums else None

def lenient_extra(response):
    """Only used when the strict rule gave 'invalid'. Returns (answer, rule) or (None, None)."""
    m = re.findall(r"FINAL\s+ANSW\w*R[\s*]*:\s*(.*)", response, flags=re.IGNORECASE)
    if m and first_number(m[-1]) is not None:
        return first_number(m[-1]), "typo_final_answar"
    m = list(re.finditer(r"(?:final answer|answer) is", response, flags=re.IGNORECASE))
    if m:
        tail = response[m[-1].end():].split("\n")[0]
        if first_number(tail) is not None:
            return first_number(tail), "answer_is"
    sentences = re.split(r"(?<=[.!?])\s+|\n+", response.strip())
    for s in reversed(sentences):
        if re.match(r"\s*(So|Therefore|Thus|Hence)\s*,", s):
            if first_number(s) is not None:
                return first_number(s), "so_therefore"
            break
    return None, None

def answers(m, q, parser):
    out = []
    for s in recs[m][q]["samples"]:
        a = s["extracted_answer"]
        if parser == "lenient" and s["extraction_method"] == "invalid":
            a, _ = lenient_extra(s["response"])
        out.append(a)
    return out

# ---------------------------------------------------------------- voting
def vote(ans):
    """Plurality vote over valid answers (most frequent valid answer; shared top count = tie). Returns (prediction or None, is_tie)."""
    valid = [a for a in ans if a is not None]
    if not valid:
        return None, False
    counts = Counter(valid).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return None, True
    return counts[0][0], False

# ---------------------------------------------------------------- conditions
def run_conditions(parser):
    res = {}
    A, B, C, tie_B, tie_C = {}, {}, {}, {}, {}
    for q in MAIN:
        phi = answers(SELECTED, q, parser)
        A[q] = phi[0] == REF[q]
        pB, tB = vote(phi)
        B[q], tie_B[q] = (pB == REF[q]), tB
        mix = []
        for m in MODELS:
            mix += answers(m, q, parser)[:2]
        pC, tC = vote(mix)
        C[q], tie_C[q] = (pC == REF[q]), tC
    res["A"], res["B"], res["C"] = A, B, C
    res["tie_B"], res["tie_C"] = tie_B, tie_C
    # self-voting per model (6 own samples) and per-model single-sample accuracy
    res["self_vote"] = {m: {q: vote(answers(m, q, parser))[0] == REF[q] for q in MAIN} for m in MODELS}
    res["single_mean"] = {m: {q: sum(a == REF[q] for a in answers(m, q, parser)) / 6 for q in MAIN} for m in MODELS}
    return res

def acc(d):
    return sum(d.values()) / len(d)

def bootstrap_ci(per_task, n=10000, seed=42):
    rng = random.Random(seed)
    vals = [per_task[q] for q in MAIN]
    k = len(vals)
    stats = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]

def paired_diff_ci(x, y, n=10000, seed=42):
    rng = random.Random(seed)
    d = [x[q] - y[q] for q in MAIN]
    k = len(d)
    stats = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(d) / k, stats[int(0.025 * n)], stats[int(0.975 * n) - 1]

def mcnemar_exact(x, y):
    b = sum(x[q] and not y[q] for q in MAIN)
    c = sum(y[q] and not x[q] for q in MAIN)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return b, c, min(1.0, 2 * p)

def correction_amplification(base, cond):
    wrong = [q for q in MAIN if not base[q]]
    right = [q for q in MAIN if base[q]]
    corr = sum(cond[q] for q in wrong)
    ampl = sum(not cond[q] for q in right)
    return corr, len(wrong), ampl, len(right)

# ---------------------------------------------------------------- robustness (all combinations)
def robustness(parser):
    A_all = {q: sum(a == REF[q] for a in answers(SELECTED, q, parser)) / 6 for q in MAIN}
    pairs = list(itertools.combinations(range(6), 2))  # 15
    C_all, C_tie_all = {}, {}
    for q in MAIN:
        per_model = [answers(m, q, parser) for m in MODELS]
        hits = ties = 0
        for p1, p2, p3 in itertools.product(pairs, repeat=3):
            mix = [per_model[0][i] for i in p1] + [per_model[1][i] for i in p2] + [per_model[2][i] for i in p3]
            pred, tie = vote(mix)
            hits += pred == REF[q]
            ties += tie
        C_all[q] = hits / 3375
        C_tie_all[q] = ties / 3375
    return A_all, C_all, C_tie_all

# ---------------------------------------------------------------- run
report = {}
for parser in ["strict", "lenient"]:
    R = run_conditions(parser)
    out = {}
    for cond in ["A", "B", "C"]:
        lo, hi = bootstrap_ci(R[cond])
        out[cond] = {"accuracy": acc(R[cond]), "correct": sum(R[cond].values()), "ci95": [lo, hi]}
    for cond in ["B", "C"]:
        ties = [q for q in MAIN if R[f"tie_{cond}"][q]]
        non_tied = [q for q in MAIN if not R[f"tie_{cond}"][q]]
        out[cond]["ties"] = len(ties)
        out[cond]["accuracy_non_tied"] = sum(R[cond][q] for q in non_tied) / len(non_tied)
        out[cond]["n_non_tied"] = len(non_tied)
        c, nw, a, nr = correction_amplification(R["A"], R[cond])
        out[cond]["error_correction"] = [c, nw]
        out[cond]["error_amplification"] = [a, nr]
    d, lo, hi = paired_diff_ci(R["B"], R["C"])
    b, c, p = mcnemar_exact(R["B"], R["C"])
    out["B_minus_C"] = {"diff": d, "ci95": [lo, hi], "B_only": b, "C_only": c, "mcnemar_p": p}
    for x, y in [("B", "A"), ("C", "A")]:
        d, lo, hi = paired_diff_ci(R[x], R[y])
        b2, c2, p2 = mcnemar_exact(R[x], R[y])
        out[f"{x}_minus_{y}"] = {"diff": d, "ci95": [lo, hi], f"{x}_only": b2, f"{y}_only": c2, "mcnemar_p": p2}
    out["self_vote"] = {m: acc(R["self_vote"][m]) for m in MODELS}
    out["single_sample_mean"] = {m: acc(R["single_mean"][m]) for m in MODELS}
    out["C_vs_member_avg_self_vote"] = acc(R["C"]) - sum(out["self_vote"].values()) / 3
    out["C_vs_best_member_self_vote"] = acc(R["C"]) - max(out["self_vote"].values())
    A_all, C_all, C_tie_all = robustness(parser)
    out["robust"] = {"A_mean_all_6": acc(A_all), "C_mean_all_3375_combos": acc(C_all),
                     "C_tie_rate_all_combos": acc(C_tie_all)}
    report[parser] = out

# ---------------------------------------------------------------- descriptive (main split, strict)
desc = {}
for m in MODELS:
    ss = [s for q in MAIN for s in recs[m][q]["samples"]]
    desc[m] = {
        "invalid": sum(s["extraction_method"] == "invalid" for s in ss),
        "boxed": sum(s["extraction_method"] == "boxed" for s in ss),
        "truncated": sum(s["truncated"] for s in ss),
        "mean_tokens": sum(s["tokens"] for s in ss) / len(ss),
        "mean_batch_time_s": sum(recs[m][q]["batch_time_seconds"] for q in MAIN) / len(MAIN),
        "peak_gpu_gb_max": max(recs[m][q]["peak_gpu_memory_gb"] for q in MAIN),
    }
report["descriptive_main"] = desc

# generated tokens per task for each condition (compute proxy)
tok = lambda m, q, idx: sum(recs[m][q]["samples"][i]["tokens"] for i in idx)
report["tokens_per_task"] = {
    "A": sum(tok(SELECTED, q, [0]) for q in MAIN) / 200,
    "B": sum(tok(SELECTED, q, range(6)) for q in MAIN) / 200,
    "C": sum(sum(tok(m, q, [0, 1]) for m in MODELS) for q in MAIN) / 200,
}

# pairwise error overlap (sample 0, strict)
s0 = {m: {q: recs[m][q]["samples"][0]["extracted_answer"] for q in MAIN} for m in MODELS}
overlap = {}
for m1, m2 in itertools.combinations(MODELS, 2):
    w1 = {q for q in MAIN if s0[m1][q] != REF[q]}
    w2 = {q for q in MAIN if s0[m2][q] != REF[q]}
    both = w1 & w2
    same_wrong = sum(1 for q in both if s0[m1][q] is not None and s0[m1][q] == s0[m2][q])
    overlap[f"{m1} & {m2}"] = {"wrong_1": len(w1), "wrong_2": len(w2), "both_wrong": len(both),
                               "same_wrong_answer": same_wrong,
                               "jaccard": len(both) / len(w1 | w2) if w1 | w2 else 0}
report["error_overlap_sample0"] = overlap

json.dump(report, open(f"{OUT}/step2_main_results.json", "w"), indent=2)

# lenient recoveries for manual review (all 250 tasks, all models)
rev = []
for m in MODELS:
    for q, r in recs[m].items():
        for s in r["samples"]:
            if s["extraction_method"] == "invalid":
                a, rule = lenient_extra(s["response"])
                if a is not None:
                    rev.append({"model": m, "question_id": q, "split": r["split"], "sample_id": s["sample_id"],
                                "rule": rule, "lenient_answer": a, "reference": r["reference"],
                                "truncated": s["truncated"], "response_end": s["response"][-250:]})
json.dump(rev, open(f"{OUT}/lenient_recoveries_for_review.json", "w"), indent=2, ensure_ascii=False)
print("lenient recoveries:", len(rev), Counter(x["rule"] for x in rev), Counter(x["model"] for x in rev))

# ---------------------------------------------------------------- print
for parser in ["strict", "lenient"]:
    o = report[parser]
    print("=" * 70)
    print(parser.upper())
    for cond in ["A", "B", "C"]:
        x = o[cond]
        extra = ""
        if cond != "A":
            extra = (f" | ties {x['ties']} | non-tied acc {x['accuracy_non_tied']:.1%} (n={x['n_non_tied']})"
                     f" | corr {x['error_correction'][0]}/{x['error_correction'][1]}"
                     f" | ampl {x['error_amplification'][0]}/{x['error_amplification'][1]}")
        print(f"  {cond}: {x['correct']}/200 = {x['accuracy']:.1%} CI [{x['ci95'][0]:.1%}, {x['ci95'][1]:.1%}]{extra}")
    for k in ["B_minus_C", "B_minus_A", "C_minus_A"]:
        x = o[k]
        print(f"  {k}: {x['diff']:+.1%} CI [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}] | McNemar p = {x['mcnemar_p']:.4f} | discordant {list(x.values())[2:4]}")
    print("  self-vote:", {m: f"{v:.1%}" for m, v in o["self_vote"].items()})
    print("  single-sample mean:", {m: f"{v:.1%}" for m, v in o["single_sample_mean"].items()})
    print(f"  C - avg member self-vote: {o['C_vs_member_avg_self_vote']:+.1%} | C - best member self-vote: {o['C_vs_best_member_self_vote']:+.1%}")
    print("  robust:", {k: f"{v:.1%}" for k, v in o["robust"].items()})
print("=" * 70)
print("descriptive:", json.dumps(desc, indent=1))
print("tokens per task:", report["tokens_per_task"])
print("error overlap:", json.dumps(overlap, indent=1))
