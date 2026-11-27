"""Figures (PNG, 300 dpi) and tables (CSV + Markdown) for the paper, from results/*.json."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = json.load(open(ROOT / "results" / "step2_main_results.json"))
SEL = json.load(open(ROOT / "results" / "step1_selection_result.json"))
FIG, TAB = ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SHORT = {"Phi-4-mini-instruct": "Phi-4-mini", "Qwen2.5-3B-Instruct": "Qwen2.5-3B",
         "Llama-3.2-3B-Instruct": "Llama-3.2-3B"}
S = RES["strict"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300, facecolor="white")
    plt.close(fig)

# ---------------------------------------------------------------- Figure 1: A / B / C accuracy with 95% CI
labels = ["A: single answer\n(Phi-4-mini, 1)", "B: repeated sampling\n(Phi-4-mini, 6 + vote)",
          "C: model diversity\n(3 models x 2 + vote)"]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for i, c in enumerate(["A", "B", "C"]):
    acc, (lo, hi) = S[c]["accuracy"] * 100, [v * 100 for v in S[c]["ci95"]]
    ax.plot([lo, hi], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
    ax.plot(acc, i, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
    ax.text(hi + 0.4, i, f"{acc:.1f}%  [{lo:.1f}, {hi:.1f}]", va="center", color=INK, fontsize=9)
ax.set_yticks(range(3), labels)
ax.set_xlim(80, 100)
ax.set_ylim(2.6, -0.6)
ax.set_xlabel("Accuracy on 200 main tasks (%)")
ax.grid(axis="y", visible=False)
save(fig, "fig1_accuracy_ABC.png")

# ---------------------------------------------------------------- Figure 2: quality vs diversity
models = ["Phi-4-mini-instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for i, m in enumerate(models):
    single = S["single_sample_mean"][m] * 100
    selfv = S["self_vote"][m] * 100
    ax.plot([single, selfv], [i, i], color=GRID, linewidth=2, zorder=1)
    ax.plot(single, i, "o", color=ORANGE, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=2,
            label="Mean individual-sample accuracy (6 samples)" if i == 0 else None)
    ax.plot(selfv, i, "s", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=2,
            label="Self-voting (plurality vote over own 6 samples)" if i == 0 else None)
    ax.text(single - 0.5, i - 0.28, f"{single:.1f}", ha="center", fontsize=8.5, color=INK2)
    ax.text(selfv + 0.5, i - 0.28, f"{selfv:.1f}", ha="center", fontsize=8.5, color=INK2)
c_acc = S["C"]["accuracy"] * 100
ax.axvline(c_acc, color=INK, linestyle="--", linewidth=1.2)
ax.text(c_acc + 0.3, 2.45, f"C (mixed vote) = {c_acc:.1f}%", fontsize=9, color=INK)
ax.set_yticks(range(3), [SHORT[m] for m in models])
ax.invert_yaxis()
ax.set_ylim(2.7, -0.6)
ax.set_xlim(70, 96)
ax.set_xlabel("Accuracy on 200 main tasks (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", frameon=False, fontsize=9)
save(fig, "fig2_quality_vs_diversity.png")

# ---------------------------------------------------------------- Figure 3: error correction / amplification
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
for ax, key, title, color in [
    (axes[0], "error_correction", "Fixed: A wrong -> condition right", BLUE),
    (axes[1], "error_amplification", "Broken: A right -> condition wrong", ORANGE),
]:
    vals = [S["B"][key][0], S["C"][key][0]]
    total = S["B"][key][1]
    bars = ax.bar(["B (repeated)", "C (diversity)"], vals, color=color, width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v}/{total}", ha="center", fontsize=9, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.set_ylim(0, 12)
    ax.set_ylabel("Number of tasks" if key == "error_correction" else "")
    ax.grid(axis="x", visible=False)
save(fig, "fig3_error_correction.png")

# ---------------------------------------------------------------- Figure 4: compute (generated tokens per task)
tok = RES["tokens_per_task"]
fig, ax = plt.subplots(figsize=(6.5, 2.8))
names = ["A (1 answer)", "B (6 answers, 1 model)", "C (6 answers, 3 models)"]
vals = [tok["A"], tok["B"], tok["C"]]
bars = ax.barh(names, vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
for b, v in zip(bars, vals):
    ax.text(v + 15, b.get_y() + b.get_height() / 2, f"{v:,.0f}", va="center", fontsize=9, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, max(vals) * 1.15)
ax.set_xlabel("Mean generated tokens per task (main split)")
ax.grid(axis="y", visible=False)
save(fig, "fig4_tokens_per_condition.png")

# ---------------------------------------------------------------- Tables
def write(name, header, rows):
    with open(TAB / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")

pct = lambda x: f"{x * 100:.1f}%"
ci = lambda c: f"{c[0] * 100:.1f}-{c[1] * 100:.1f}"

# Table 1: model selection (50 selection tasks)
write("table1_model_selection", ["Model", "Correct / 300", "Accuracy", "Invalid", "Mean tokens"],
      [[SHORT[r["model"]], r["correct"], pct(r["accuracy"]), r["invalid"], r["mean_tokens"]] for r in SEL["ranking"]])

# Table 2: main results
rows = []
for c, name in [("A", "A: single answer"), ("B", "B: repeated sampling"), ("C", "C: model diversity")]:
    x = S[c]
    rows.append([name, f"{x['correct']}/200", pct(x["accuracy"]), ci(x["ci95"]),
                 x.get("ties", "-"), pct(x["accuracy_non_tied"]) if c != "A" else "-",
                 f"{x['error_correction'][0]}/{x['error_correction'][1]}" if c != "A" else "-",
                 f"{x['error_amplification'][0]}/{x['error_amplification'][1]}" if c != "A" else "-",
                 f"{tok[c]:.0f}"])
write("table2_main_results", ["Condition", "Correct", "Accuracy", "95% CI", "Ties", "Acc. (non-tied)",
                              "Fixed A errors", "Broke A correct", "Tokens / task"], rows)

# Table 3: paired comparisons
rows = []
for k, name in [("B_minus_C", "B - C"), ("B_minus_A", "B - A"), ("C_minus_A", "C - A")]:
    x = S[k]
    disc = [v for kk, v in x.items() if kk.endswith("_only")]
    rows.append([name, f"{x['diff'] * 100:+.1f}", f"{x['ci95'][0] * 100:+.1f} to {x['ci95'][1] * 100:+.1f}",
                 f"{disc[0]} / {disc[1]}", f"{x['mcnemar_p']:.3f}"])
write("table3_paired_comparisons", ["Comparison", "Difference (pp)", "95% CI (pp)",
                                    "Discordant tasks", "McNemar p (exact)"], rows)

# Table 4: per-model descriptives (main split)
D = RES["descriptive_main"]
rows = []
for m in models:
    rows.append([SHORT[m], pct(S["single_sample_mean"][m]), pct(S["self_vote"][m]), D[m]["invalid"],
                 D[m]["boxed"], D[m]["truncated"], f"{D[m]['mean_tokens']:.0f}",
                 f"{D[m]['mean_batch_time_s']:.1f}", f"{D[m]['peak_gpu_gb_max']:.2f}"])
write("table4_per_model", ["Model", "Single-answer acc.", "Self-vote acc.", "Invalid / 1200",
                           "Boxed fallback", "Truncated", "Mean tokens", "Time per task (s, 6 answers)",
                           "Peak GPU (GB)"], rows)

# Table 5: robustness and sensitivity
L = RES["lenient"]
rows = [
    ["Fixed samples (primary)", pct(S["A"]["accuracy"]), pct(S["B"]["accuracy"]), pct(S["C"]["accuracy"])],
    ["All samples / combinations", pct(S["robust"]["A_mean_all_6"]), pct(S["B"]["accuracy"]),
     pct(S["robust"]["C_mean_all_3375_combos"])],
    ["Lenient parser", pct(L["A"]["accuracy"]), pct(L["B"]["accuracy"]), pct(L["C"]["accuracy"])],
]
write("table5_robustness", ["Analysis", "A", "B", "C"], rows)

# Table 6: error overlap
rows = []
for pair, x in RES["error_overlap_sample0"].items():
    a, b = pair.split(" & ")
    rows.append([f"{SHORT[a]} & {SHORT[b]}", x["wrong_1"], x["wrong_2"], x["both_wrong"], x["same_wrong_answer"]])
write("table6_error_overlap", ["Pair (sample 0)", "Wrong (1st)", "Wrong (2nd)", "Both wrong",
                               "Same wrong number"], rows)

print("figures:", sorted(p.name for p in FIG.iterdir()))
print("tables:", sorted(p.name for p in TAB.iterdir()))
