# Repeated Sampling and Model Diversity in Small Language Models

Reproducibility package for the Student Research Challenge paper
*"Repeated Sampling and Model Diversity in Small Language Models: A Comparative Study of Mathematical Reasoning Accuracy"*
(Architecture of Computers, Vistula University, 2026). Author: Amina Nurlanova.

## Research question
With the total number of responses held constant (6), does plurality voting over answers from **three different small LMs**
(2 each) improve GSM8K accuracy compared with plurality voting over **6 answers from the single best small LM**?

| Condition | Answers | Aggregation |
|---|---|---|
| A: single answer | Phi-4-mini, sample 0 | none |
| B: repeated sampling | Phi-4-mini, samples 0-5 | plurality vote |
| C: model diversity | Phi-4-mini, Qwen2.5-3B, Llama-3.2-3B, samples 0-1 each | plurality vote |

**Voting rule (plurality vote).** The earlier term "majority vote" in `analysis_plan.md` means a *plurality* vote: the most frequent valid
(extractable) answer wins, even if it has fewer than half of the votes. If two or more answers share the
highest count, the task is a tie; ties count as incorrect in the primary analysis. Invalid answers do not vote.

The best model (Phi-4-mini) was chosen on 50 separate selection tasks using a rule fixed before generation.
All analysis rules were written down in `analysis_plan.md` before any accuracy was computed.

## Main result (200 main tasks)
| Condition | Accuracy | 95% bootstrap CI |
|---|---|---|
| A | 89.0% (178/200) | 84.5-93.0 |
| B | 90.5% (181/200) | 86.5-94.5 |
| C | 92.0% (184/200) | 88.0-95.5 |

B vs C: -1.5 pp, 95% CI -5.0 to +2.0, exact McNemar p = 0.581 (not significant).
All headline numbers were reproduced independently by a second analysis.

## Repository layout
```
analysis_plan.md            analysis rules fixed before computing accuracy
data/raw/
  Qwen2.5-3B-Instruct.jsonl   250 tasks x 6 raw responses (+ extracted answers, tokens, time, memory)
  Phi-4-mini-instruct.jsonl
  Llama-3.2-3B-Instruct.jsonl
  config.json                 seed, task ids, prompt, generation settings, selection rule
  environment.json            library versions and GPU
  run_log.json                per-model run status and timing (timestamps in UTC)
data/pilot/                 pilot runs on GSM8K test tasks 0-2 (excluded from selection and main sets)
  qwen_pilot_sequential.json  Qwen, 1 sample per task, one generate() call per sample
  qwen_pilot_batched.json     Qwen, 6 samples per task in one call (speed / reproducibility test)
  phi_pilot_batched.json      Phi, 6 samples per task in one call
  llama_pilot.json            Llama, 6 samples per task (cell 5 of the main notebook)
notebooks/main_experiment.ipynb   Kaggle notebook (version "main run v2") that generated the data, with its outputs
analysis/
  verify_structure.py         structural checks (ids, splits, seeds, re-extraction)
  step1_selection.py          model selection on the 50 selection tasks
  step2_main_analysis.py      conditions A/B/C, ties, McNemar, bootstrap, robustness, lenient parser
  make_figures_tables.py      figures/ and tables/
  independent_check/          second, independently written implementation (A/B/C, ties, McNemar, tokens)
    independent_check.py
    independent_check_results.json
results/                    JSON outputs of the analysis scripts
figures/                    PNG figures used in the paper
tables/                     tables as CSV and Markdown
```

The Qwen and Phi pilot files were produced in an earlier exploratory Kaggle session using the same prompt,
generation settings and answer-extraction rule as the main notebook.

## How to reproduce
**Generation (GPU).** Run `notebooks/main_experiment.ipynb` on Kaggle (GPU T4, Internet on) with a Hugging Face
token stored as the Kaggle secret `HF_TOKEN` (access to `meta-llama/Llama-3.2-3B-Instruct` must be granted).
Settings: FP16, `max_new_tokens=512`, `temperature=0.7`, `top_p=1.0`, `top_k=0`, `repetition_penalty=1.0`,
6 samples per task in one `generate()` call (`num_return_sequences=6`), seed = 42 + GSM8K test index.
Total generation time on one T4: about 4 hours.

**Analysis (CPU, a few seconds).** Python 3.10+, no extra packages except matplotlib for figures:
```
pip install -r requirements.txt
python3 analysis/verify_structure.py
python3 analysis/step1_selection.py
python3 analysis/step2_main_analysis.py
python3 analysis/make_figures_tables.py
python3 analysis/independent_check/independent_check.py --out analysis/independent_check/independent_check_results.json
```
`independent_check.py` was written separately from the main analysis and reproduces the headline numbers
(A 178, B 181, C 184 of 200; ties 9 / 6; McNemar 5 vs 8, p = 0.581). It uses the stored extracted answers;
re-extraction of all 4,500 answers from the raw text is checked by `verify_structure.py` (0 mismatches).

## Environment used
Kaggle Notebook, Tesla T4, Python 3.13.16, torch 2.11.0+cu130, transformers 5.24.1, accelerate 1.16.0, datasets 5.2.0.

## Data and licences
GSM8K (`openai/gsm8k`, test split) is MIT-licensed. Model outputs were produced with Qwen2.5-3B-Instruct,
Phi-4-mini-instruct and Llama-3.2-3B-Instruct under their respective licences.
No access tokens or personal data are included in this repository.
