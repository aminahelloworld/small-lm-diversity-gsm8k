# Analysis plan (fixed before any accuracy was computed)

Written: 2026-11-25, after data collection and structural checks, **before** computing any accuracy.
Agreed by: Amina Nurlanova (decision), with Claude and ChatGPT as independent analysts.

## Data
- 3 models × 250 GSM8K test tasks × 6 samples = 4,500 responses (`*.jsonl`).
- Selection split: 50 tasks (`selection_ids` in `config.json`). Main split: 200 tasks (`main_ids`).
- Split re-computed independently from seed 42: identical to `config.json` (all 250 ids).

## Answer extraction
**Primary (strict, fixed before generation):** last `FINAL ANSWER:` line → first number in it; else last `\boxed{}` → first number; else `invalid`. Numbers normalised (commas, `$`, trailing `.0` removed).
- `invalid` = incorrect.
- Truncated responses (hit 512 tokens) are scored by their extracted answer if one exists; otherwise incorrect. Truncation counts are reported per model.

**Secondary (lenient, sensitivity analysis only):** applied only when the strict rule returns `invalid`, in this order:
1. Typo variant `FINAL ANSWAR:` (regex `FINAL\s+ANSW\w*R[\s*]*:`) → first number after it.
2. Last occurrence of `final answer is` / `answer is` (case-insensitive) → first number after it.
3. Last sentence that starts with `So,` / `Therefore,` / `Thus,` / `Hence,` → first number in that sentence.
4. Otherwise still `invalid`.
- No "last number in the whole text" fallback.
- Every answer recovered by the lenient rule is listed for manual review.

## Step 1: model selection (selection split only)
- Metric: mean per-sample accuracy over 50 tasks × 6 samples = 300 answers per model, strict parser, no voting.
- Tie-break 1: fewer invalid answers. Tie-break 2: fewer mean generated tokens.
- Main-split results are not used for selection.

## Step 2: conditions on the 200 main tasks
- **A (single answer):** selected model, `sample_id = 0`.
- **B (repeated sampling):** selected model, samples 0–5, majority vote.
- **C (model diversity):** samples 0 and 1 from each of the 3 models (6 answers), majority vote.

**Majority vote:** only valid answers vote. If no valid answers → incorrect. If two or more answers share the top count → tie.
- Primary: tie = incorrect. Tie rate is reported.
- Secondary: accuracy on non-tied tasks only.

## Robustness (variant 2)
- A: mean accuracy over all 6 single samples of the selected model.
- C: mean accuracy over all combinations of 2-of-6 samples per model (15³ = 3,375 combinations per task), same voting and tie rule.
- B has a single realisation (all 6 samples).

## Quality vs diversity (decision 2б)
- Self-voting accuracy for each model (its own 6 samples, majority vote).
- Compare C with the average self-voting accuracy of its 3 member models, and with the best member. Supporting evidence only, not proof.

## Further metrics
- Error correction rate: P(condition correct | A incorrect). Error amplification rate: P(condition incorrect | A correct).
- Invalid and truncation rates per model; mean generated tokens and generation time per condition (compute ≠ number of answers).
- Pairwise error overlap between models (how often two models are wrong on the same task).

## Statistics
- 95% bootstrap CIs over tasks (10,000 resamples, seed 42).
- B vs C: exact McNemar test on paired task-level correctness + paired bootstrap CI of the difference.
- 200 tasks → small differences (a few points) may not be significant; this is reported, not hidden.

---
## Addendum (2026-11-26, after analysis; the plan above is unchanged)
Terminology only, no change to any rule or result: the "majority vote" defined above is a **plurality vote**
(the most frequent valid answer wins even with fewer than half of the votes; a shared top count is a tie).
This is exactly how the rule above is written and implemented. The paper uses the term "plurality vote".
