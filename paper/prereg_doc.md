% Pre-registration v1.0 (frozen 2026-12-08, before main-study generation)
Copy of PREREGISTRATION.md from the project repository. v1.0 was frozen at commit e4feaa1, amendment v1.1 at commit 3528944 and Addendum A1 at commit ef4931d.

**Title:** Is the Diversity of AI Models an Illusion? Shared teacher lineage and correlated errors in distilled reasoning models
**Author:** Aarnav Baddam
**Drafted:** 2026-12-08, before any main-study outputs were generated.
**Freeze rule:** v1.0 is frozen (hashed and committed) before the first full 500-item run. The 20-item timing pilot is used only for feasibility (speed, truncation, parsing). Its outputs are discarded and are not part of any analysis.

## 1. Question

When two small models with different base architectures are distilled from the same teacher, do they make the same mistakes more often than their accuracy and item difficulty predict? If yes, ensembling such models buys less independence than their different architectures suggest.

## 2. Models (all run locally, GGUF Q4_K_M, Ollama, RTX 4060 8 GB)

| Role | Model | Base | Teacher / post-training |
|---|---|---|---|
| R1 student, Qwen arch | DeepSeek-R1-Distill-Qwen-7B | Qwen2.5-Math-7B | DeepSeek-R1 traces |
| R1 student, Llama arch | DeepSeek-R1-Distill-Llama-8B | Llama-3.1-8B | DeepSeek-R1 traces |
| Same-arch, different teacher | Qwen2.5-Math-7B-Instruct | Qwen2.5-Math-7B | Qwen's own SFT + RL |
| Same-arch, different teacher | Llama-3.1-8B-Instruct | Llama-3.1-8B | Meta's own SFT + RLHF |
| R1 student, Qwen2.5-7B-Instruct base | OpenThinker-7B | Qwen2.5-7B-Instruct | DeepSeek-R1 traces (OpenThoughts-114k) |
| Second teacher | OpenThinker3-7B | Qwen2.5-7B-Instruct | QwQ-32B traces (OpenThoughts3) |
| Base control | Qwen2.5-7B-Instruct | Qwen2.5-7B | Qwen's own SFT + RL |

GGUF sources: Ollama `deepseek-r1:7b`, `qwen2.5:7b-instruct`, `llama3.1:8b`; bartowski Q4_K_M GGUFs on Hugging Face for the rest.

OpenThinker-7B vs OpenThinker3-7B is a same-base, different-teacher pair (R1 vs QwQ-32B). Limitation stated in advance: no QwQ-32B student on a non-Qwen architecture exists at 8B or below to my knowledge, so the second teacher has no cross-architecture pair. No separate independent control is added: the three instruct models fill that role.

## 3. Data and decoding

- Items: MATH-500 (HuggingFaceH4/MATH-500, test split, 500 items), all items, every model.
- Prompt: `{problem}\n\nPlease reason step by step, and put your final answer within \boxed{}.` (no system prompt).
- Decoding: temperature 0.6, top_p 0.95, seed 0, one sample per item, max 16,384 new tokens. Same settings for every model, including the instruct models.
- Server: Ollama 0.40.19, flash attention on, q8_0 KV cache, 2 parallel slots (same for all models). Batched decoding means outputs are not bit-reproducible; this is accepted.
- Run order: all models on a fixed 150-item level-stratified subset first (seed 0, `pilot_items` in run_eval.py), then extended to all 500. **Primary analysis = all 500 items.** The 150-item results are a declared interim, used for drafting only, and do not change any hypothesis, metric or model.
- Answer extraction: last `\boxed{}` in the final answer, else in the reasoning trace.
- Grading: math-verify symbolic equivalence, with a normalized string fallback for text answers.
- Stored per item: model, item, chosen answer, correct, token count, truncated flag, seconds, raw output.

## 4. Hypotheses

Pairs: S = (R1-Qwen-7B, R1-Llama-8B), same teacher, different architecture. B = (Qwen2.5-Math-7B-Instruct, Llama-3.1-8B-Instruct), their architecture-matched counterparts without the shared teacher.

- **H1 (excess error overlap).** Difficulty-adjusted error correlation is higher for S than for B: DiD = r(S) - r(B) > 0.
- **H2 (same wrong answer).** Among items both models get wrong, the share where both give the same final answer is higher for S than for B.
- **H3 (ensemble cost).** In accuracy-matched three-model majority votes, trios containing both R1 students gain less over their best member than trios that do not.
- **H4 (exploratory).** Same-teacher/different-architecture pairs are more alike than same-architecture/different-teacher pairs (R1-Qwen-7B vs Qwen2.5-Math-7B-Instruct; OpenThinker-7B vs OpenThinker3-7B; OpenThinker-7B vs Qwen2.5-7B-Instruct). Full 7x7 matrix of r reported.

## 5. Metrics

- **Difficulty-adjusted error correlation r.** Item difficulty d_i = mean error rate over all models *not in the pair* (leave-pair-out). For each model, fit logistic regression of error on logit(d_i). Then r is the Pearson correlation of the two models' residuals (observed minus predicted error) across items.
- **Raw overlap (reported, not tested):** P(both wrong), Cohen's kappa on correctness.
- **Wrong-answer agreement:** for items both wrong with both answers parsed, share with math-verify-equivalent answers.
- **Ensemble gain:** majority-vote accuracy minus best single-member accuracy; trios accuracy-matched within 3 points.

## 6. Inference

- Item-level bootstrap (10,000 resamples) for all CIs.
- One-sided tests for H1 to H3. Holm correction across H1 to H3 at alpha = 0.05. H4 is exploratory, no correction claimed.
- Practical threshold: DiD on r must exceed 0.05 to be called meaningful, as well as statistically significant.

## 7. Truncation and robustness

- Primary: truncated outputs count as wrong (that is what a user sees).
- Robustness 1: drop every item truncated for any model in the pair.
- Robustness 2: report truncation rates per model. If two models are truncated on the same items, shared errors may only reflect shared length, so this is reported next to H1.
- Robustness 3: by MATH level (1-2, 3, 4-5).
- Robustness 4 (if time): a second seed for the two R1 students to measure within-model sampling noise, which bounds how high any between-model agreement can be.

## Amendment v1.1 (2026-12-08, same evening, before any main-study output was inspected)

At this point the only outputs that exist are the discarded R1-Qwen-7B pilot and R1-Qwen-7B items from the running 150-item pass. No pair statistic had been computed on real data.

**Problem found while testing analyze.py on simulated data.** With only 5 other models, the leave-pair-out difficulty d_i is coarse (6 possible values). Two conditionally independent models still show r_adj of about 0.20 (`analyze.py --selftest`). The size of this bias depends on the two models' accuracies. S (two reasoning models, about 85-90%) and B (two instruct models, much weaker) differ a lot in accuracy, so S vs B is not a clean contrast. In one simulated null its mean was -0.038 (`sim_null_SB.py`), and the sign depends on the accuracies. A parametric-bootstrap null calibration was also tried, and it rejected a true null (p = 0.01), so it was dropped.

**Fix: an anchored, architecture-matched contrast.** Fix one model (the anchor) and compare its error correlation with two partners of similar accuracy that differ only in teacher. Under the null, the coarse-difficulty bias then cancels. In simulation (n = 500, 300 replications, `sim_null.py`), the mean null DiD is 0.000 with matched accuracy, +0.005 when the partner is 5 points less accurate, and -0.006 when it is 4 points more accurate. The false-positive rate is 0.03 to 0.06 at a nominal 0.05.

**Revised hypotheses** (H3 and H4 unchanged):
- **H1 (primary).** Anchor = R1-Distill-Llama-8B. DiD = r(anchor, OpenThinker-7B) - r(anchor, OpenThinker3-7B) > 0. The two partners share the same base (Qwen2.5-7B-Instruct) and differ only in teacher: R1, which they share with the anchor, versus QwQ-32B.
- **H2 (primary).** Same contrast, using the same-wrong-answer share.
- **H1b (secondary, CI only).** r(anchor, R1-Qwen-7B) - r(anchor, OpenThinker3-7B).
- **Original S vs B (secondary, CI only).** Reported with the warning above.
- Holm correction across H1, H2 and H3, as before.

**Power, stated honestly.** The simulated SD of the null DiD at n = 500 is about 0.08, so the minimum detectable effect is about 0.2 (80% power, one-sided 0.05). The 0.05 practical threshold is kept, but effects of that size cannot be detected with 7 models and 500 items. At n = 150 the SD is about 0.15.

## 8. Known limitations (stated in advance)

- 4-bit quantization changes outputs slightly from the full-precision models.
- One benchmark (math, free-form). No multiple-choice distractor analysis in v1.
- Prior work: Kim et al. 2025 (arXiv:2506.07962) report correlated errors driven by provider and architecture, and wrong-answer agreement, on leaderboard data. This study adds the controlled teacher-lineage contrast (S vs B, DiD) on generated reasoning outputs.

## Addendum A1 (2026-12-17): POST-HOC EXPLORATORY analyses, written AFTER the primary results were seen

Everything above stays unchanged and is still the confirmatory plan. The primary results stand as reported: H1 not supported (DiD +0.04, 95% CI [-0.18, 0.26], Holm p = 0.75), H2 not supported (-0.04, CI [-0.19, 0.09], Holm p = 0.75), and H3 untestable under the 3-point matching rule. The three most accurate models span 4 points (93, 92, 89%), and no other model is within 5 points of them.

These two analyses were added after the results were known. They are labeled exploratory, carry no multiplicity correction, and are reported next to the primary results, never in place of them. Code is in `posthoc.py`.

- **X2 (pooled same-wrong-answer).** Reason: the primary H2 rests on very few items where both models are wrong. This version pools all reasoning-model pairs. Same-teacher pairs are the three pairs among R1-Qwen, R1-Llama and OpenThinker-7B (all R1). Different-teacher pairs are each of those with OpenThinker3 (QwQ). The statistic is the mean same-wrong share of the same-teacher pairs minus that of the different-teacher pairs. Caveat: every different-teacher pair includes OT3, the second most accurate model, so teacher and partner accuracy are partly confounded.
- **X3 (accuracy-adjusted ensemble gain).** Reason: the 3-point matching rule left no eligible trios with this model set. This version computes majority-vote gain over the best member for all 35 trios, using the same vote rule as before. It then fits by OLS: gain ~ 1 + [contains both R1 students] + mean member accuracy + accuracy spread. The coefficient on the indicator is the statistic, and negative means less gain, which is what the hypothesis predicts. Caveat: only 5 of the 35 trios contain both R1 students, the trios share members so they are not independent, and the linear accuracy adjustment is a modeling assumption.
- Inference: item bootstrap with 2,000 resamples, 95% percentile CI, one-sided uncorrected p.
