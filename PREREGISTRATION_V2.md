# Pre-registration v2.0 (2026-12-23, before any v2 output was graded)

**Title:** Is the Diversity of AI Models an Illusion? Study 2: a balanced teacher-by-domain grid
**Author:** Aarnav Baddam
**Status of v1:** Study 1 (`PREREGISTRATION.md`, release v1.0) stands as reported. Nothing here changes it.

## 1. Why a second study

Study 1 compared one anchor with one pair of students, one sample per problem, on one benchmark. Its H1 interval (-0.18 to 0.26) was too wide to separate "no effect" from "moderate effect", its teachers were confounded with training-set size and content, and H3 was untestable. Study 2 is designed to remove those three problems.

Correction to Study 1: it states that QwQ-32B has no student on a non-Qwen architecture at this size. That appears to be wrong. `mlfoundations-dev/openthoughts3_*_llama3` are Llama-architecture 8B students trained on OpenThoughts3 data. See S3 below.

## 2. Data

Public model outputs released by the OpenThoughts team (Guha et al. 2025, arXiv:2506.04178) under `mlfoundations-dev` on Hugging Face. The author did not train these models or generate these outputs. The students are taken to share the Qwen2.5-7B-Instruct base, as that paper describes for its ablations; the weights are no longer public, so this cannot be checked directly.

Nine students in a 3 x 3 grid, each trained on 31,600 examples:

| | math questions | code questions | science questions |
|---|---|---|---|
| Phi-4-reasoning-plus | `e1_math_all_phi_eval_636d` | `e1_code_fasttext_phi_eval_636d` | `e1_science_longest_phi_eval_636d` |
| QwQ-32B | `e1_math_all_qwq_together_eval_636d` | `e1_code_fasttext_qwq_together_eval_636d` | `e1_science_longest_qwq_together_eval_636d` |
| DeepSeek-R1 | `e1_math_all_r1_eval_2e29` | `e1_code_fasttext_r1_eval_2e29` | `e1_science_longest_r1_eval_2e29` |

Within a column the question source is the same and the teacher differs. The training configs for the math column were read and name the three teachers above.

- The `qwq` sets without `_together` are not used: their files are about a quarter of the size, which suggests shortened generations.
- Two repositories (code/phi and science/phi) hold two full uploads. The later one (16 shards) is used; the earlier one (8 shards) is a robustness check.
- Decoding, as recorded in the files: temperature 0.7, up to 32,768 new tokens.

**Tasks.** Every task present for all nine students that can be graded from a public answer key without running code: AIME24 (30 items, 10 repeats), AMC23 (40, 10), JEEBench (515, 3), MATH500 (500, 1), MMLUPro subset (500, 1). That is 1,585 items and 3,245 graded answers per student. GPQA Diamond is excluded because its answer key is access-gated. Coding tasks are excluded because grading needs code execution. MATH500 and MMLUPro keys are matched to the public datasets by question text; items that do not match are dropped for all students and counted.

**What was seen before this was written.** File lists, column names, item and repeat counts, decoding settings, question text and metadata for one example per task, training configs, and the aggregate accuracies printed on the dataset cards of math/phi, math/qwq_together, R1-Distill-Llama-8B and openthoughts3_100k_llama3. Files were downloaded, but no model output was read, no answer was graded and no pair or trio statistic was computed. The accuracies showed that teachers differ a lot in student accuracy, which is why the margins in section 4 exist.

## 3. Grading

Answer = last `\boxed{}` in the output, as in Study 1. Math answers: `grade.py` (math-verify plus normalized string). Multiple choice: exact match of the letter set. JEEBench integer: numeric equality; numeric: within 0.01. No boxed answer = wrong. Wrong answers to the same item are grouped into equivalence classes with the same rules.

## 4. Primary hypotheses

"Same" = the 9 pairs with one teacher and two different question domains. "Different" = the 18 pairs with two teachers and two different domains. No pair in either set shares training questions.

- **H1, error correlation.** Per student and item, take the mean error over repeats. Regress it on the logit of the mean error of the seven students outside the pair (logistic, per task), and correlate the two students' residuals over all items. Statistic: mean r(Same) minus mean r(Different).
- **H2, same wrong answer.** Per item, the probability that one draw from each student gives the same wrong answer, given both are wrong and parsed. Statistic: mean over items of Same minus Different, using items where both are defined. The comparison is within item, so item difficulty and number of options cancel.
- **H3, ensemble cost.** Accuracy of a three-model plurality vote (ties split evenly) over one student per domain. Statistic: mean accuracy of the 6 all-different-teacher trios minus the 3 single-teacher trios. Each student appears equally often on both sides, so mean member accuracy is identical by construction and no accuracy matching is needed.

**Null bias and margins.** Simulation (`v2/sim_v2.py`, `v2/sim_null_v2.py`, `v2/sim_h23.py`) with no shared teacher errors shows H2 is unbiased, but H1 and H3 are pushed upward when teachers differ in student accuracy: up to +0.024 for H1 and +0.013 for H3 in the worst case tried. So:

| | margin the interval must clear | smallest estimate called meaningful |
|---|---|---|
| H1 | 0.03 | 0.05 |
| H2 | 0 | 0.02 |
| H3 | 0.015 | 0.015 |

**Inference.** Item bootstrap within task, 10,000 resamples. The one-sided p is the share of resamples at or below the margin, Holm-corrected over H1 to H3. Items are resampled, students are not, so a second test covers students: an exact permutation test over the 36 ways of shuffling teacher labels within domains (smallest possible p = 0.028).

**Decision rule, fixed now.**
- *Supported*: Holm p < 0.05, permutation p < 0.05 and the estimate reaches the meaningful size.
- *Ruled out at a meaningful size*: the upper end of the 95% interval is below the meaningful size. The known bias is upward, so this is conservative.
- *Inconclusive*: anything else.

**Expected precision.** Simulated SD of the H1 statistic is about 0.013, against about 0.11 in Study 1 (from its bootstrap interval).

## 5. Secondary (estimates and intervals only)

- **S1** Same questions, different teacher: H1 and H2 statistics for the 9 same-domain pairs against Different. Compares the pull of shared questions with that of a shared teacher.
- **S2** Noise ceiling: split-half correlation of each student's residuals over repeats, on tasks with 3 or more repeats.
- **S3** Cross-architecture crossover, closest to Study 1: R1-Distill-Llama-8B and openthoughts3_100k_llama3 (Llama; R1, QwQ) against OpenThinker-7B and openthoughts3_100k (Qwen; R1, QwQ). [r(R1,R1) + r(QwQ,QwQ)] - [r(R1,QwQ) + r(QwQ,R1)] over 2, with difficulty taken from the nine grid students, on tasks all four share.
- **S4** Each task on its own, and each teacher on its own.

## 6. Robustness

R1: first uploads for the two phi students. R2: `636d` runs for code/r1 and science/r1 (none exists for math/r1). R3: drop items where any student has an answer with no `\boxed{}`. R4: one repeat per item.

## 7. Limitations known in advance

Three teachers and nine students on one base model. The R1 column comes from a different evaluation batch from the other two, so batch and teacher are partly confounded; R2 checks this for two of three students. The item bootstrap treats the nine students as fixed; the permutation test is coarse. "Teacher" includes everything about a teacher's traces, including length and style.

## Amendment v2.1 (2026-12-23, before any pair, trio or permutation statistic was computed)

All student outputs were graded once with the section 3 rule to check the grader. Per-student accuracies, missing-answer rates and samples of outputs without a `\boxed{}` were read. No statistic from sections 4 to 6 had been computed. Three problems showed up.

1. **Finished answers without a box.** On MMLUPro many outputs end with "Answer: E" or a bare letter (66% unboxed for code/QwQ, 0% for code/Phi). Counting these as wrong would turn a formatting habit into a shared "error". Fix: if an output has no `\boxed{}`, an explicit answer statement that ends the output is accepted (`extract` in `v2/grade_v2.py`: last 300 characters after any `</think>`, and the statement must be at the very end). Also, an option letter with its text ("G. -2 m") and a number with a unit ("6.15 L") are now read.
2. **Outputs that never finish.** Many hard items end in loops or run out of tokens, most of all for the Phi students (60% to 71% of AIME24 answers for two of the three). Sections 4 and 5 still count these as wrong, as in Study 1. But a teacher that makes its students run on would then produce correlated errors with no shared wrong reasoning. New robustness check **R5**: error rates over parsed answers only, using items where all nine students have at least one parsed answer. **Interpretation rule, fixed now:** if H1 is supported in the primary analysis but the R5 interval does not clear the same 0.03 margin, the paper will describe the effect as shared failure to finish, not as shared wrong answers. H2 already uses parsed answers only.
3. **S3 data.** The Qwen `openthoughts3_100k` outputs cover only AIME24 among the graded tasks. S3 uses the 30k pair instead: `openthoughts3_30k_eval_2e29` (Qwen) and `openthoughts3_30k_llama3_eval_5554` (Llama), which also match in training size. The Llama file uses a different MMLUPro prompt, so S3 uses the other four tasks.
