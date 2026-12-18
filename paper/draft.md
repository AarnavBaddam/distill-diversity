% Is the Diversity of AI Models an Illusion? Shared Teacher Lineage and Correlated Errors in Distilled Reasoning Models

Aarnav Baddam

Draft, December 2026

# Abstract

Ensembles of language models help only when the models make different mistakes. Many small open reasoning models are distilled from the same teacher, so a pool that looks diverse because its members use different base architectures may share one source of errors. I tested this in a pre-registered study of seven 7B to 8B models on all 500 MATH-500 problems, run locally at 4-bit precision. The primary test fixed one DeepSeek-R1 student (R1-Distill-Llama-8B) and compared its difficulty-adjusted error correlation with two partners that share a base model with each other and differ only in teacher: OpenThinker-7B (DeepSeek-R1 traces) and OpenThinker3-7B (QwQ-32B traces). Sharing a teacher did not increase error correlation (difference +0.04, 95% CI -0.18 to 0.26, Holm-adjusted p = 0.75) or the share of identical wrong answers (-0.04, CI -0.19 to 0.09). The pre-registered ensemble test could not be run because no trio met the accuracy-matching rule, and a post-hoc, accuracy-adjusted version found no ensemble cost (+0.002, CI -0.004 to 0.009). A second sampling seed showed that a model's own errors agree only weakly across runs (adjusted self-correlation 0.09 to 0.35), so a large part of what looks like a model's error profile is sampling noise. The study rules out a large teacher-lineage effect on this benchmark but cannot detect effects smaller than about 0.2 in correlation.

# Introduction

Combining several models by majority vote is a common way to raise accuracy, and it works best when the members fail on different inputs. A practitioner who builds a pool from models with different architectures, such as one Qwen-based and one Llama-based model, may expect their errors to be close to independent. That expectation may not hold for distilled models. DeepSeek released several small students trained on reasoning traces from DeepSeek-R1, and many community models were trained on the same traces. If students inherit their teacher's mistakes, then two students on different architectures could fail on the same problems, and the pool would be less diverse than it looks.

Kim et al. (2025) evaluated more than 350 language models on two public leaderboards and found substantial correlation in their errors: on one leaderboard dataset, when two models both erred they gave the same answer 60% of the time. Shared architecture and provider drove part of this correlation, and larger, more accurate models had highly correlated errors even across architectures and providers. Leaderboard models differ in many ways at once, so these data cannot separate the effect of the training teacher from the others. This study isolates one factor, the teacher, by comparing models that share a base architecture and differ only in which teacher produced their training traces.

The research question is: when two small models are distilled from the same teacher, do they make the same mistakes more often than their accuracy and the difficulty of each problem predict?

# Related work

**Ensemble diversity.** Majority voting helps only when members make different errors (Hansen and Salamon, 1990). Krogh and Vedelsby (1995) showed that ensemble error falls with the disagreement among members, and Kuncheva and Whitaker (2003) compared many measures of that disagreement. For language models, self-consistency (Wang et al., 2023) votes over several samples from one model. This study votes across models instead.

**Correlated errors in language models.** Kim et al. (2025) found substantial error correlation across more than 350 models, driven partly by shared architecture and provider. Goel et al. (2025) proposed a chance-adjusted agreement metric based on overlapping mistakes and found that model errors grow more similar as capability rises. Both studies compare models that differ in many ways at once. This study holds the base model fixed and varies only the teacher.

**Distillation.** Knowledge distillation trains a student to imitate a teacher (Hinton et al., 2015). Stanton et al. (2021) showed that students often do not match their teacher's predictions closely, even when they have the capacity to. If students do not copy their teacher closely, they may not copy its errors either, which fits the null result reported here.

# Methods

The study design, hypotheses and analysis were pre-registered before the main runs (v1.0, frozen 8 December 2026). An amendment (v1.1) was written the same evening, before any pair statistic had been computed on real data, after simulation showed a bias in the original contrast. Analyses added after the results were known are reported separately as exploratory (Addendum A1). The full pre-registration, with its amendment and addendum, is in the public repository (see Data and code).

## Models

All seven models were run as GGUF Q4_K_M files through Ollama 0.40.19 on one NVIDIA RTX 4060 (8 GB).

| Model | Base | Post-training source | Role |
|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | Qwen2.5-Math-7B | DeepSeek-R1 traces | R1 student |
| DeepSeek-R1-Distill-Llama-8B | Llama-3.1-8B | DeepSeek-R1 traces | R1 student, anchor |
| OpenThinker-7B | Qwen2.5-7B-Instruct | DeepSeek-R1 traces | R1 student |
| OpenThinker3-7B | Qwen2.5-7B-Instruct | QwQ-32B traces | Second teacher |
| Qwen2.5-Math-7B-Instruct | Qwen2.5-Math-7B | Qwen SFT and RL | Same-base control |
| Llama-3.1-8B-Instruct | Llama-3.1-8B | Meta SFT and RLHF | Same-base control |
| Qwen2.5-7B-Instruct | Qwen2.5-7B | Qwen SFT and RL | Base control |

OpenThinker-7B and OpenThinker3-7B share a base model and differ in teacher, which makes them the key pair for the primary contrast.

## Data and decoding

Every model answered all 500 problems of MATH-500 (Lightman et al., 2023), a subset of the MATH benchmark (Hendrycks et al., 2021). The prompt was the problem followed by "Please reason step by step, and put your final answer within \boxed{}." with no system prompt. Decoding used temperature 0.6, top-p 0.95, seed 0, one sample per problem and a limit of 16,384 new tokens, the same for every model. The final answer was the last \boxed{} expression in the output, graded with math-verify symbolic equivalence and a normalized string comparison for text answers. Outputs that hit the token limit were counted as wrong.

## Metrics

Difficulty-adjusted error correlation (r) is the main measure. For a pair of models, each problem's difficulty is the mean error rate of the five models outside the pair. For each model, a logistic regression of error on the logit of difficulty gives a predicted error probability per problem. The statistic is the Pearson correlation, across problems, of the two models' residuals (observed minus predicted error). A value of zero means the two models fail together no more often than difficulty explains.

Same-wrong-answer share is the fraction of problems where both models are wrong and both give mathematically equivalent final answers, among problems where both are wrong and both answers were parsed.

Ensemble gain is the accuracy of a three-model majority vote minus the accuracy of its best member. An answer given by at least two members wins; otherwise the best member's answer is used.

## Hypotheses and inference

The original contrast compared the two R1 students (R1-Distill-Qwen-7B and R1-Distill-Llama-8B) with their same-base instruct counterparts. Simulation showed that with only five models to estimate difficulty, two independent models still show r of about 0.20, and that this bias depends on accuracy. The two pairs differ a lot in accuracy, so amendment v1.1 replaced the contrast with an anchored one: fix one model and compare it with two partners of similar accuracy that differ only in teacher. In simulation this contrast had a mean of zero under the null and a false-positive rate of 0.03 to 0.06 at a nominal 0.05.

- H1 (primary): with R1-Distill-Llama-8B as anchor, r(anchor, OpenThinker-7B) minus r(anchor, OpenThinker3-7B) is greater than zero.
- H2 (primary): the same contrast for the same-wrong-answer share.
- H3 (primary): among accuracy-matched trios (member accuracies within 3 points), trios containing both R1 students gain less from majority voting than other trios.
- H1b and the original contrast are reported as secondary estimates with confidence intervals only.

All intervals come from an item-level bootstrap with 10,000 resamples. H1 to H3 use one-sided tests with Holm correction at alpha = 0.05. A difference in r had to exceed 0.05 to count as meaningful. At 500 problems the simulated standard deviation of the H1 statistic under the null is about 0.08, so the smallest effect the study can detect with 80% power is about 0.2.

# Results

## Accuracy and truncation

| Model | Accuracy | Truncated | Mean tokens |
|---|---|---|---|
| R1-Distill-Qwen-7B | 93.0% | 2.6% | 3,927 |
| OpenThinker3-7B | 92.0% | 4.6% | 4,971 |
| R1-Distill-Llama-8B | 89.0% | 4.4% | 4,065 |
| Qwen2.5-Math-7B-Instruct | 83.4% | 2.0% | 899 |
| OpenThinker-7B | 82.0% | 6.8% | 3,047 |
| Qwen2.5-7B-Instruct | 75.4% | 0.6% | 702 |
| Llama-3.1-8B-Instruct | 48.4% | 3.6% | 1,158 |

The reasoning models wrote about four times as many tokens as the instruct models on average (3,000 to 5,000 against 700 to 1,200). Truncation stayed below 7% for every model.

## Primary tests

| Test | Estimate | 95% CI | Holm p |
|---|---|---|---|
| H1: error correlation, same minus different teacher | +0.038 | -0.184 to 0.258 | 0.75 |
| H2: same-wrong-answer share, same minus different teacher | -0.043 | -0.188 to 0.085 | 0.75 |
| H3: ensemble gain, trios with both R1 students | not testable | | |

The anchor's error correlation was 0.25 with OpenThinker-7B and 0.21 with OpenThinker3-7B. Neither hypothesis was supported. The raw overlap measures, reported but not tested, point the same way: the anchor and OpenThinker-7B were both wrong on 7.8% of problems (Cohen's kappa 0.46 on correctness), and the anchor and OpenThinker3-7B on 5.0% (kappa 0.48). For H2, the anchor and OpenThinker-7B were both wrong on 39 problems and gave the same wrong answer on 3 of them. The anchor and OpenThinker3-7B were both wrong on 25 problems and agreed on 3. H3 could not be tested because the three most accurate models span 4 points (93%, 92% and 89%) and no other model is within 5 points of them, so no trio met the 3-point matching rule.

Dropping every problem that any of the three models in the H1 contrast truncated, so that both pairs use the same problems, gave an H1 estimate of 0.06, so truncation does not explain the result (Robustness 1). Shared truncation was also rare (Robustness 2): the anchor and OpenThinker-7B were both truncated on 4 problems, and the anchor and OpenThinker3-7B on 10. The different-teacher pair shared more truncation, not the same-teacher pair, so shared output length cannot produce a lineage effect here.

By difficulty level (Robustness 3), the H1 estimate was -0.08 on levels 1 and 2 (133 problems), +0.21 on level 3 (105 problems) and +0.07 on levels 4 and 5 (262 problems). The signs do not agree, and each subset is much smaller than the full set, so no level shows a reliable effect.

## Secondary estimates

The R1 student on Qwen versus OpenThinker3-7B as partners of the anchor (H1b) gave -0.06 (CI -0.27 to 0.15). The original pre-registered contrast, R1 students versus instruct counterparts, gave -0.02 (CI -0.20 to 0.16), with the bias warning above.

Across all 21 pairs, difficulty-adjusted error correlation ranged from 0.01 to 0.41, with a mean of 0.13 (Figure 1). The most correlated pair, R1-Distill-Qwen-7B and OpenThinker3-7B (r = 0.41), does not share a teacher. Both are Qwen-based and they are the two most accurate models.

**Figure 1.** Difficulty-adjusted error correlation for every pair of the seven models on all 500 problems. Darker cells mean the two models fail together more often than problem difficulty predicts.

H4 (exploratory) compared the same-teacher, different-architecture pair with three same-architecture, different-teacher pairs. The two R1 students had r = 0.15. The three comparison pairs had r = 0.09 (R1-Distill-Qwen-7B and Qwen2.5-Math-7B-Instruct), 0.05 (OpenThinker-7B and OpenThinker3-7B) and 0.20 (OpenThinker-7B and Qwen2.5-7B-Instruct), a mean of 0.11. The same-teacher pair sits inside that range, so sharing a teacher did not make two models more alike than sharing an architecture. Figure 2 shows the same pattern across all pairs: the three pairs trained on DeepSeek-R1 traces fall within the spread of the other pairs at similar accuracy.

**Figure 2.** Error correlation against the mean accuracy of each pair. Circles are the three pairs whose models were both trained on DeepSeek-R1 traces; squares are all other pairs.

## Exploratory analyses (post hoc)

These analyses were added after the primary results were known and carry no multiplicity correction.

- X2, pooled same-wrong-answer share: the three pairs among the R1 students minus their pairs with OpenThinker3-7B gave -0.012 (CI -0.104 to 0.086, p = 0.61). Every different-teacher pair includes OpenThinker3-7B, which is also one of the most accurate models, so teacher and accuracy are partly confounded.
- X3, accuracy-adjusted ensemble gain: over all 35 trios, a regression of majority-vote gain on an indicator for containing both R1 students, mean member accuracy and accuracy spread gave a coefficient of +0.002 (CI -0.004 to 0.009, p = 0.74). Only 5 trios contain both R1 students, and trios share members.

## Sampling noise

Four models were rerun on the 150-problem subset with a second seed. A model's errors on one seed agreed only weakly with its errors on the other.

| Model | Problems | Adjusted self-correlation | Kappa | Accuracy, seed 0 / seed 1 |
|---|---|---|---|---|
| R1-Distill-Llama-8B | 150 | 0.31 | 0.62 | 88.7% / 87.3% |
| OpenThinker-7B | 150 | 0.09 | 0.46 | 80.0% / 78.0% |
| OpenThinker3-7B | 150 | 0.35 | 0.64 | 91.3% / 92.7% |
| R1-Distill-Qwen-7B | 150 | 0.27 | 0.58 | 92.7% / 92.0% |

Once difficulty is accounted for, much of which problems a model gets wrong changes from one sample to the next. Correlations between two models are limited by this noise, which lowers the power of any test based on single samples.

# Discussion

On MATH-500, sharing a teacher did not make small distilled models fail on the same problems or give the same wrong answers more often than difficulty predicts, and it did not reduce the benefit of majority voting. The confidence intervals are wide, so the study rules out a large lineage effect (a difference in r of about 0.2 or more), not a small one.

The sampling-noise result helps explain why. At temperature 0.6, a model's error on a given problem is partly random. Two models can only share errors to the extent that each model's errors are stable, and for OpenThinker-7B they were barely stable at all. Error-correlation studies that use one sample per problem may mix this randomness with real shared failure modes. Studies of model diversity would gain more from several samples per problem than from more problems.

For practice, the results suggest that on competition math, an ensemble of small reasoning models from the same teacher loses little diversity compared with one built from different teachers. Accuracy differences and difficulty explain most of the overlap.

# Limitations

- One benchmark of free-form math problems. Multiple-choice tasks, where wrong answers come from a fixed set of distractors, may behave differently.
- Seven models, all 7B to 8B and quantized to 4 bits, which changes outputs slightly from the full-precision models.
- The second teacher (QwQ-32B) has no student on a non-Qwen architecture at this size, so the cross-architecture comparison exists only for DeepSeek-R1.
- One sample per problem for the primary analysis. The power analysis shows that effects smaller than about 0.2 in correlation could not be detected.
- Few problems where both models are wrong (25 to 39 per pair), which makes the wrong-answer comparison imprecise.
- Batched decoding on the inference server means outputs are not bit-for-bit reproducible.

# Conclusion

Distillation from a shared teacher did not produce measurable shared errors among small reasoning models on MATH-500. The main source of overlap in errors was problem difficulty, and a large part of each model's error pattern was sampling noise. A follow-up with several samples per problem would be the most direct way to detect smaller lineage effects.

# Data and code

All model outputs, grading code, analysis scripts, simulations and the pre-registration history are public at https://github.com/AarnavBaddam/distill-diversity. The pre-registration was committed before each stage of analysis: v1.0 at commit e4feaa1, amendment v1.1 at commit 3528944 and Addendum A1 at commit ef4931d. An archived copy is available at https://doi.org/10.5281/zenodo.25399042.

# References

- Hendrycks, D., Burns, C., Kadavath, S., et al. (2021). Measuring Mathematical Problem Solving With the MATH Dataset. NeurIPS Datasets and Benchmarks.
- Lightman, H., Kosaraju, V., Burda, Y., et al. (2023). Let's Verify Step by Step. arXiv:2305.20050.
- DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948.
- Guha, E., et al. (2025). OpenThoughts: Data Recipes for Reasoning Models. arXiv:2506.04178.
- Kim, E., Garg, A., Peng, K., and Garg, N. (2025). Correlated Errors in Large Language Models. ICML 2025. arXiv:2506.07962.
- Goel, S., Struber, J., Auzina, I. A., et al. (2025). Great Models Think Alike and this Undermines AI Oversight. arXiv:2502.04313.
- Hansen, L. K., and Salamon, P. (1990). Neural Network Ensembles. IEEE Transactions on Pattern Analysis and Machine Intelligence, 12(10), 993-1001.
- Hinton, G., Vinyals, O., and Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Krogh, A., and Vedelsby, J. (1995). Neural Network Ensembles, Cross Validation, and Active Learning. Advances in Neural Information Processing Systems 7.
- Kuncheva, L. I., and Whitaker, C. J. (2003). Measures of Diversity in Classifier Ensembles and Their Relationship with the Ensemble Accuracy. Machine Learning, 51(2), 181-207.
- Stanton, S., Izmailov, P., Kirichenko, P., Alemi, A. A., and Wilson, A. G. (2021). Does Knowledge Distillation Really Work? NeurIPS 2021. arXiv:2106.05945.
- Wang, X., Wei, J., Schuurmans, D., et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023. arXiv:2203.11171.
