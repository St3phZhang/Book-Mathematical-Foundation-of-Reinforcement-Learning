# Authoring and source audit: Chapters 18–21

**Scope.** English Chapters 18–21 were prepared from the Chinese files in repository `main` at baseline commit `7d8b78da44eab6eb6b2381cba2d488e8ece0ff48`. The Chinese source and shared experiment implementation were left unchanged. Representative original English Chapters 2, 9, and 10 informed the exposition: a concrete problem, explicit notation, derivations in small steps, numerical examples, algorithms, questions, and exercises. Sources were checked on 2026-12-13. This is the author's audit; an independent review is a separate step.

## Chapter-level findings and changes

| Chapter | Content and teaching review | Main changes in the English text | Remaining limits |
|---|---|---|---|
| 18: Multi-turn agents | The hidden-obstacle example connects observability, tool use, credit assignment, and cost. The chapter retains the complete trajectory derivation and both direct and score-function calculations. | Added an explicit belief-state update and a primary POMDP source; made fixed-environment assumptions, absorbing padding, action masks versus attention masks, and pre-action baseline information explicit. Added reward accumulation within semi-Markov actions alongside duration-dependent discounting. Separated the three unrelated uses of “SAPO.” | Search-R1 and Agent Lightning illustrate modeling choices; they do not establish a universal ranking. The optional 2026 SAPO entries are identified by exact source versions, not presented as mature general theory. Learned context management and changing tools require additional score terms or environment modeling. |
| 19: Behavior policies and systems | The sequence from temperature/support through trajectory ratios, local surrogates, and V-trace supplies the needed prerequisites. Numerical examples distinguish three quantities often conflated: target value, clipped reward mean, and V-trace fixed point. | Specified actual behavior probabilities including sampler state; restricted the fixed-point theorem to its stationary, tabular setting; clarified the next-state actor bootstrap and stopped-gradient coefficient. Pinned the official RLax source to a commit. Explained distributed averaging of unequal batches and data selection by completion time. | No claim of neural-network convergence or universally acceptable policy lag. The chapter's V-trace algorithm is a teaching implementation; PipelineRL's stated experiments use capped importance-weighted REINFORCE. General changing-behavior convergence is outside the displayed theorem. |
| 20: Training stages and distillation | Conditional acceptance, task weighting, EM, sequence/token distillation, text-derived rewards, and shared-parameter gradients are developed separately. Their relationship is explained through objectives and sampling distributions. | Added Kim–Rush sequence-level distillation and the original ReST paper. Distinguished the sampling objective from beam-mode distillation and teacher-prefix KL from student-prefix updates. Pinned STaR, Hinton, GKD, Quiet-STaR, RPT, RLP, and DeepSeek-R1 versions. Preserved ReST$^{\mathrm{EM}}$ base-model reinitialization, RPT's byte-boundary rule and initialization scope, full shared-reward differentiation, and common-baseline cancellation. Removed an unused Llama 3 citation. | **RLP v2 has an unresolved internal description conflict:** its introduction mentions interleaving likelihood training; Section 2.4 and Algorithm 1 explicitly specify the thought-policy objective without standard NTP loss. The English chapter follows the explicit method, identifies the conflict, and infers no unpublished configuration. Claims of global monotonic improvement do not follow for the clipped, normalized, shared-network update. |
| 21: Experiments and evaluation | The chapter connects equations to an executable finite-policy experiment, then introduces evaluation assumptions and budgets. All original numerical examples, pass@$k$ proof, paired comparison, and four project stages remain. | Added the intermediate softmax-gradient cancellation; distinguished the V-trace fixed point from the unnormalized weighted mean. Pinned evaluation references and added primary bootstrap/uncertainty sources. Marked proposed model projects as unexecuted and actual results as finite-policy evidence. | The 33 checks establish consistency of specified expressions, not real-LLM performance. Candidate coverage differs from deployed selection success. Problem, generation, and training-run uncertainty require different sampling units. |

All 20 original exercises and solutions remain. All original numbered display equations remain: 17 in Chapter 18, 18 in Chapter 19, 23 in Chapter 20 (including 20.8a), and 11 in Chapter 21. Optional explanatory boxes contain additional unnumbered derivations. The four English chapters contain approximately 15,600 whitespace-delimited words, including equations, algorithms, and references; these counts are descriptive rather than a quality criterion.

## Verified claim-to-source map

The entries below identify primary sources and the claims they support. Textbook examples and algebraic extensions are explicitly labeled in the chapters and should not be read as reported experiments from these papers. Exact reference numbers remain local to each chapter.

### Chapter 18

| Claim or use | Verified primary source and version | Location or evidence |
|---|---|---|
| Retrieved text conditions later decisions but has no sampled-action loss term | Jin et al., [Search-R1, arXiv:2503.09516v4](https://arxiv.org/html/2503.09516v4), 21 July 2025 | Section 3.1 and Appendix A; retrieved-token loss masking. |
| Execution state, model observation, and a complete model call as action | Luo et al., [Agent Lightning, arXiv:2508.03680v1](https://arxiv.org/html/2508.03680v1), 5 August 2025 | Sections 3.1–3.3, including the POMDP and credit-assignment interface. |
| Conditional token-level KL in the search-agent SAPO method | Li et al., [Improving Search Agent with One Line of Code, arXiv:2603.10069v1](https://arxiv.org/abs/2603.10069v1), 10 March 2026 | Identity and proposed mechanism verified; cited as an optional extension. |
| A different SAPO uses shared autoregressive action/value outputs | Liang et al., [Single-Rollout Autoregressive Policy Optimization, arXiv:2608.19842v4](https://arxiv.org/abs/2608.19842v4), 26 October 2026 | Identity, turn-level GAE, and auxiliary on-policy SARSA mechanism; no cross-method ranking inferred. |
| Hidden states, observations, and a sufficient belief representation | Kaelbling, Littman, and Cassandra, [Planning and Acting in Partially Observable Stochastic Domains](https://www.cassandra.org/arc/papers/aij98.pdf), *Artificial Intelligence* 101(1–2):99–134, 1998 | Original paper on POMDPs and belief-state updates; the two-cell belief example is our teaching construction. |
| Variable-duration actions need duration-dependent discounts | Sutton, Precup, and Singh, [Between MDPs and Semi-MDPs](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf), *Artificial Intelligence* 112(1–2):181–211, 1999 | Temporal abstraction and semi-Markov continuation discounting. |

### Chapter 19

| Claim or use | Verified primary source and version | Location or evidence |
|---|---|---|
| V-trace target, recursion, fixed-point policy, and actor bootstrap | Espeholt et al., [IMPALA](https://proceedings.mlr.press/v80/espeholt18a.html), ICML 2018, PMLR 80:1407–1416 | Section 4, equations (1)–(3), Section 4.2, and Appendix A. The stationary tabular theorem does not cover arbitrary changing neural policies. |
| Pipelining, in-flight parameter changes, mixed caches, and capped REINFORCE | Piché et al., [PipelineRL, arXiv:2509.19128v1](https://arxiv.org/html/2509.19128v1), 23 September 2025 | Section 2 and Sections 4–5.1. Reported gains stay scoped to the paper's experiments. |
| Candidate truncation and renormalization | Holtzman et al., [The Curious Case of Neural Text Degeneration, arXiv:1904.09751v2](https://arxiv.org/abs/1904.09751v2), 14 February 2020; ICLR 2020 | Nucleus sampling; the support counterexample is independently derived. |
| PPO is a local surrogate with repeated minibatch updates | Schulman et al., [PPO, arXiv:1707.06347v2](https://arxiv.org/abs/1707.06347v2), 28 August 2017 | Clipped surrogate formulation. It is not substituted for a full trajectory-distribution correction. |
| Implementation distinguishes value errors from actor advantages | Google DeepMind, [RLax `vtrace.py`](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py), commit `036c859d6be16659db1dce7e4381431149a8eed3` | Commit obtained from the official repository; raw file at the exact commit was fetched and read. `vtrace_td_error_and_advantage` forms the next-state bootstrap, separate policy-gradient clipping, and stopped value targets. This is a source inspection, not an executed RLax training reproduction. |

### Chapter 20

| Claim or use | Verified primary source and version | Location or evidence |
|---|---|---|
| Correct-answer filtering and answer-conditioned rationalization | Zelikman et al., [STaR, arXiv:2203.14465v2](https://arxiv.org/abs/2203.14465v2), 20 May 2022; NeurIPS 2022 | Original iterative generation, rationalization, and fine-tuning procedure. |
| Original ReST generation/improvement cycle | Gulcehre et al., [ReST, arXiv:2308.08998v2](https://arxiv.org/abs/2308.08998v2), 21 August 2023 | Primary method source, added to avoid treating ReST$^{\mathrm{EM}}$ as the origin of every ReST claim. |
| ReST$^{\mathrm{EM}}$ and initialization from the base model each round | Singh et al., [Beyond Human Data, arXiv:2312.06585v4](https://arxiv.org/html/2312.06585v4), 18 April 2024; TMLR 2024 | Section 3 and Algorithm 1. The fixed-task conditional-acceptance EM derivation is explicitly the textbook's analysis; task aggregation is not silently equated with a different objective. |
| RPT's actual matching rule and experiment scope | Qingxiu Dong et al., [Reinforcement Pre-Training, arXiv:2506.08007v1](https://arxiv.org/html/2506.08007v1), 9 June 2025 | Section 3, equation (3), and Section 3.3: byte-prefix/token-boundary matching, DeepSeek-R1-Distill-Qwen-14B initialization, OmniMATH, difficulty filtering. |
| Thoughts scored through future-token prediction with a mixing head | Zelikman et al., [Quiet-STaR, arXiv:2403.09629v2](https://arxiv.org/html/2403.09629v2), 18 March 2024 | Sections 4.3–4.4. Only the stated mechanism is summarized; no universal replacement-of-pretraining claim. |
| RLP's reward, corrected group advantage, clipped thought update | Hatamizadeh et al., [RLP, arXiv:2510.01265v2](https://arxiv.org/html/2510.01265v2), 1 March 2026; ICLR 2026 camera-ready | Section 2, equations (5)–(8), Section 2.4, and Algorithm 1. The Introduction/method conflict remains documented. Shared-reward full differentiation and common-baseline cancellation are our independent mathematical analysis. |
| Soft target distributions and temperature | Hinton, Vinyals, and Dean, [Distilling the Knowledge in a Neural Network, arXiv:1503.02531v1](https://arxiv.org/abs/1503.02531v1), 9 March 2015 | Original soft-target distillation paper; no unversioned link remains. |
| Sequence-level objective and beam-mode approximation | Kim and Rush, [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/), EMNLP 2016, pp. 1317–1327 | Section 3.2. Added because Hinton's paper alone does not supply this sequence-level formulation and approximation. |
| Student-generated prefixes and fixed-prefix divergence updates | Agarwal et al., [On-policy Distillation, arXiv:2306.13649v3](https://arxiv.org/html/2306.13649v3), 17 January 2024; ICLR 2024 | Section 3 and Algorithm 1; explicit distinction from differentiation through the sampling process. |
| Supervised students can inherit behavior from an RL-trained teacher | DeepSeek-AI et al., [DeepSeek-R1, arXiv:2501.12948v2](https://arxiv.org/html/2501.12948v2), 4 January 2026 | Distillation sections and Appendix B.4.3. Teacher training and student training are reported separately. |

### Chapter 21

| Claim or use | Verified primary source and version | Location or evidence |
|---|---|---|
| Combinatorial pass@$k$ estimator | Chen et al., [Evaluating Large Language Models Trained on Code, arXiv:2107.03374v2](https://arxiv.org/abs/2107.03374v2), 14 July 2021 | Section 2. The chapter supplies the subset-indicator proof and states the independent-sampling assumptions. |
| Evaluation must account for test-time compute | Snell et al., [Scaling LLM Test-Time Compute Optimally, arXiv:2408.03314v1](https://arxiv.org/html/2408.03314v1), 6 August 2024 | Explicit compute allocation and model-scaling comparisons; pinned v1 replaces an unversioned reference. |
| Conditional RL/DPO correspondence | Rafailov et al., [DPO, arXiv:2305.18290v3](https://arxiv.org/abs/2305.18290v3), 29 July 2024; NeurIPS 2023 | Reward-policy transformation; population, comparison coverage, and realizability assumptions are stated. |
| GAE boundary example | Schulman et al., [GAE, arXiv:1506.02438v6](https://arxiv.org/abs/1506.02438v6), 20 October 2018; ICLR 2016 | Original estimator, with a clearly identified later arXiv revision. The termination/cutoff numbers are independently computed. |
| V-trace effective fixed-point policy | [IMPALA](https://proceedings.mlr.press/v80/espeholt18a.html), ICML 2018 | Same primary source and assumptions as Chapter 19. |
| Bootstrap estimation | Efron, [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552), *Annals of Statistics* 7(1):1–26, 1979 | Publication identity confirmed using DOI and a [copy of the original paper](https://blogs.helsinki.fi/bk-club/files/2012/05/Efron_Bootstrap_AS1979.pdf). Paired problem resampling is our application with its sampling unit specified. |
| Finite-run uncertainty in RL evaluation | Agarwal et al., [Deep RL at the Edge of the Statistical Precipice, arXiv:2108.13264v4](https://arxiv.org/abs/2108.13264v4), 5 January 2022; NeurIPS 2021 | Interval estimates and variability of finite training runs; no unrelated benchmark improvement is claimed. |

## Verification record

The existing script was executed without modification from the repository root:

```bash
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --output /tmp/english-18-21-check
```

It exited successfully with 33 checks passed and maximum absolute error `1.0767720048932006e-10`. The independently rerun numerical outputs agree with the saved textbook results:

| Quantity | Rerun value |
|---|---|
| Analytic optimum | `(0.7989726093006055, 0.14696279851039798, 0.054064592188996466)` |
| Exact policy-gradient final probabilities | `(0.7989726093006054, 0.14696279851039762, 0.05406459218899711)` |
| Population-DPO final probabilities | `(0.7989726093006054, 0.14696279851039787, 0.05406459218899672)` |
| True binary-reward logit gradient | `(0.125, 0.0625, -0.1875)` |
| First standardized group-gradient component, $K=4$ | `0.20562896934131855` |
| Exact / capped one-step reward estimates | `0.6 / 0.2` |
| V-trace effective policy, cap one | `(2/3, 1/3)` |

Structural checks found all original equation tags and exactly five exercises in each assigned English chapter, no Chinese-language text in those chapter bodies, and working local navigation/example links. Mathematical expressions were excluded from Markdown-link validation. These checks complement, and do not replace, the independent editorial and mathematical review.

## Evidence boundary carried into subsequent review

RLP's internal source inconsistency cannot be resolved by translating or changing algebra. The edition must continue to identify the exact version, prefer its explicit algorithm when describing the stated update, and leave the actual unpublished training configuration undetermined. Likewise, no finite-grid result should be upgraded into an empirical claim about actual LLM training. All additional course-project stages remain proposed experiments until independently executed.
