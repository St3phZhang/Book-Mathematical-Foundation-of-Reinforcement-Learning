# Appendix C: Sources and the scope of the evidence

The numbered bibliography at the end of each chapter is the authoritative reference list for that chapter. Numbers restart in each chapter. This appendix explains how to read those references and where to find the evidence for the main learning objectives.

## C.1 Three kinds of statements

**A definition or algorithm from a paper.** The reference identifies the original work and the version used. When implementations differ, the text states the form being taught. For example, a formula labeled GRPO is not assumed to describe every later training library that uses that name.

**A reported empirical finding.** The text attributes the finding to its study and retains the relevant scope. A result obtained for particular models, tasks, reward functions, and compute budgets does not establish that one optimizer is universally superior. A reward model's evaluation accuracy also does not guarantee that its errors remain unchanged after policy optimization.

**A teaching derivation or example.** The four-cell grid, the finite candidate distributions, and many calculations in this supplement are constructed to explain the mathematics. They are not experiments reported in the cited papers. A derivation states its assumptions; the supporting paper motivates the underlying method rather than certifying every numerical value used in the example.

These categories can appear in the same section. For example, Chapter 12 cites the original paired-comparison model and regularized MDP theory, then derives a finite-support optimum and computes an original three-response example.

## C.2 Evidence by chapter

| Chapter | Claims requiring primary evidence | Main source families and their use |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#references) | Training stages; the score-function estimator | Llama 3, InstructGPT, and DeepSeek-R1 document particular pipelines; Williams supplies the original REINFORCE foundation. The probability tree and maximum-likelihood counterexample are textbook constructions. |
| [12](../chapters/12-reward-and-kl.md#references) | Pairwise preferences, KL regularization, AI feedback, reward reliability | Bradley and Terry; InstructGPT; DPO; regularized MDP theory; Constitutional AI and RLAIF; primary studies of reward overoptimization and evaluator bias. |
| [13](../chapters/13-ppo-rlhf.md#references) | GAE, trust regions, PPO clipping, and RLHF components | The original GAE, TRPO, and PPO papers, together with InstructGPT. The text separates theoretical trust-region statements from practical clipping. |
| [14](../chapters/14-direct-preference-optimization.md#references) | Direct preference objectives and online collection | DPO, IPO, KTO, ORPO, SimPO, online AI feedback, and self-rewarding studies. Each supplies a distinct objective or data procedure; shared terminology does not imply equivalence. |
| [15](../chapters/15-reinforce-rloo-grpo.md#references) | Baseline invariance, leave-one-out estimation, and group normalization | Foundational policy-gradient and baseline work; RLOO, ReMax, DeepSeekMath, and REINFORCE++. The finite-group expectation and variance calculations are shown explicitly. |
| [16](../chapters/16-stable-reasoning-optimization.md#references) | Exact definitions of recent optimization variants | Dr. GRPO, DAPO, GSPO, MiniMax-M1/CISPO, and Soft Adaptive Policy Optimization. Their formulas are used to study weighting and differentiation, without inferring a universal performance ranking. |
| [17](../chapters/17-verifiable-rewards-and-exploration.md#references) | Process feedback, shaping invariance, tree search, and verification limits | Let's Verify Step by Step, Math-Shepherd, potential-based shaping, AlphaGo Zero, pass@$k$, and reward-overoptimization studies. Search is distinguished from parameter learning. |
| [18](../chapters/18-multiturn-agent-rl.md#references) | Partial observation, temporal abstraction, and tool-agent training | POMDP and semi-Markov foundations; Search-R1, Agent Lightning, and explicitly identified agentic SAPO works. The query-cost gradient example is derived for the textbook task. |
| [19](../chapters/19-offpolicy-and-systems.md#references) | V-trace, sampling transformations, and asynchronous collection | IMPALA's formal V-trace analysis, nucleus sampling, PipelineRL, and official RLax code. The code is an implementation cross-check, with its revision specified in the chapter. |
| [20](../chapters/20-pretraining-distillation.md#references) | Self-training, distillation, and reasoning-assisted pretraining objectives | STaR, ReST/ReST-EM, classical and sequence-level distillation, GKD, RPT, Quiet-STaR, and RLP. Initialization, task distributions, and stopped-gradient choices are treated separately. |
| [21](../chapters/21-experiments-and-evaluation.md#references) | Evaluation estimators, compute budgets, and model-selection bias | The original pass@$k$ paper, test-time-compute research, and Cawley–Talbot's analysis of selection bias, together with sources for the mathematical checks. The recorded finite-policy experiment is this repository's own computation. |

## C.3 Version and implementation conventions

An arXiv identifier with a suffix such as `v2` identifies the checked paper version. A formal proceedings page or DOI identifies the published work. The original publication year and the date of a later checked preprint can differ; chapter references make that distinction when relevant.

Official repositories are useful for details that affect an implemented objective, such as masks, denominator scope, and stopped gradients. A mutable repository link is a reading entry point. It does not establish a frozen reproduction environment. When a particular code expression is used as evidence, the chapter gives a commit reference where it was checked. The numerical experiments delivered with this supplement use the local program and do not depend on those training repositories.

The source audit focuses on whether a reference supports a particular claim, not on reaching a reference count. Foundational sources were added where a recent language-model paper alone did not adequately establish the mathematical provenance. Duplicate mentions of a paper across chapters are intentional when it supports different derivations; they are not separate studies.

## C.4 Original book and editorial continuity

The original book was inspected at upstream commit [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3). Representative English readings included Chapter 2 on motivating grid examples and Bellman equations, Chapter 9 on policy representation and objectives, and Chapter 10 on actor-critic methods and baseline invariance.

The English supplement follows that teaching progression: explain the problem, define the mathematical quantities, derive the update, and return to an explicit example. It uses new prose and its own grid task. It does not reproduce original-book chapter passages. The [Chinese historical audit](../../cn/research/book-audit-notes.md) records where the original book supplies prerequisites and where the additional treatment begins.

## C.5 Review records and remaining boundaries

The [English review record](../review/README.md) identifies authoring groups, independent reviewers, corrections, and remaining limitations. The authoring records supply more detailed mappings between claims and checked sources. They distinguish mathematical analysis from papers' empirical claims.

No large-model training or complete reproduction of the cited research is claimed. References to recent pretraining-related proposals describe the objectives and experiments documented in those works. They do not establish that these proposals replace conventional next-token pretraining in general.

[English contents](../README.md) · [Validation and reproducibility](validation-and-reproducibility.md)
