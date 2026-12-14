# Appendix C: Sources and the scope of the evidence

The numbered bibliography at the end of each chapter is the authoritative reference list for that chapter. Numbers restart in each chapter. This appendix explains how to read those references and where to find the evidence for the main learning objectives.

## C.1 Four kinds of statements

**A definition or algorithm from a paper.** The reference identifies the original work and the version used. When implementations differ, the text states the form being taught. For example, a formula labeled GRPO is not assumed to describe every later training library that uses that name.

**A reported empirical finding.** The text attributes the finding to its study and retains the relevant scope. A result obtained for particular models, tasks, reward functions, and compute budgets does not establish that one optimizer is universally superior. A reward model's evaluation accuracy also does not guarantee that its errors remain unchanged after policy optimization.

**A model-adoption claim.** The source must identify a model/version and the method or component actually used. A paper's existence, an evaluation on a base model, or a training framework supporting an optimizer does not establish that a released model used it. “RL” alone leaves the optimizer unspecified. Multiple generations within one vendor are not independent cross-company adoption.

**A teaching derivation or example.** The four-cell grid, the finite candidate distributions, and many calculations in this supplement are constructed to explain the mathematics. They are not experiments reported in the cited papers. A derivation states its assumptions; the supporting paper motivates the underlying method rather than certifying every numerical value used in the example.

These categories can appear in the same section. For example, Chapter 12 cites the original paired-comparison model and regularized MDP theory, then derives a finite-support optimum and computes an original three-response example.

## C.2 Evidence by chapter

| Chapter | Claims requiring primary evidence | Main source families and their use |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#references) | Training stages; the score-function estimator | Llama 3, InstructGPT, and DeepSeek-R1 document particular pipelines; Williams supplies the original REINFORCE foundation. The probability tree and maximum-likelihood counterexample are textbook constructions. |
| [12](../chapters/12-reward-and-kl.md#references) | Pairwise preferences, KL regularization, AI and rubric feedback, reward reliability | Bradley–Terry and regularized MDP theory supply foundations. InstructGPT, Constitutional AI, deliberative alignment, Gemini 2.5 and Gemma 3 document actual feedback or training-composition choices. Original studies explain reward overoptimization and evaluator bias. |
| [13](../chapters/13-ppo-rlhf.md#references) | GAE, trust regions, PPO clipping, and RLHF components | The original GAE, TRPO, and PPO papers, together with InstructGPT. The text separates theoretical trust-region statements from practical clipping. |
| [14](../chapters/14-direct-preference-optimization.md#references) | Direct preference objectives and online collection | DPO and the Llama 3 report establish the main objective and a real iterative recipe with chosen-response likelihood and formatting masks. Nearby loss variants remain limited comparisons. |
| [15](../chapters/15-reinforce-rloo-grpo.md#references) | Baseline invariance, leave-one-out estimation, and group normalization | Foundational policy-gradient and baseline work; DeepSeekMath/R1, Qwen2.5/Qwen3 and Command A establish adopted group/leave-one-out mechanisms. ReMax and REINFORCE++ are optional comparisons. |
| [16](../chapters/16-stable-reasoning-optimization.md#references) | Exact definitions of recent optimization variants | Qwen's GSPO/SAPO reports, MiniMax-M1/CISPO and later MiniMax disclosures, Seed, and Kimi establish representative recipes; normalization analysis separates mechanism influence from exact-name adoption. |
| [17](../chapters/17-verifiable-rewards-and-exploration.md#references) | Verifiable and generative feedback, task supply and curricula, verification limits; optional process and search analysis | Qwen3, Seed1.5-Thinking and DeepSeek-V3.2 document task selection or construction; DeepSeekMath-V2 and V4 support generative verification. Let's Verify Step by Step, Math-Shepherd, shaping theory and AlphaGo Zero support the optional analyses; pass@$k$ and reward-overoptimization studies support evaluation limits. |
| [18](../chapters/18-multiturn-agent-rl.md#references) | Partial observation, temporal abstraction, and tool-agent training | POMDP and semi-Markov foundations; Kimi K2/K2.5 and MiniMax environment reports support actual agent training. The query-cost and critical-path examples are textbook constructions. |
| [19](../chapters/19-offpolicy-and-systems.md#references) | V-trace, sampling transformations, and asynchronous collection | Kimi K3 and MiniMax Forge support partial rollouts, queues and probability provenance. IMPALA/V-trace remains a classical optional derivation, not an asserted production implementation. |
| [20](../chapters/20-pretraining-distillation.md#references) | Filtered training, teacher consolidation, and documented stage dependencies | DeepSeek-R1 supplies the full pipeline case; DeepSeek-V4, Kimi K3 and MiniMax M4 establish expert consolidation by OPD. Classical KD/GKD and filtering analyses explain the mechanisms. RL-derived pretraining proposals move to Appendix E. |
| [21](../chapters/21-experiments-and-evaluation.md#references) | Evaluation estimators, compute budgets, and model-selection bias | The original pass@$k$ paper, model-selection analysis, InstructGPT evaluation, LLM-judge research, RewardBench 2 and Anthropic reward-hacking studies. The finite-policy and new evaluation examples are textbook computations. |

## C.3 Version and implementation conventions

An arXiv identifier with a suffix such as `v2` identifies the checked paper version. A formal proceedings page or DOI identifies the published work. The original publication year and the date of a later checked preprint can differ; chapter references make that distinction when relevant.

Official repositories are useful for details that affect an implemented objective, such as masks, denominator scope, and stopped gradients. A mutable repository link is a reading entry point. It does not establish a frozen reproduction environment. When a particular code expression is used as evidence, the chapter gives a commit reference where it was checked. The numerical experiments delivered with this supplement use the local program and do not depend on those training repositories.

The source audit focuses on whether a reference supports a particular claim, not on reaching a reference count. Foundational sources were added where a recent language-model paper alone did not adequately establish the mathematical provenance. Duplicate mentions of a paper across chapters are intentional when it supports different derivations; they are not separate studies.

## C.4 Original book and editorial continuity

The original book was inspected at upstream commit [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3). Representative English readings included Chapter 2 on motivating grid examples and Bellman equations, Chapter 9 on policy representation and objectives, and Chapter 10 on actor-critic methods and baseline invariance.

The English supplement follows that teaching progression: explain the problem, define the mathematical quantities, derive the update, and return to an explicit example. It uses new prose and its own grid task. It does not reproduce original-book chapter passages. The [Chinese historical audit](../../cn/research/book-audit-notes.md) records where the original book supplies prerequisites and where the additional treatment begins.

## C.5 Adoption evidence and disclosure limits

The [2026-12-14 coverage audit](../../review/coverage-and-literature-audit-2026-12-14.md) supersedes the earlier literature-driven inclusion priorities. The [model evidence ledger](../../review/model-training-evidence-2026-12-14.md) records independent checks of OpenAI, Anthropic, Google DeepMind, Meta, DeepSeek, Qwen, Kimi and MiniMax, with additional corroborating model reports where useful.

The curriculum gives greatest weight to repeated actual adoption, allows concise examples from a single influential model family, and retains only a small number of classical or research contrasts needed for understanding. A formal venue improves traceability; it does not establish adoption. Official engineering articles can be the best source for deployed sampling, reward and scheduling details. Their performance statements remain attributed claims, not independently reproduced results.

The ledger also records recent model cards that disclose only broad RL categories. Such entries establish a public-evidence limit; they do not justify reverse engineering an optimizer from benchmark results or a predecessor's recipe.

## C.6 Review records and remaining boundaries

The [English review record](../review/README.md) identifies authoring groups, independent reviewers, corrections, and remaining limitations. The authoring records supply more detailed mappings between claims and checked sources. They distinguish mathematical analysis from papers' empirical claims.

No large-model training or complete reproduction of the cited research is claimed. References to recent pretraining-related proposals describe the objectives and experiments documented in those works. They do not establish that these proposals replace conventional next-token pretraining in general.

[English contents](../README.md) · [Validation and reproducibility](validation-and-reproducibility.md)
