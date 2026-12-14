# Reinforcement Learning for Language Models

## Mathematical principles and algorithms

**An independent English supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters 11–21.**

This supplement is for readers who have studied the original book's ten chapters. It develops the reinforcement-learning ideas used in modern language-model training, from the distinction between next-token prediction and policy optimization to preference learning, reasoning, tool interaction, asynchronous training, and distillation.

The original book supplies the required foundations: Markov decision processes, Bellman equations, Monte Carlo and temporal-difference learning, function approximation, policy gradients, REINFORCE, actor-critic methods, baselines, and importance sampling. The new chapters build on those foundations through a continuing grid-world example. Each chapter develops its objectives and estimators before presenting algorithms, questions and answers, and worked exercises.

The English edition is based on the Chinese supplement at [`7d8b78d`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/7d8b78da44eab6eb6b2381cba2d488e8ece0ff48). The original book was checked at upstream revision [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3). The English edition was revised on 2026-12-14 using actual adoption in influential models as its content-selection criterion. Core mathematical derivations remain; less-used named variants have been compressed, and optional RL-pretraining research has moved to Appendix E. At that stage, the English revision went beyond the earlier Chinese source; the subsequent Chinese synchronization is recorded below. The [coverage audit](../review/coverage-and-literature-audit-2026-12-14.md), [model evidence ledger](../review/model-training-evidence-2026-12-14.md), and [review record](review/README.md) document the decisions.

These are independently written learning materials prepared with AI assistance. They are not official chapters written or endorsed by the original author.

[中文版](../cn/README.md) · [Bilingual entry point](../README.md) · [Continuous English Markdown](BOOK.md) · [Chapter-by-chapter review](review/README.md) · [Bilingual pedagogy review](../review/pedagogy-review-2026-12-14.md)

The [independent chapter recheck](../review/independent-recheck-2026-12-14/README.md) records the subsequent full-chapter audits, new anonymous comparisons, and implemented corrections. The [Chinese synchronization](../review/chinese-sync-2026-12-14/README.md) subsequently brings Chapters 11–21 and Appendices A–E into alignment with the reviewed English source at `154724aa57f3412eb52a8c7427232c30ad71bbc6`. Earlier review records describe their historical editions; the current Chinese curriculum follows the English one.

## Contents and learning sequence

| Chapter | Text | Main mathematical question |
|---|---|---|
| 11 | [From language modeling to sequential decision-making](chapters/11-language-model-as-policy.md) | How do token probabilities define a policy, and how do maximum likelihood and policy gradients differ? |
| 12 | [Preference rewards and KL regularization](chapters/12-reward-and-kl.md) | How can comparisons define a reward, and what policy optimizes reward subject to a reference distribution? |
| 13 | [From GAE and TRPO to PPO-RLHF](chapters/13-ppo-rlhf.md) | How do we assign credit, estimate advantages, and reuse a rollout for controlled policy updates? |
| 14 | [Direct preference optimization](chapters/14-direct-preference-optimization.md) | How can reward reparameterization produce a direct preference loss, and what assumptions support that relation? |
| 15 | [From REINFORCE to RLOO and GRPO](chapters/15-reinforce-rloo-grpo.md) | What do independent baselines, group centering, standardization, and clipping do to a gradient estimator? |
| 16 | [Objectives and stability for long responses](chapters/16-stable-reasoning-optimization.md) | How do length weighting, clipping, filtering, and ratio definitions change the update? |
| 17 | [Verifiable rewards, process feedback, and exploration](chapters/17-verifiable-rewards-and-exploration.md) | How do verification, process labels, shaping, and search produce useful information? |
| 18 | [Reinforcement learning for multi-turn tool agents](chapters/18-multiturn-agent-rl.md) | How should histories, tool observations, costs, and credit across turns enter a policy-gradient calculation? |
| 19 | [Behavior policies and asynchronous training](chapters/19-offpolicy-and-systems.md) | Which distribution generated the data, and which differences can importance sampling or V-trace correct? |
| 20 | [Connecting pretraining, self-training, and distillation](chapters/20-pretraining-distillation.md) | How do filtering, RL, and teacher consolidation connect in documented model-training pipelines? |
| 21 | [Experiments and evaluation](chapters/21-experiments-and-evaluation.md) | How can we verify formulas and compare training or inference procedures under a stated budget? |

### Appendices

- [A. Notation and terminology](appendices/notation-and-glossary.md): policy roles, reward indexing, masks, and changes to the running example.
- [B. Algorithm map](appendices/algorithm-map.md): objectives, estimators, assumptions, and implementation-reading order.
- [C. Source guide](appendices/source-guide.md): primary sources, version conventions, and the distinction between reported findings and textbook derivations.
- [D. Validation and reproducibility](appendices/validation-and-reproducibility.md): executable examples, document checks, and limits of the verification.
- [E. Optional RL-pretraining research](appendices/rl-pretraining-research.md): retained RPT/Quiet-STaR/RLP analyses, outside the main course.

### Three reading routes

1. **Complete course:** read Chapters 1–10 of the original book, then Chapters 11–21 in order.
2. **Preference learning and RLHF:** review original Chapters 9–10, then read Chapters 11–14, 19, and 21.
3. **Reasoning and tool agents:** read Chapters 11–13 and 15–21; return to Chapter 14 when direct preference losses become relevant.

Chapter 11 locates pretraining and post-training in one pipeline. Chapter 20 connects those stages through the DeepSeek-R1 case and develops on-policy consolidation of RL-trained specialists. The optional Appendix E examines RL-derived text objectives after the necessary prerequisites; those research proposals are not presented as standard pretraining stages.

For the main course, follow the problem, derivation, worked example, and algorithm in each chapter. Marked optional blocks supply limited theoretical contrasts. Chapter 14 emphasizes DPO practice; Chapters 15–16 organize optimization by baseline, sample weighting, and update geometry; Chapters 17–21 emphasize feedback, environment construction, system behavior, training dependencies, and evaluation.

## A running example: grid commands, responses, and tool actions

The supplement uses an original four-cell task. The agent starts at $`(0,0)`$ and seeks $`(1,1)`$ by generating commands `R`, `D`, `L`, `U`, and `STOP`. A response initially belongs to a three-element candidate set. We then expand it into token decisions, introduce route preferences and variable lengths, and finally add a hidden obstacle and an information-gathering tool.

The basic success reward is $`(1,1,0)`$ for the three responses. Some chapters instead use preference scores $`(2,1,0)`$ to distinguish two successful routes. These are different objectives. Each change is declared locally and listed in [Appendix A.5](appendices/notation-and-glossary.md#a5-how-the-running-grid-example-changes).

The same example makes it possible to compare probability decompositions, preference losses, group baselines, tool costs, and off-policy corrections with explicit arithmetic. It does not claim to model every property of a real language model.

## Run the numerical examples

From the repository root:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The program uses NumPy and optionally Matplotlib. It requires no GPU, downloaded model, or inference service. Exact enumeration and finite differences check mathematical identities in the finite example. The optimization experiment compares an exact KL-regularized objective with population DPO under assumptions that permit a common optimum.

Recorded outputs: [numerical report](../examples/results/report.json), [training values](../examples/results/training.csv), and [convergence plot](../examples/results/convergence.svg). [Chapter 21](chapters/21-experiments-and-evaluation.md) explains how to interpret these results.

## Build a continuous reading edition

Chapter files are the canonical text. A standard-library script combines them with the appendices, retaining mathematical expressions and converting chapter links into document navigation:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language en \
  --output /tmp/llm-rl-supplement-en.md \
  --revision main
```

Use a commit SHA in place of `main` to fix linked code and figures to a specific version. The [committed continuous edition](BOOK.md) is generated from the chapter files and appendices.

## Scope and evidence

The focus is the mathematical objective, estimator, and training interface for reinforcement learning in language models. Transformer architecture, tokenizer design, general distributed pretraining, and GPU kernel optimization are discussed only when they affect these questions.

Chapter bibliographies identify the primary sources used for the algorithms and empirical claims. Exact paper versions or formal publications are preferred. A paper's reported experiment supports its stated models, tasks, and budgets; it does not establish a universal ranking of algorithms. Teaching examples and derivations developed for this supplement are identified separately. Details of the independent review and remaining limitations appear in the [review record](review/README.md).
