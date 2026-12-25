# Reinforcement Learning for Language Models: Mathematical Principles and Algorithms

An independent English supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters 11–23.

**Who it is for.** Readers who have studied the original book's ten chapters, or who already know MDPs, Bellman equations, temporal-difference learning, policy gradients, baselines, actor-critic methods, and importance sampling. No experience in training large models is needed.

**What you will learn.** A language model generates one token at a time, choosing each by probability, so it can be treated as a policy. Where, then, does the reward come from? How is an advantage estimated? How should we update when the data came from an older policy? When a model calls tools over several turns, which step deserves the credit? Following these questions, the supplement derives the update methods most often used to train large models (PPO, DPO, RLOO, GRPO, and later variants), then turns to verifiable rewards, tool agents, asynchronous training, distillation, and evaluation. Each chapter starts from a problem, states the objective and its estimator, and continues with hand calculations, a summary, questions and answers, and exercises with solutions; most chapters also give algorithms.

**Where it stops.** The supplement covers the core mechanisms of mainstream training pipelines for text language models. RL with safety constraints is covered in Section 12.9. Two topics are left to optional appendices: Appendix F.3 finds an equilibrium when preferences form a cycle, and Appendix G treats majority-vote rewards and self-proposed problems. Problems that contain images appear only in a short optional passage at the end of Section 17.7. Diffusion language models, robot control, and the details of multimodal training are not developed.

**Where to start.** Go straight to [Chapter 11](chapters/11-language-model-as-policy.md). For a refresher, reread Chapters 9–10 of the original book first. If you have one topic in mind, choose chapters from the [reading routes](#three-reading-routes) below.

[Continuous edition](BOOK.md) · [中文版](../cn/README.md)

The supplement was written independently with AI assistance; it is not written or endorsed by the original author.

## Contents

| Chapter | Title | Questions it answers |
|---|---|---|
| 11 | [From language modeling to sequential decision-making](chapters/11-language-model-as-policy.md) | How do token probabilities define a policy, and how do maximum likelihood and policy gradients differ? |
| 12 | [From preferences to rewards and KL regularization](chapters/12-reward-and-kl.md) | How can a reward be learned from pairwise comparisons, and what policy is optimal under a KL penalty to a reference distribution? How should the reward be written when helpfulness, honesty, and safety conflict, when the reward model makes mistakes, or when people want different things? |
| 13 | [From advantage estimation to PPO and RLHF](chapters/13-ppo-rlhf.md) | How is an advantage estimated for each token, and how can one batch of trajectories be reused without letting the policy move too far? Can a value model still be trusted on very long responses? |
| 14 | [Direct preference optimization in training pipelines](chapters/14-direct-preference-optimization.md) | Can preference data update the policy directly, without a reward model, and what does this assume? |
| 15 | [From REINFORCE to RLOO and GRPO](chapters/15-reinforce-rloo-grpo.md) | What do independent baselines, group centering, standardization, and clipping each do to the gradient estimator? How should several rewards be normalized? What does the update improve when a reward depends on the other responses in the group? |
| 16 | [Objectives and stability for long responses](chapters/16-stable-reasoning-optimization.md) | When responses differ in length, how do weighting, filtering, clipping, and the definition of the ratio change the update? How can one model think more or less on request? |
| 17 | [Verifiable rewards, process supervision, and search](chapters/17-verifiable-rewards-and-search.md) | What information do verifiers, process labels, reward shaping, and search each contribute? With only right-or-wrong labels for whole responses, how can each token receive a reward? Without a reference answer, how can a rubric be turned into a reward? |
| 18 | [Exploration, entropy, and reward hacking](chapters/18-exploration-entropy-and-reward-hacking.md) | What can be done when successful responses are never sampled? Why does the entropy of a policy keep falling? How can reward hacking be found and limited during training? |
| 19 | [Reinforcement learning for multi-turn tool-using agents](chapters/19-multiturn-agent-rl.md) | How do histories, tool observations, costs, and credit across turns enter the policy gradient? When the opponent is the model itself, in which direction does training move? When the context is too small, how can a model be trained to write summaries and memories? What if tool results carry malicious instructions? |
| 20 | [Behavior policies, asynchronous sampling, and training systems](chapters/20-offpolicy-and-systems.md) | Which policy generated the data, and which differences can importance sampling and V-trace correct? Can trajectories from an expert, or the model's own past successes, be mixed in? What if the routes of an MoE model change? How should sampling and training share the machines, and how stale do the data become as a result? |
| 21 | [Pretraining, self-training, reinforcement learning, and distillation](chapters/21-pretraining-distillation.md) | How do filtering, reinforcement learning, and teacher distillation fit together in real training pipelines? Can a model teach itself when no stronger teacher exists? In what order should several domains be trained? Does RL teach new solutions or make old ones more frequent? How can a model keep learning from user feedback after deployment? |
| 22 | [Checking formulas with finite examples](chapters/22-finite-experiments.md) | Can formulas and gradient estimates be verified independently on a small example? If two methods share an end point, do they share a path? |
| 23 | [Evaluating actual language models](chapters/23-evaluation.md) | How should success rates, preference win rates, and reward models each be evaluated? How do we know that a gain comes from the reward used in training? How can two methods be compared fairly under a stated budget, and how can results at a larger budget be predicted? If training simply continues, does it reach the optimum? |

### Appendices

- [A. Notation and terminology](appendices/notation-and-glossary.md): symbols, reward indexing, masks, how the running example changes between chapters, and a list of Chinese and English terms.
- [B. Training mechanisms and a guide to reading implementations](appendices/algorithm-map.md): the objective, estimator, and assumptions of each algorithm, and an order for reading code.
- [C. Source guide](appendices/source-guide.md): how to tell reported results from textbook derivations, and which works each chapter relies on.
- [D. Validation and reproducibility](appendices/validation-and-reproducibility.md): how to run the experiments, check the text, and rebuild the continuous edition.
- [E. RL objectives derived from ordinary text (optional)](appendices/rl-pretraining-research.md): the objectives and derivations of RPT, Quiet-STaR, and RLP.
- [F. Other preference objectives (optional)](appendices/dpo-variants.md): IPO, KTO, ORPO, and SimPO compared with DPO, and how to find an equilibrium when preferences form a cycle.
- [G. Learning signals without reference answers (optional)](appendices/label-free-rewards.md): majority-vote rewards and self-proposed problems, and when they push the policy the wrong way.

## Three reading routes

1. **Complete course:** study Chapters 1–10 of the original book, then read Chapters 11–23 in order.
2. **Preference learning and RLHF:** review original Chapters 9–10, then read Chapters 11–14, 20, and 23. Continue with Appendix F to compare further preference losses.
3. **Reasoning and tool agents:** read Chapters 11–13 and 15–23, returning to Chapter 14 when direct preference losses come up.

Each chapter opens by saying which sections to read first. Passages marked "Optional" and Appendices E, F, and G can be skipped at first with little effect on later chapters. Section 22.5.2 refers back to the optional V-trace material in Chapter 20, which you can read at that point.

## The running example: From a word problem to tool calls

The supplement starts from one word problem: "Ming has 3 pens and buys 4 more. How many pens are there? Write the expression, then the answer." To keep hand calculation easy, `3+4` and `=7` each count as one token, and `EOS` ends the response. A verifier looks at the final answer and accepts the response only if it equals 7.

![Tokens and verifier results for the three responses](../examples/figures/answer-tokens-en.svg)

At first the model only chooses among three complete responses: `3+4 =7 EOS`, `4+3 =7 EOS`, and `3+4 EOS`, which stops after the expression. Every expectation can therefore be worked out by hand. The example then grows: responses are split into token decisions, and user preferences between ways of writing the answer and different lengths are added. Finally the task becomes writing code for a library whose installed version is unknown, with a tool that can look it up. Probability factorizations, preference losses, group baselines, tool costs, and off-policy corrections can therefore all be compared with explicit numbers in these small tasks.

With rewards for correctness, the three responses receive $`(1,1,0)`$. Some chapters use preference scores $`(2,1,0)`$ instead, to separate the two correct responses; the objective being optimized then changes too. Each change is stated in the chapter where it occurs and listed in [Appendix A.5](appendices/notation-and-glossary.md).

## Running the experiments

From the repository root:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_policy.py --check --plot --output /tmp/llm-rl-results
```

The program depends only on NumPy, plus Matplotlib for plotting. It needs no GPU and downloads no model. It checks formulas from the text by exact enumeration and finite differences, and compares KL-regularized policy optimization with DPO on three candidate responses.

The repository includes one set of results: the [numerical report](../examples/results/report.json), [training values](../examples/results/training.csv), and [convergence plot](../examples/results/convergence.svg). [Chapter 22](chapters/22-finite-experiments.md) explains how to read them, and [Appendix D](appendices/validation-and-reproducibility.md) lists the checks.

## Building the continuous edition

[BOOK.md](BOOK.md) combines the chapter files and appendices. After editing the text, rebuild it from the repository root:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language en \
  --output /tmp/llm-rl-supplement-en.md \
  --revision main
```

`--revision` selects the version that code and image links point to; `main` can be replaced by a commit SHA.

## Scope and references

The supplement covers the mathematics of training objectives, gradient estimators, and training pipelines. Model architecture, tokenizers, and distributed systems appear only where they affect these questions.

Each chapter ends with the papers and official reports it relies on, with versions where possible. A paper's experimental findings apply to the models, tasks, and budgets it used; the running examples, and derivations marked as teaching constructions, are the supplement's own. See [Appendix C](appendices/source-guide.md).
