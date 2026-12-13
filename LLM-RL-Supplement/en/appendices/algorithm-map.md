# Appendix B: Algorithms and a guide to reading implementations

This appendix is an index to the mathematical development in the chapters. Before selecting an algorithm, identify the feedback available, the objective, and the sampling budget. A method's name does not specify all three. The descriptions below refer to the core mathematical form; implementations may combine additional components.

## B.1 Objectives, estimators, and algorithms

| Method | Main feedback | Learning signal | Main assumptions or choices | Chapter |
|---|---|---|---|---|
| NTP / SFT | Target tokens in data | Cross-entropy | Data prefixes, masks, and sample weights | [11](../chapters/11-language-model-as-policy.md) |
| Bradley–Terry reward model | Pairwise response preferences | Logistic likelihood of reward differences | Additive reward ambiguity and distribution shift | [12](../chapters/12-reward-and-kl.md) |
| KL-regularized policy optimization | Scalar reward | Expected reward minus KL | Reference support and relative reward/KL scales | [12](../chapters/12-reward-and-kl.md) |
| Soft Bellman equations | Step rewards | Reference-weighted log-sum-exp | Sufficient state, termination, and discounting | [12](../chapters/12-reward-and-kl.md) |
| GAE | Rewards and value predictions | Weighted sum of TD residuals | Bootstrap error, $\lambda$, and termination | [13](../chapters/13-ppo-rlhf.md) |
| TRPO | Advantages | Surrogate optimization within a trust region | KL direction and approximate constraints | [13](../chapters/13-ppo-rlhf.md) |
| PPO | Advantages | Sign-sensitive clipped local ratio | Old-state distribution; clipping provides no hard KL guarantee | [13](../chapters/13-ppo-rlhf.md) |
| DPO | Preferred and dispreferred response pairs | Logistic loss of an implicit reward difference | Preference model, comparison coverage, and reference policy | [14](../chapters/14-direct-preference-optimization.md) |
| IPO | Preference pairs | Squared loss with a finite target margin | Theoretical objective versus length-normalized implementations | [14](../chapters/14-direct-preference-optimization.md) |
| KTO | Desirable/undesirable labels for individual responses | Utility relative to a KL reference point | Reference estimation and class weighting | [14](../chapters/14-direct-preference-optimization.md) |
| ORPO | Demonstrations and preference pairs | SFT plus an odds-ratio preference term | A geometric mean score is not response probability | [14](../chapters/14-direct-preference-optimization.md) |
| SimPO | Preference pairs | Mean log-probability difference and margin | A changed objective without a separate reference model | [14](../chapters/14-direct-preference-optimization.md) |
| Online DPO / OAIF | Comparisons of newly generated responses | Preference loss on the data fixed for the current update | Online collection does not by itself produce a REINFORCE gradient | [14](../chapters/14-direct-preference-optimization.md) |
| REINFORCE | Scalar returns | Score function multiplied by return | Variance and complete response probability | [11](../chapters/11-language-model-as-policy.md), [15](../chapters/15-reinforce-rloo-grpo.md) |
| ReMax | Returns and a greedy-response baseline | Return minus an action-independent baseline | Additional generation cost | [15](../chapters/15-reinforce-rloo-grpo.md) |
| RLOO | Several returns for the same input | Leave-one-out baseline | Conditional independence, group size, and sampling snapshot | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GRPO | Group returns | Standardized group coefficients and clipping | Difficulty/length weighting, constant-reward groups, and KL | [15](../chapters/15-reinforce-rloo-grpo.md) |
| REINFORCE++ | Returns and KL contributions | Batch normalization and clipping | Statistical scope and paper/implementation version | [15](../chapters/15-reinforce-rloo-grpo.md) |
| Dr. GRPO | Group returns | Removal of length and group-standard-deviation normalization | Self-inclusive mean scaling and clipping remain relevant | [16](../chapters/16-stable-reasoning-optimization.md) |
| DAPO | Correctness and length feedback | Asymmetric clipping and token aggregation | Dynamic sampling, long responses, and collection cost | [16](../chapters/16-stable-reasoning-optimization.md) |
| GSPO | Group returns | Response-level geometric ratio and clipping | The geometric ratio is not exact trajectory importance sampling | [16](../chapters/16-stable-reasoning-optimization.md) |
| CISPO | Group returns | Clipped, stopped-gradient weight multiplying log probability | Gradient behavior differs from PPO's flat regions | [16](../chapters/16-stable-reasoning-optimization.md) |
| Soft Adaptive Policy Optimization | Group returns | Smooth ratio-dependent gradient attenuation | Temperature, length weighting, and local approximation | [16](../chapters/16-stable-reasoning-optimization.md) |
| RLVR | Rule-based or execution-based verification | Verifiable task reward | False positives and exploitable verifiers | [17](../chapters/17-verifiable-rewards-and-exploration.md) |
| Process rewards / reward shaping | Step feedback or a potential function | Stepwise return modification | Policy invariance requires conditions, including terminal potentials | [17](../chapters/17-verifiable-rewards-and-exploration.md) |
| Best-of-$N$ / MCTS / PUCT | Candidate or process scores | Inference-time search and selection | Search with a fixed model does not update its parameters | [17](../chapters/17-verifiable-rewards-and-exploration.md), [20](../chapters/20-pretraining-distillation.md) |
| Multi-turn actor-critic | Environment rewards and costs | Trajectory returns and turn-level advantages | Partial observation, tool masks, and compressed histories | [18](../chapters/18-multiturn-agent-rl.md) |
| Trajectory importance sampling | Behavior and target probabilities | Exact change of measure over trajectories | Support coverage and potentially large variance | [19](../chapters/19-offpolicy-and-systems.md) |
| V-trace | Off-policy TD residuals | Multi-step value target with truncated ratios | Truncation-dependent fixed point and coverage | [19](../chapters/19-offpolicy-and-systems.md) |
| STaR / ReST-EM | Acceptance or filtering feedback | Generate, filter, and fit a likelihood objective | Task acceptance rates, support, and approximate EM | [20](../chapters/20-pretraining-distillation.md) |
| Sequence distillation / GKD | Teacher responses or distributions | Likelihood or distribution matching | Teacher/student prefixes and sampling-gradient conventions | [20](../chapters/20-pretraining-distillation.md) |
| RPT | Subsequent observed text | Reward for prediction after sampled reasoning | Byte boundaries, initialization, and experimental scope | [20](../chapters/20-pretraining-distillation.md) |
| Quiet-STaR / RLP | Quality of future-token predictions | Predictive benefit of sampled reasoning | Shared scorer, stopped gradients, and distinct paper definitions | [20](../chapters/20-pretraining-distillation.md) |

All algorithm attributions and source versions are given in the corresponding chapters. This table does not assert that methods with the same feedback optimize the same objective or have comparable computational cost.

## B.2 A minimal procedure for reading an implementation

1. Write down the task and reward. Identify quantities that are only diagnostics.
2. Identify the actual behavior distribution, current policy, old snapshot, and regularization reference.
3. Mark learned action tokens, tool observations, EOS, padding, and truncation boundaries.
4. Write the return or advantage estimator, including every stop-gradient operation.
5. Expand ratios, clipping, KL terms, and denominators. State whether each statistic is per response, per task group, per microbatch, per worker, or global.
6. Separate the one-update mathematical objective from the data-refresh loop and the approximations introduced by distributed execution.
7. Evaluate on independent tasks under an explicit compute budget.

For example, two implementations can use the same clipped token objective while dividing by different token counts. Their parameters may then follow different average update directions, even if both are described as GRPO. Chapter 16 gives a finite example of this effect; Chapter 19 explains how worker-level reductions can introduce it.

The map focuses on discrete-token language-model training. DDPG, TD3, and SAC remain relevant to other settings, but they are outside the main learning sequence here. To study an additional method, use the same questions about objectives, distributions, and estimators.

[English contents](../README.md) · [Notation and terminology](notation-and-glossary.md)
