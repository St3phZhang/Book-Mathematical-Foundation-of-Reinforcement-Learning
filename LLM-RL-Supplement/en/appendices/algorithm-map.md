# Appendix B: Training mechanisms and a guide to reading implementations

This appendix helps you find the chapter that covers each method and relate an implementation, in a paper or in code, to the formulas in this book. Before selecting an algorithm, identify the feedback available, the objective, and the sampling budget. A method's name often leaves some of these open, so the table lists them explicitly. The descriptions refer to the core mathematical form; implementations may combine additional components.

## B.1 Training mechanisms and implementation examples

| Method | Main feedback | Learning signal | Main assumptions or choices | Chapter |
|---|---|---|---|---|
| NTP / SFT | Target tokens in data | Cross-entropy | Data prefixes, masks, and sample weights | [11](../chapters/11-language-model-as-policy.md) |
| Bradley–Terry reward model | Pairwise response preferences | Logistic likelihood of reward differences | Additive reward ambiguity and distribution shift | [12](../chapters/12-reward-and-kl.md) |
| KL-regularized policy optimization | Scalar reward | Expected reward minus KL | Reference support and relative reward/KL scales | [12](../chapters/12-reward-and-kl.md) |
| Soft Bellman equations | Step rewards | Reference-weighted log-sum-exp | Sufficient state, termination, and discounting | [12](../chapters/12-reward-and-kl.md) |
| RLHF with a safety constraint (Safe RLHF) | Separate comparisons of helpfulness and harm, plus labels of harmful responses | Reward $`R-\lambda C`$; $`\lambda`$ rises when the average harm exceeds the limit and falls when there is room | The constraint is on average harm, so single responses may still cross the line; labels are needed to fix the zero point of the cost | [12.9.1](../chapters/12-reward-and-kl.md) |
| Conservative rewards | Scores from several reward models | Subtract the disagreement among the models from the average score, or take the lowest score | Finds only errors that differ between models; shared biases, such as a preference for length, must be measured separately; good but rare responses are also marked down | [12.10.2](../chapters/12-reward-and-kl.md) |
| Combining policies | One reward for each kind of preference | Normalized weighted geometric mean of the individual optimal policies, so new weights need no retraining | All rewards share one reference policy and one $`\beta`$; combining token by token and interpolating parameters (Rewarded soups) are both approximations | [12.11](../chapters/12-reward-and-kl.md) |
| GAE | Rewards and value predictions | Weighted sum of TD residuals | Bootstrap error, $`\lambda`$, and termination | [13](../chapters/13-ppo-rlhf.md) |
| TRPO | Advantages | Surrogate optimization within a trust region | KL direction and approximate constraints | [13](../chapters/13-ppo-rlhf.md) |
| PPO | Advantages | Sign-sensitive clipped local ratio | Old-state distribution; clipping provides no hard KL guarantee | [13](../chapters/13-ppo-rlhf.md) |
| VAPO | Terminal reward and value predictions | Value pretraining, separate $`\lambda`$ for values and policy, and a length-dependent $`\lambda_\pi`$ | Whether the value model is reliable; a length-dependent $`\lambda`$ adds its own bias | [13.9](../chapters/13-ppo-rlhf.md) |
| DPO | Preferred and dispreferred response pairs | Logistic loss of an implicit reward difference | Preference model, comparison coverage, and reference policy | [14](../chapters/14-direct-preference-optimization.md) |
| Iterative / online preference optimization | Comparisons of newly generated responses | Preference loss on the data fixed for the current update | Online collection does not by itself produce a REINFORCE gradient | [14](../chapters/14-direct-preference-optimization.md) |
| REINFORCE | Scalar returns | Score function multiplied by return | Variance and complete response probability | [11](../chapters/11-language-model-as-policy.md), [15](../chapters/15-reinforce-rloo-grpo.md) |
| RLOO | Several returns for the same input | Leave-one-out baseline | Conditional independence, group size, and sampling snapshot | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GRPO | Group returns | Standardized group coefficients and clipping | Difficulty/length weighting, constant-reward groups, and KL | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GDPO | Several rewards for the same group of responses | Standardize each reward within the group, then add with weights | The effective weight of each reward varies between groups, so the objective is no longer a fixed weighted sum | [15.5.3](../chapters/15-reinforce-rloo-grpo.md) |
| Paired comparisons within a group | Wins and losses among the responses of one group | Use the win rate within the group as the reward and subtract the group mean | Improves the win rate against the frozen current policy; the group mean is always $`1/2`$ and shows no progress; with cyclic preferences, the updates may circle around the equilibrium | [15.4.3](../chapters/15-reinforce-rloo-grpo.md) |
| Normalization analysis (Dr. GRPO example) | Group returns | Removal of length and group-standard-deviation normalization | Self-inclusive mean scaling and clipping remain relevant | [16](../chapters/16-stable-reasoning-optimization.md) |
| DAPO | Correctness and length feedback | Asymmetric clipping and token aggregation | Dynamic sampling, long responses, and collection cost | [16](../chapters/16-stable-reasoning-optimization.md) |
| GSPO | Group returns | Response-level geometric ratio and clipping | The geometric ratio is not exact trajectory importance sampling | [16](../chapters/16-stable-reasoning-optimization.md) |
| CISPO | Group returns | Clipped, stopped-gradient weight multiplying log probability | Gradient behavior differs from PPO's flat regions | [16](../chapters/16-stable-reasoning-optimization.md) |
| Soft Adaptive Policy Optimization | Group returns | Smooth ratio-dependent gradient attenuation | Temperature, length weighting, and local approximation | [16](../chapters/16-stable-reasoning-optimization.md) |
| Entropy bonus, Clip-Cov / KL-Cov | The policy's own probabilities | Reward a spread-out distribution, or restrain the tokens that reduce entropy most | The former changes the objective; the latter changes the update rule | [18.3](../chapters/18-exploration-entropy-and-reward-hacking.md) |
| RLVR | Rule-based or execution-based verification | Verifiable task reward | False positives and exploitable verifiers | [17](../chapters/17-verifiable-rewards-and-search.md) |
| Monitor penalties and independent audits | A monitor's judgment of reward hacking | Subtract a penalty from the reward, or use the monitor only to find problems and repair the verifier | Monitors miss cases; putting one in the reward may teach the policy to evade it | [18.4](../chapters/18-exploration-entropy-and-reward-hacking.md) |
| Process rewards / reward shaping | Step feedback or a potential function | Stepwise return modification | Policy invariance requires conditions, including terminal potentials | [17](../chapters/17-verifiable-rewards-and-search.md) |
| Implicit process rewards (PRIME) | Response-level right-or-wrong labels | The reward model is the log probability ratio of two language models, which splits into a process reward for each token | It is not zero when the response ends, so adding it to the reward changes the objective; the reward model must be updated along with the policy | [17.4.1](../chapters/17-verifiable-rewards-and-search.md) |
| Best-of-N / MCTS / PUCT | Candidate or process scores | Inference-time search and selection | Search with a fixed model does not update its parameters | [17](../chapters/17-verifiable-rewards-and-search.md), [21](../chapters/21-pretraining-distillation.md) |
| Multi-turn policy training | Environment rewards and costs | Trajectory returns and turn-level advantages | Partial observation, tool masks, and compressed histories | [19](../chapters/19-multiturn-agent-rl.md) |
| GiGPO | Returns of several trajectories for one task | Group the moments that share a state, and add the step-level coefficient to the whole-return coefficient | States must recur and be recognizable; a state reached once gives no step-level signal | [19.6.1](../chapters/19-multiturn-agent-rl.md) |
| Self-play (SPIRAL) | Who wins the game | One set of parameters plays both sides; each action is multiplied by the score of its own side, with a separate baseline for each role | The two scores always add up to zero, so progress must be measured with fixed opponents or held-out tasks; responding only to the latest opponent can go in circles | [19.8.4](../chapters/19-multiturn-agent-rl.md) |
| CompactionRL | Task outcome and value predictions | Treat summaries as actions and use PPO with a value model, carrying advantages back across compaction boundaries | Whether the value model can read compacted contexts; the cross-segment advantage is approximate | [13.9.4](../chapters/13-ppo-rlhf.md), [19.8.5](../chapters/19-multiturn-agent-rl.md) |
| External memory (MemAgent) | Whether the final answer is right | Rewrite the memory after each chunk; each rewrite is an action and shares the trajectory advantage with the final answer | What is missed or recorded wrongly early on cannot be recovered later; the more chunks there are, the weaker the signal for remembering at the first chance | [19.8.6](../chapters/19-multiturn-agent-rl.md) |
| Trajectory importance sampling | Behavior and target probabilities | Exact change of measure over trajectories | Support coverage and potentially large variance | [20](../chapters/20-offpolicy-and-systems.md) |
| Mixing in expert trajectories (LUFFY) | Group returns, with one response from an expert | Use the mean reward of the whole group as the baseline, and weight expert tokens by shaped probabilities | An expert trajectory is not a sample from the current policy, so the update contains imitation | [20.5.1](../chapters/20-offpolicy-and-systems.md) |
| Replaying old successful trajectories (RLEP) | Group returns, with several responses that were answered correctly in the past | Compute the group mean over new and old responses together, and treat the replayed ones as on-policy samples | Without importance weights this imitates the old policy, and the bias grows as the current policy moves away from it | [20.5.1](../chapters/20-offpolicy-and-systems.md) |
| V-trace (optional) | Off-policy TD residuals | Multi-step value target with truncated ratios | Truncation-dependent fixed point and coverage | [20](../chapters/20-offpolicy-and-systems.md) |
| MoE routing replay | Expert choices recorded during sampling | Compute ratios and gradients under the given routes | Which engine's routes are replayed; the objective is a surrogate conditioned on the routes | [20.10](../chapters/20-offpolicy-and-systems.md) |
| Filtered SFT (STaR / ReST-EM analysis) | Acceptance or filtering feedback | Generate, filter, and fit a likelihood objective | Task acceptance rates, support, and approximate EM | [21](../chapters/21-pretraining-distillation.md) |
| Best-of-N distillation (BOND) | Reward-model scores of several candidates | Bring the distribution of a single sample close to that of the best of $`N`$ | Uses only the ranking of rewards, not their gaps; a larger $`N`$ more easily selects responses that the reward model overrates | [21.2.3](../chapters/21-pretraining-distillation.md) |
| Sequence distillation / GKD | Teacher responses or distributions | Likelihood or distribution matching | Teacher/student prefixes and sampling-gradient conventions | [21](../chapters/21-pretraining-distillation.md) |
| Generative feedback and rubric rewards | Criteria, observed evidence and AI comparisons | Convert judged outcomes into scalar scores or preferences; itemized judgments can be averaged with weights or combined with a veto | Judge competence, aggregation and independent verification; aspects the rubric does not ask about may get worse | [12.7](../chapters/12-reward-and-kl.md), [17.3.5](../chapters/17-verifiable-rewards-and-search.md) |
| Kimi's KL-derived update | Group-centered rewards and a changing reference | Regress a log-policy ratio toward a relative reward target | Partition-function approximation and local surrogate | [16.7](../chapters/16-stable-reasoning-optimization.md) |
| Kimi K2.5's token-level update | Group-centered rewards | Clipped token ratio times the reward, minus the squared log ratio | Once a ratio leaves the interval, only the squared term remains and pulls it back, whatever the sign of the advantage | [16.7.2](../chapters/16-stable-reasoning-optimization.md) |
| Adjustable reasoning effort | Task reward and response length | A reward that depends on the effort level in the prompt: a token price, a target length, or a relative length | How to set the price or limit; in a group that fails entirely, a subtracted penalty favors shorter wrong answers | [16.8](../chapters/16-stable-reasoning-optimization.md) |
| PARL (representative case) | Task outcome and orchestration feedback | Freeze the subagents and update the orchestrator | Delegation incentives and critical-path costs | [19](../chapters/19-multiturn-agent-rl.md) |
| Multi-teacher on-policy distillation | Assigned expert distributions at student prefixes | Full-vocabulary local KL or sampled-token log-ratio feedback | Teacher assignment, state visitation, clipping and freshness | [21](../chapters/21-pretraining-distillation.md) |
| On-policy self-distillation | Information available only in training, such as reference solutions or error messages | Probabilities that the same model, given this information, assigns at student prefixes | The student cannot see the information and can learn only a policy averaged over it | [21.4.5](../chapters/21-pretraining-distillation.md) |
| Training on several domains | A separate reward for each domain | One domain after another, all domains mixed, or separate training followed by distillation | Whether the gradients of the domains conflict. Sequential training depends on the order, mixing on reward scales and sampling proportions, and distillation on how reliable the teachers are at student prefixes | [21.6](../chapters/21-pretraining-distillation.md) |
| Nash-MD (optional) | Win rates from paired comparisons | Take a geometric mixture of the current and reference policies as the opponent, and move gradually toward responses with high win rates | Comparison probabilities must be complementary; preferences need not be representable by scores | [Appendix F.3](dpo-variants.md) |

The sources of each method are given in the references of the corresponding chapter. Methods with the same feedback can still have different objectives and computational costs; compare them through the "Learning signal" and "Main assumptions or choices" columns.

### Reading priorities

The material in the table can be read in three groups.

- **Core**: widely used mechanisms and the background needed to understand them. These are policy gradients, reward models, KL regularization, GAE, and PPO in Chapters 11–13; DPO in Chapter 14; RLOO and GRPO in Chapter 15; verifiable rewards in Chapter 17; exploration and reward hacking in Chapter 18; multi-turn policy training in Chapter 19; importance sampling in Chapter 20; and multi-teacher on-policy distillation in Chapter 21. PPO, DPO, and GRPO have been used in multiple important model families. DeepSeek-V4, Kimi K3, and MiniMax M4 all use multi-teacher on-policy distillation; when reading about it, distinguish full-vocabulary KL from clipped sampled-token implementations.
- **Representative cases**: specific procedures disclosed for important models, best read after the core material. Examples are GSPO (later Qwen3), CISPO (MiniMax), Soft Adaptive Policy Optimization (Qwen3-VL), and Kimi's update in Chapter 16, and PARL and CompactionRL (GLM-5.2) in Chapter 19. DAPO's dynamic sampling and length penalty are also used in MiniMax-M1. Chapter 12 briefly describes Constitutional AI, deliberative alignment, and Gemma 3's reward-model lineage.
- **Optional**: comparisons and classical analyses that deepen understanding. They can be skipped on a first reading and are listed below.

| Optional material | What it teaches | Location |
|---|---|---|
| IPO; KTO/ORPO/SimPO | A finite-margin objective; the effect of changing labels, scores, and reference choices | [Appendix F](dpo-variants.md) |
| Cyclic preferences and Nash-MD | When no score can represent the preferences, how to look instead for a policy that does not lose to any opponent | [Appendix F.3](dpo-variants.md) |
| ReMax / REINFORCE++ | Alternative baselines or normalization | Chapter 15 |
| Process estimators, potential shaping, tree search | Credit, policy invariance, and inference-time computation | Chapter 17 |
| Majority-vote rewards and self-proposed problems | Where a signal comes from without reference answers, and when it pushes the policy the wrong way | [Appendix G](label-free-rewards.md) |
| V-trace | How truncated importance weights change the fixed point | Chapter 20 |
| RPT / Quiet-STaR / RLP | Predictive targets versus sampled actions and stopped-gradient rewards | [Appendix E](rl-pretraining-research.md) |

## B.2 How to read an implementation

Many details lie between a formula in a paper and its code. Checking the following items in order usually reveals what an implementation actually optimizes.

1. Write down the task and reward. Identify quantities that are only diagnostics.
2. Identify the actual behavior distribution, current policy, old snapshot, and regularization reference.
3. Mark learned action tokens, tool observations, EOS, padding, and truncation boundaries.
4. Write the return or advantage estimator, including every stop-gradient operation.
5. Expand ratios, clipping, KL terms, and denominators. State whether each statistic is per response, per task group, per microbatch, per worker, or global.
6. Separate the one-update mathematical objective from the data-refresh loop and the approximations introduced by distributed execution. Section 20.12 discusses how sampling and training share the machines and how stale the data become as a result.
7. Evaluate on independent tasks under an explicit compute budget, as described in Chapter 23.

For example, two implementations can use the same clipped token objective while one divides by the token count of each response and the other by that of the whole batch. Both are called GRPO, but their parameters may follow different average update directions. Chapter 16 gives a finite example of this effect; Chapter 20 explains how worker-level reductions can introduce it.

This appendix covers only discrete-token language-model training, so methods for other settings, such as DDPG, TD3, and SAC, are not listed. The same steps can be used to identify the objective, distributions, and estimator of a new method that this book does not cover.

[English contents](../README.md) · [Notation and terminology](notation-and-glossary.md)
