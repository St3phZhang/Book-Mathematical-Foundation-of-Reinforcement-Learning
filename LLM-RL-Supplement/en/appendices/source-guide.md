# Appendix C: Source guide

This appendix explains how to tell reported results from the derivations of this supplement, and lists the works to read first on each topic. Each chapter has its full bibliography at the end, with numbering that restarts in every chapter.

## C.1 Telling reported results from textbook derivations

The text contains roughly four kinds of material, and the wording shows which is which.

**Definitions and algorithms from papers.** The text cites the original paper. One name can be written differently across papers and code bases: GRPO, for example, exists with several choices of denominator, clipping, and KL term. In such cases the text states which form it teaches. When comparing with code, go by the formula rather than the name.

**Experimental results reported by papers.** The text says which study obtained them. With another model, task, reward, or compute budget, they need to be tested again. Performance figures for models come from the original papers or official reports and were not reproduced here.

**Which methods a model used.** The evidence is that model's technical report or an official article. Some reports say only that "reinforcement learning" was used, without naming the optimizer; the text then says no more than that.

**Derivations and examples of this supplement.** The word problem about pens with its three candidate responses, the tool task of reading a file with the library `fastio`, the probabilities and rewards in both, and most hand calculations were designed for this supplement. A citation beside such an example refers to the method being used; the numbers are our own.

## C.2 Main sources by chapter

The table lists the original works most worth reading first for each chapter.

| Chapter | Topics | Main sources |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#references) | Training stages; REINFORCE | The training pipelines of Llama 3, InstructGPT, and DeepSeek-R1; Williams's original REINFORCE paper. |
| [12](../chapters/12-reward-and-kl.md#references) | Pairwise preferences and KL regularization | The Bradley–Terry model and regularized MDP theory supply the mathematics; reward overoptimization has its own studies. |
| [12](../chapters/12-reward-and-kl.md#references) | AI feedback and rubrics | For feedback used in practice, see InstructGPT, Constitutional AI, deliberative alignment, Gemini 2.5, and Gemma 3. |
| [12](../chapters/12-reward-and-kl.md#references) | Safety and honesty (12.9) | Safe RLHF on the safety constraint, and safe-completions, used in GPT-5, on scoring each response; TruthRL, the analysis of Kalai et al., and the calibration training of Wu et al. on abstention; Shapira et al. and OpenAI's account of a GPT-4o update on sycophancy. |
| [12](../chapters/12-reward-and-kl.md#references) | Reward reliability and preferences of different people (12.10, 12.11) | Coste et al. and WARM on several reward models, Singhal et al. and ODIN on length bias, and Rewarded soups and P-RLHF on people who want different trade-offs. |
| [13](../chapters/13-ppo-rlhf.md#references) | GAE, trust regions, PPO, RLHF, and value models for long responses | The original GAE, TRPO, and PPO papers, together with InstructGPT. VC-PPO, VAPO, and VinePPO study why value models struggle with long reasoning and what to do about it; CompactionRL explains why a value model becomes useful again under context compaction. |
| [14](../chapters/14-direct-preference-optimization.md#references) | DPO and iterative preference collection | The original DPO paper; the filtering, formatting masks, and preferred-response likelihood term in the Llama 3 report. |
| [15](../chapters/15-reinforce-rloo-grpo.md#references) | Baselines, leave-one-out estimation, group standardization, several rewards, rewards that depend on the group | Early papers on policy gradients and baselines; the DeepSeekMath, DeepSeek-R1, Qwen2.5, Qwen3, and Command A reports. GDPO normalizes several rewards separately, and Gao et al. derive the expected update when rewards depend on the group. ReMax and REINFORCE++ serve as optional comparisons. |
| [16](../chapters/16-stable-reasoning-optimization.md#references) | Normalization, clipping, updates for long responses, and adjustable reasoning effort | GSPO and SAPO from Qwen, CISPO from MiniMax, DAPO, and the Kimi k1.5, K2, and K2.5 reports, the last of which gives a token-level update; Dr. GRPO analyzes normalization bias. For adjustable reasoning effort, see the L1 and e1 papers and the gpt-oss, Qwen3, and DeepSeek-V4 reports. |
| [17](../chapters/17-verifiable-rewards-and-search.md#references) | Verifiers, process supervision, rubrics, search | Rule-based rewards: DeepSeek-R1 and Qwen3. Generative verification: DeepSeekMath-V2 and DeepSeek-V4. Rubric rewards: Rubrics as Rewards and Kimi K3, with the experiments of Mahmoud et al. on how rubrics are exploited, and MiMo-V2.6 for multiplying test results by rubric scores. Rewards from formal proofs: DeepSeek-Prover-V2. Implicit process rewards: PRIME. The optional parts rely on Let's Verify Step by Step, Math-Shepherd, reward-shaping theory, and AlphaGo Zero, and on Qwen3-VL for problems with images. |
| [18](../chapters/18-exploration-entropy-and-reward-hacking.md#references) | Exploration and curricula, entropy, reward hacking | Task selection and construction: Qwen3, Seed1.5-Thinking, and DeepSeek-V3.2. How entropy changes and what to do about it: Cui et al. and ProRL. Reward hacking and monitoring: experimental reports from OpenAI and Anthropic, including OpenAI's review of chains of thought that were graded by accident, and Anthropic's paper on inoculation prompting with its update of December 2026. Command filtering at run time: Nemotron 3 Ultra. |
| [19](../chapters/19-multiturn-agent-rl.md#references) | Foundations and step-level credit | Foundational papers on POMDPs and semi-Markov decision processes; GiGPO, PBSD, and Composer 2.5 on step-level credit, TreePO on tree-structured sampling, and ArCHer on turn-level value learning. |
| [19](../chapters/19-multiturn-agent-rl.md#references) | Self-play, context compaction, external memory, and parallel thinking | SPIRAL on self-play and OpenAI Five on past opponents; CompactionRL on context compaction, MemAgent on external memory, and Parallel-R1 on parallel thinking. |
| [19](../chapters/19-multiturn-agent-rl.md#references) | Real tasks and environments | The Kimi K2, Kimi K2.5, and MiniMax reports for training; SWE-Gym and SWE-RL for software engineering, Search-R1 for search, UI-TARS-2 for graphical interfaces, and the benchmark τ-bench for customer service. |
| [19](../chapters/19-multiturn-agent-rl.md#references) | Prompt injection and instruction hierarchy | OpenAI's article on Atlas for adversarial training, IH-Challenge for the instruction hierarchy, and Liu et al. for self-play between attacker and defender. |
| [20](../chapters/20-offpolicy-and-systems.md#references) | Off-policy correction, expert trajectories, and replay | The IMPALA paper for V-trace, LUFFY for mixing in expert trajectories, and RLEP for replaying old successful ones. |
| [20](../chapters/20-offpolicy-and-systems.md#references) | Asynchronous collection and training–inference mismatch | The Kimi K3 and MiniMax Forge reports for partial rollouts, queues, and recorded probabilities, and DeepSeek-V4 for resuming interrupted generation; Qi et al. on FP16 for the sources of mismatch; the Qwen team's stability analysis and the R3 paper for MoE routing replay. |
| [20](../chapters/20-offpolicy-and-systems.md#references) | Speculative decoding, layout of machines, and low-rank updates | Leviathan et al. and SPEC-RL for speculative decoding; the papers or repositories of HybridFlow (verl), OpenRLHF, AReaL, slime, and PipelineRL, with the GLM-5 and Kimi K3 reports, for layouts; LoRA Without Regret by Schulman et al. for low-rank updates. |
| [21](../chapters/21-pretraining-distillation.md#references) | Filtering and distillation | The classical KD and GKD papers supply the foundations; DeepSeek-V4, Kimi K3, and MiniMax M4 combine specialist models, and OPSD, SDPO, and RLSD study self-distillation; Beirami et al. give the best-of-N distribution and its KL bound, and BOND distills it into a model; TTT-Discover applies RL to a single hard problem at test time. |
| [21](../chapters/21-pretraining-distillation.md#references) | Training pipelines and the order of domains | DeepSeek-R1 is the full pipeline example; the Nemotron-Cascade, MiniMax-M2, GLM-5, and Nemotron 3 Ultra reports discuss the order of domains. |
| [21](../chapters/21-pretraining-distillation.md#references) | What RL changes in a model | Yue et al., ProRL, and Yuan et al. on sharpening versus discovery; Chu et al. and RL's Razor on RL versus SFT; Shao et al. and Wu et al. on random rewards and leaked problems. |
| [21](../chapters/21-pretraining-distillation.md#references) | Learning after deployment | Cursor's article on Composer for real feedback; OpenClaw-RL and CLaaS for experiments with simulated users and a simulated attacker. |
| [22](../chapters/22-finite-experiments.md#references) | Finite-policy experiments, checking estimators | The original DPO, GAE, and IMPALA papers supply the formulas being tested; the code is in the accompanying script. |
| [23](../chapters/23-evaluation.md#references) | Evaluation metrics, budgets, selection bias, control experiments, scaling, convergence | The original pass@k and pass^k papers, analyses of test-time compute and model-selection bias, InstructGPT's evaluation methods, LLM-judge research, RewardBench 2, and Anthropic's reward-hacking studies; Shao et al. and Wu et al. for the random-reward and new-problem controls in Section 23.2.4; ScaleRL for fitting and extrapolating learning curves; two papers by Mei et al. on whether policy gradient converges to the optimum. |
| [Appendix E](rl-pretraining-research.md) | RL objectives derived from ordinary text | The original RPT, Quiet-STaR, and RLP papers. |
| [Appendix F](dpo-variants.md) | Other preference objectives | The original IPO, KTO, ORPO, and SimPO papers; *Nash Learning from Human Feedback* by Munos et al. for cyclic preferences and Nash-MD. |
| [Appendix G](label-free-rewards.md) | Learning signals without reference answers | The original TTRL and Absolute Zero papers. |

## C.3 Version conventions

**Paper versions.** When an arXiv identifier carries a suffix such as `v2`, the section and equation numbers cited in the text refer to that version; other versions may differ. If a paper has been formally published, the entry also gives the proceedings page or DOI. Publication years often differ from preprint dates, and entries then give both.

**Code versions.** Details such as masks, denominator scope, and stopped gradients are sometimes clear only from code. If an entry gives a commit, read that commit; if it links only to a repository's front page, the current code may have changed.

**Official articles.** Engineering details of sampling, rewards, and scheduling often appear only in a vendor's official article, with no corresponding paper. The entry gives the article's date, and the performance figures in it are the vendor's own reported results.

**The original book.** This supplement was compared with commit [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3) of the original book's repository, and references to the book's chapters follow that version. The parts used most often are the Bellman equations in Chapter 2, policy gradients in Chapter 9, and actor-critic methods and baseline invariance in Chapter 10.

[English contents](../README.md) · [Validation and reproducibility](validation-and-reproducibility.md)
