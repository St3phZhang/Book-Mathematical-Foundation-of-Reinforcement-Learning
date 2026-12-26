# 附录 C：来源指南

这个附录说明怎样区分论文的结论与本教材自己的推导，并列出每个主题最值得先读的文献。每章的完整文献列在章末，编号各章从头排起。

## C.1 怎样区分论文结论与教材推导

正文里的内容大致分四类，看写法就能认出来。

**论文给出的定义和算法。** 讲到时会引用原始论文。要注意，同一个名字在不同论文、不同代码库里写法可能不一样。比如 GRPO，分母怎么取、怎样裁剪、KL 项怎么加，就有好几个版本。这时正文会写明讲的是哪一种。对照代码时请以公式为准，不要只看名字。

**论文报告的实验结果。** 正文会写明是哪项研究做出来的。换了模型、任务、奖励或算力预算，要重新检验。模型的性能数字都来自原论文或官方报告，本教材没有重做。

**某个模型用过什么方法。** 依据是它的技术报告或官方文章。有的报告只说用了“强化学习”，没有写明是哪种优化算法，正文也就只说到这里。

**本教材的推导和算例。** 买笔的应用题和它的三条候选回答、用 `fastio` 库读文件的工具任务，其中的概率和奖励，还有大多数手算题，都是本教材自己设计的。算例旁边如果标了引用，引的是所用的方法，数字则是我们自己取的。

## C.2 各章主要来源

下表列出每章最值得先读的原始文献。

| 章节 | 主题 | 主要来源 |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#参考文献) | 训练阶段、REINFORCE | 训练流程看 Llama 3、InstructGPT 和 DeepSeek-R1 的报告，REINFORCE 看 Williams 的原始论文。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | 成对偏好与 KL 正则 | 数学基础是 Bradley–Terry 模型和正则化 MDP 理论；奖励过度优化有专门的研究。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | AI 反馈与 rubric | 想知道各家的反馈从哪里来，可以读 InstructGPT、Constitutional AI、deliberative alignment、Gemini 2.5 和 Gemma 3。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | 安全与诚实（12.9） | 安全约束看 Safe RLHF，逐条打分看 GPT-5 所用的 safe-completions；弃答看 TruthRL、Kalai 等人的分析和 Wu 等人的校准训练；谄媚看 Shapira 等人的论文，以及 OpenAI 对 GPT-4o 那次更新的说明。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | 奖励可靠性与不同人的偏好（12.10、12.11） | 多个奖励模型看 Coste 等人和 WARM，长度偏差看 Singhal 等人和 ODIN，不同人的取舍看 Rewarded soups 和 P-RLHF。 |
| [13](../chapters/13-ppo-rlhf.md#参考文献) | GAE、信赖域、PPO 与 RLHF、长回答的价值模型 | 先读 GAE、TRPO、PPO 的原始论文和 InstructGPT。价值模型为什么在长推理中不好用、有什么对策，看 VC-PPO、VAPO 和 VinePPO；做了上下文压缩之后为什么又需要它，看 CompactionRL。 |
| [14](../chapters/14-direct-preference-optimization.md#参考文献) | DPO，以及一轮轮地采集偏好数据 | 主要是 DPO 原始论文；筛选数据、屏蔽格式 token，以及额外加一项 chosen 的似然，这些做法出自 Llama 3 报告。 |
| [15](../chapters/15-reinforce-rloo-grpo.md#参考文献) | 基线、留一估计、组内标准化、多个奖励、依赖同组回答的奖励 | 基线的来历看策略梯度的早期论文，实际用法看 DeepSeekMath、DeepSeek-R1、Qwen2.5、Qwen3 和 Command A 的报告。多个奖励分别归一化，看 GDPO；奖励取决于同组其他回答时，更新的期望是什么，看 Gao 等人。ReMax 与 REINFORCE++ 供选读比较。 |
| [16](../chapters/16-stable-reasoning-optimization.md#参考文献) | 归一化、裁剪、长回答的更新、可调推理强度 | 各种更新规则看 Qwen 的 GSPO 与 SAPO、MiniMax 的 CISPO、DAPO，以及 Kimi k1.5、K2 和 K2.5 的技术报告，其中逐 token 的更新出自 K2.5。归一化带来的偏差看 Dr. GRPO。可调推理强度看 L1 与 e1 的论文，以及 gpt-oss、Qwen3 和 DeepSeek-V4 的报告。 |
| [17](../chapters/17-verifiable-rewards-and-search.md#参考文献) | 验证器、过程监督、rubric、搜索 | 按规则给奖励，看 DeepSeek-R1 和 Qwen3；让模型来验证，看 DeepSeekMath-V2 和 DeepSeek-V4。rubric 奖励看 Rubrics as Rewards 和 Kimi K3，模型怎样钻 rubric 的空子看 Mahmoud 等人的实验，把测试结果与 rubric 分数相乘的做法出自 MiMo-V2.6。形式证明的奖励看 DeepSeek-Prover-V2，隐式过程奖励看 PRIME。选读部分依据 Let's Verify Step by Step、Math-Shepherd、奖励塑形理论和 AlphaGo Zero；题目带图像的情形看 Qwen3-VL。 |
| [18](../chapters/18-exploration-entropy-and-reward-hacking.md#参考文献) | 探索与课程学习、熵、reward hacking | 怎样挑题、造题，看 Qwen3、Seed1.5-Thinking 和 DeepSeek-V3.2；熵为什么下降、怎样应对，看 Cui 等人的论文和 ProRL。reward hacking 与监控主要依据 OpenAI 和 Anthropic 的实验报告，包括 OpenAI 对“误给思维链打了分”一事的复查，以及 Anthropic 关于 inoculation prompting 的论文和 2026 年 12 月的更新。运行时过滤命令的做法出自 Nemotron 3 Ultra。 |
| [19](../chapters/19-multiturn-agent-rl.md#参考文献) | 理论基础与逐步信用分配 | POMDP 和半 Markov 决策过程的经典论文；逐步信用分配看 GiGPO、PBSD 和 Composer 2.5，树状采样看 TreePO，按轮学习价值看 ArCHer。 |
| [19](../chapters/19-multiturn-agent-rl.md#参考文献) | 自博弈、上下文压缩、外部记忆与并行思考 | 自博弈看 SPIRAL，历史对手看 OpenAI Five；上下文压缩看 CompactionRL，外部记忆看 MemAgent，并行思考看 Parallel-R1。 |
| [19](../chapters/19-multiturn-agent-rl.md#参考文献) | 真实任务与环境 | 训练实例看 Kimi K2、Kimi K2.5 和 MiniMax 的报告；软件工程看 SWE-Gym 与 SWE-RL，搜索看 Search-R1，图形界面看 UI-TARS-2，客服看评测基准 τ-bench。 |
| [19](../chapters/19-multiturn-agent-rl.md#参考文献) | 提示注入与指令层级 | 对抗训练看 OpenAI 关于 Atlas 的文章，指令层级看 IH-Challenge，攻防自博弈看 Liu 等人的论文。 |
| [20](../chapters/20-offpolicy-and-systems.md#参考文献) | off-policy 修正、专家轨迹与回放 | V-trace 看 IMPALA 论文；混入专家轨迹看 LUFFY，回放旧的成功轨迹看 RLEP。 |
| [20](../chapters/20-offpolicy-and-systems.md#参考文献) | 异步采集与训推不一致 | partial rollout、队列和概率记录看 Kimi K3 与 MiniMax Forge 的报告，中断后怎样接着写看 DeepSeek-V4；训推不一致的来源看 Qi 等人关于 FP16 的论文，MoE 路由回放看 Qwen 团队的稳定性分析和 R3 论文。 |
| [20](../chapters/20-offpolicy-and-systems.md#参考文献) | 投机解码、机器分配与低秩更新 | 投机解码看 Leviathan 等人的原始论文和 SPEC-RL；机器分配看 HybridFlow（verl）、OpenRLHF、AReaL、slime 和 PipelineRL 的论文或仓库，以及 GLM-5 和 Kimi K3 的报告；低秩更新看 Schulman 等人的 LoRA Without Regret。 |
| [21](../chapters/21-pretraining-distillation.md#参考文献) | 筛选与蒸馏 | 基础是经典 KD 和 GKD 论文；整合专家模型看 DeepSeek-V4、Kimi K3 和 MiniMax M4，自蒸馏看 OPSD、SDPO 和 RLSD；best-of-N 的分布与 KL 上界看 Beirami 等人，把它蒸馏进模型看 BOND；测试时对一道难题做 RL 看 TTT-Discover。 |
| [21](../chapters/21-pretraining-distillation.md#参考文献) | 训练流程与多个领域的次序 | 完整流程以 DeepSeek-R1 为例；多个领域的次序看 Nemotron-Cascade、MiniMax-M2、GLM-5 和 Nemotron 3 Ultra 的报告。 |
| [21](../chapters/21-pretraining-distillation.md#参考文献) | RL 对模型的改变 | 锐化还是发现，看 Yue 等人、ProRL 和 Yuan 等人；RL 与 SFT 的比较看 Chu 等人和 RL's Razor；随机奖励与题目泄漏看 Shao 等人和 Wu 等人。 |
| [21](../chapters/21-pretraining-distillation.md#参考文献) | 上线后的继续学习 | 真实反馈看 Cursor 关于 Composer 的文章；模拟用户与模拟攻击者的实验看 OpenClaw-RL 和 CLaaS。 |
| [22](../chapters/22-finite-experiments.md#参考文献) | 有限策略实验、怎样检验梯度估计 | 要检验的公式出自 DPO、GAE 和 IMPALA 的原始论文，代码见随附脚本。 |
| [23](../chapters/23-evaluation.md#参考文献) | 评估指标、预算、选择偏差、对照实验、scaling law、收敛 | pass@k 与 pass^k 的原始论文、对测试时计算和模型选择偏差的分析、InstructGPT 的评估方法、用大模型当裁判的研究、RewardBench 2，以及 Anthropic 对 reward hacking 的研究。第 23.2.4 节的随机奖励与新题对照，看 Shao 等人和 Wu 等人；学习曲线怎样拟合、怎样外推，看 ScaleRL；策略梯度能否收敛到最优，看 Mei 等人的两篇论文。 |
| [附录 E](rl-pretraining-research.md) | 从普通文本构造 RL 目标 | RPT、Quiet-STaR 和 RLP 三篇原始论文。 |
| [附录 F](dpo-variants.md) | DPO 之外的偏好目标 | IPO、KTO、ORPO 和 SimPO 的原始论文；偏好循环与 Nash-MD 看 Munos 等人的 *Nash Learning from Human Feedback*。 |
| [附录 G](label-free-rewards.md) | 没有标准答案时的学习信号 | TTRL 和 Absolute Zero 两篇原始论文。 |

## C.3 版本约定

**论文版本。** arXiv 编号带有 `v2` 之类的后缀时，正文说的第几节、第几式就按这个版本算，别的版本编号可能不同。论文正式发表过的，文献条目会同时给出会议页面或 DOI。发表年份和预印本日期常常对不上，这时两个都写。

**代码版本。** 掩码、分母的统计范围、停止梯度这类细节，有时要看代码才清楚。文献条目写了提交编号的，请看那次提交；只给了仓库首页的，现在的代码可能已经改过。

**官方文章。** 采样、奖励和调度的工程细节，常常只有厂商的官方文章提到，没有对应的论文。文献条目会注明文章日期；文中的性能数字都是厂商自己报的。

**原书版本。** 本教材对照的是原书仓库里的这次提交：[`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。正文提到原书第几章，都按这个版本算。用得最多的是第 2 章的 Bellman 方程、第 9 章的策略梯度，以及第 10 章的 actor-critic 与基线不变性。

[中文目录](../README.md) · [验证与复现](validation-and-reproducibility.md)
