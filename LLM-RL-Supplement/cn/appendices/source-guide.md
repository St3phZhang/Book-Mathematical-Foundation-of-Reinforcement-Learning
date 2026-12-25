# 附录 C：来源指南

读到一个公式或一个结论时，怎样知道它出自论文，还是本教材自己推导的？想深入某个主题时，又该先读哪篇原始文献？本附录回答这两个问题。每章的完整文献表在该章末尾，编号按章重新开始。

## C.1 怎样区分论文结论与教材推导

正文里的内容大致有四类，从写法上就能分辨。

**论文给出的定义和算法。** 正文会引用原始论文。同一个名称在不同论文和代码库里可能有不同写法，例如 GRPO 的分母、裁剪和 KL 项就有多个版本。遇到这种情况，正文会写明讲的是哪一种。对照代码时，请以公式为准，不要只看名称。

**论文报告的实验结果。** 正文会写明是哪项研究得到的。这类结果只在当时的模型、任务、奖励和计算预算下得到，换一个设置就需要重新检验。

**某个模型用过什么方法。** 依据是该模型的技术报告或官方文章。有些报告只说用了“强化学习”，没有写明优化器，正文也只说到这一步。

**本教材的推导和算例。** 四格网格、三条候选回答的概率和奖励，以及大多数手算题，都是为讲解而自拟的，推导需要的假设写在推导开头。它们旁边如果有引用，引用的是所用的方法，具体数字是本教材自己取的。

同一小节里常常混有几类内容。以第 12 章为例：成对比较模型和正则化 MDP 的理论来自论文，三条回答上的最优策略，则是把这些理论用到网格算例以后算出来的。

## C.2 各章主要来源

下表列出每章最值得先读的原始文献。“教材自拟”指本教材自己设计的内容，在论文里查不到。

| 章节 | 主题 | 主要来源 |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#参考文献) | 训练阶段、REINFORCE | Llama 3、InstructGPT 和 DeepSeek-R1 的训练流程；Williams 的 REINFORCE 原始论文。概率树和最大似然反例为教材自拟。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | 成对偏好、KL 正则、AI 反馈与 rubric（评分准则）、奖励可靠性、安全与诚实、不同人的偏好 | Bradley–Terry 模型和正则化 MDP 理论是数学基础。反馈在实践中从哪里来，见 InstructGPT、Constitutional AI、deliberative alignment、Gemini 2.5 和 Gemma 3；此外还有对奖励过度优化和评判偏差的研究。第 12.9 节的安全约束见 Safe RLHF，对每条回答分别打分的做法见 GPT-5 所用的 safe-completions；弃答见 TruthRL、Kalai 等人的分析和 Wu 等人的校准训练；谄媚见 Shapira 等人的论文和 OpenAI 对 GPT-4o 更新的说明；用多个奖励模型减小误差见 Coste 等人和 WARM，长度偏差见 Singhal 等人和 ODIN；不同人怎样取舍，见 Rewarded soups 和 P-RLHF。 |
| [13](../chapters/13-ppo-rlhf.md#参考文献) | GAE、信赖域、PPO 与 RLHF、长回答的价值模型 | GAE、TRPO 和 PPO 的原始论文，以及 InstructGPT；价值模型在长推理中的困难与对策见 VC-PPO、VAPO 和 VinePPO；上下文压缩之后为什么重新用起价值模型，见 CompactionRL。 |
| [14](../chapters/14-direct-preference-optimization.md#参考文献) | DPO 与一轮轮采集偏好数据 | DPO 原始论文；Llama 3 报告中的筛选、格式掩码，以及 chosen 回答的似然项。 |
| [15](../chapters/15-reinforce-rloo-grpo.md#参考文献) | 基线、留一估计、组内标准化、多个奖励、依赖同组回答的奖励 | 策略梯度与基线的早期论文；DeepSeekMath、DeepSeek-R1、Qwen2.5、Qwen3 和 Command A 报告。多个奖励分别归一化见 GDPO；奖励依赖同组回答时，更新的期望是什么，见 Gao 等人。ReMax 与 REINFORCE++ 用于选读比较。 |
| [16](../chapters/16-stable-reasoning-optimization.md#参考文献) | 归一化、裁剪、长回答的更新、可调推理强度 | Qwen 的 GSPO 与 SAPO、MiniMax 的 CISPO、DAPO，以及 Kimi k1.5、K2 和 K2.5 的技术报告，其中 K2.5 给出逐 token 的更新；归一化偏差的分析见 Dr. GRPO；可调推理强度见 L1 与 e1 的论文，以及 gpt-oss、Qwen3 和 DeepSeek-V4 的报告。 |
| [17](../chapters/17-verifiable-rewards-and-search.md#参考文献) | 验证器、过程监督、rubric、搜索 | 规则奖励见 DeepSeek-R1 和 Qwen3，生成式验证见 DeepSeekMath-V2 和 DeepSeek-V4。rubric 奖励见 Rubrics as Rewards 和 Kimi K3，专钻 rubric 空子的现象见 Mahmoud 等人的实验；测试结果与 rubric 分数相乘的做法见 MiMo-V2.6。形式证明的奖励见 DeepSeek-Prover-V2，隐式过程奖励见 PRIME。选读部分依据 Let's Verify Step by Step、Math-Shepherd、奖励塑形理论和 AlphaGo Zero；题目带图像的情形见 Qwen3-VL。 |
| [18](../chapters/18-exploration-entropy-and-reward-hacking.md#参考文献) | 探索与课程学习、熵、reward hacking（奖励作弊） | 任务选择与构造见 Qwen3、Seed1.5-Thinking 和 DeepSeek-V3.2；熵的变化规律与对策见 Cui 等人的论文和 ProRL；reward hacking 与监控见 OpenAI 和 Anthropic 的实验报告，其中包括 OpenAI 对思维链误评分的复查，以及 Anthropic 关于 inoculation prompting（接种提示）的论文和 2026 年 12 月的更新；运行时过滤命令的做法见 Nemotron 3 Ultra。 |
| [19](../chapters/19-multiturn-agent-rl.md#参考文献) | 部分可观测、一个动作跨多个时间步、工具智能体、逐步信用分配、自博弈、上下文压缩与外部记忆、并行思考、提示注入 | POMDP 与半 Markov 决策过程的基础论文；Kimi K2、Kimi K2.5 和 MiniMax 的环境与训练报告。逐步信用分配见 GiGPO、PBSD 和 Composer 2.5，树状采样见 TreePO，按轮学习价值见 ArCHer；自博弈见 SPIRAL，历史对手的用法见 OpenAI Five；上下文压缩见 CompactionRL，外部记忆见 MemAgent，并行思考见 Parallel-R1；软件工程、搜索、图形界面和客服任务分别见 SWE-Gym 与 SWE-RL、Search-R1、UI-TARS-2 和 τ-bench；提示注入的对抗训练见 OpenAI 关于 Atlas 的文章，指令层级见 IH-Challenge，攻防自博弈见 Liu 等人的论文。查询成本和关键路径算例为教材自拟。 |
| [20](../chapters/20-offpolicy-and-systems.md#参考文献) | V-trace、采样变换、专家轨迹与回放、异步采集、MoE 路由、推测解码、训练系统怎样分配机器 | V-trace 见 IMPALA 论文；混入专家轨迹见 LUFFY，回放旧的成功轨迹见 RLEP；partial rollout、队列和概率记录见 Kimi K3 与 MiniMax Forge 报告；生成中断后怎样接着写见 DeepSeek-V4，训练与推理的数值差异见 Qi 等人关于 FP16 的论文；MoE 路由重放见 Qwen 团队的稳定性分析和 R3 论文；推测解码见 Leviathan 等人的原始论文和 SPEC-RL。第 20.12 节比较几种机器分配方式，依据 HybridFlow（verl）、OpenRLHF、AReaL、slime 和 PipelineRL 的论文或仓库，以及 GLM-5 和 Kimi K3 的报告；低秩更新见 Schulman 等人的 LoRA Without Regret。 |
| [21](../chapters/21-pretraining-distillation.md#参考文献) | 筛选训练、蒸馏、各阶段怎样衔接、RL 对模型的改变、上线后的继续学习 | 完整流程以 DeepSeek-R1 为例；用 on-policy 蒸馏整合专家模型见 DeepSeek-V4、Kimi K3 和 MiniMax M4；自蒸馏见 OPSD、SDPO 和 RLSD 的论文。蒸馏的基础是经典 KD 和 GKD 论文；best-of-N 的分布与 KL 上界见 Beirami 等人，把它蒸馏进模型见 BOND。对一道难题在测试时做 RL，见 TTT-Discover。多个领域的训练次序见 Nemotron-Cascade、MiniMax-M2、GLM-5 和 Nemotron 3 Ultra 的报告。RL 是锐化还是发现，这一争论见 Yue 等人、ProRL 和 Yuan 等人的论文，RL 与 SFT 的比较见 Chu 等人和 RL's Razor，随机奖励与题目泄漏见 Shao 等人和 Wu 等人。上线后用真实反馈训练见 Cursor 关于 Composer 的文章，模拟用户与模拟攻击者的实验见 OpenClaw-RL 和 CLaaS。 |
| [22](../chapters/22-finite-experiments.md#参考文献) | 有限策略实验、检验估计量 | DPO、GAE 和 IMPALA 的原始论文给出要检验的公式；实验和数值为教材自拟，代码见随附脚本。 |
| [23](../chapters/23-evaluation.md#参考文献) | 评估指标、预算、选择偏差、对照实验、scaling law、收敛 | pass@k 原始论文、测试时计算与模型选择偏差的分析、InstructGPT 的评估方法、大模型评判研究、RewardBench 2 和 Anthropic 对 reward hacking 的研究；第 23.2.4 节的随机奖励与新题对照见 Shao 等人和 Wu 等人；学习曲线的拟合与外推见 ScaleRL；策略梯度能否收敛到最优，见 Mei 等人的两篇论文。评估算例为教材自拟。 |
| [附录 E](rl-pretraining-research.md) | 从普通文本构造 RL 目标 | RPT、Quiet-STaR 和 RLP 的原始论文。 |
| [附录 F](dpo-variants.md) | DPO 之外的偏好目标 | IPO、KTO、ORPO 和 SimPO 的原始论文；偏好循环与 Nash-MD 见 Munos 等人的 *Nash Learning from Human Feedback*。 |
| [附录 G](label-free-rewards.md) | 没有标准答案时的学习信号 | TTRL 和 Absolute Zero 的原始论文。 |

## C.3 版本约定

**论文版本。** arXiv 编号带有 `v2` 之类的后缀时，正文引用的节号和公式号以该版本为准，其他版本的编号可能不同。论文有正式发表版时，文献条目会同时给出会议页面或 DOI。发表年份与预印本日期不同也很常见，条目中会分别写明。

**代码版本。** 掩码、分母的统计范围、停止梯度这类细节，有时要看代码才清楚。文献条目给出提交编号的，请看那次提交；只给出仓库首页的，当前代码可能已经改过。

**官方文章。** 采样、奖励和调度的工程细节，常常只写在厂商的官方文章里，没有对应的论文。文献条目会注明文章日期，其中的性能数字是厂商自己报告的结果。

**原书版本。** 本教材对照的是原书仓库的提交 [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。正文提到原书章节时，都以这个版本为准。最常用到的是第 2 章的 Bellman 方程、第 9 章的策略梯度，以及第 10 章的 actor-critic 与基线不变性。

[中文目录](../README.md) · [验证与复现](validation-and-reproducibility.md)
