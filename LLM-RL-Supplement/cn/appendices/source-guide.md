# 附录 C：来源与证据的适用范围

各章末尾的编号文献表是该章引用的正式依据，编号在每章重新开始。本附录说明如何阅读这些文献，以及主要学习目标的一手证据在哪里。

## C.1 四类表述

**论文中的定义或算法。** 引用应指向原始工作及所用版本。不同实现有差异时，正文会说明本书讲授的形式。例如，标为 GRPO 的一个公式，不被默认视为所有后续同名训练库的共同实现。

**论文报告的实验发现。** 正文将发现归于对应研究，并保留其适用范围。针对特定模型、任务、奖励函数和计算预算得到的结果，不能确立某个优化器普遍更优。奖励模型的评估准确率，也不能保证策略优化后其误差保持不变。

**模型采用情况。** 来源必须指明模型或版本，以及实际使用的方法或组件。某篇论文存在、某方法在一个基础模型上做过评估，或训练框架支持某个优化器，都不能证明已发布模型采用过它。仅披露“RL”仍未说明具体优化器。同一厂商的多个代际也不能算作跨公司的独立采用。

**教学推导或算例。** 本教材的四格网格、有限候选分布和许多计算，都是为解释数学而构造的，不属于所引论文报告的实验。推导会说明自己的假设；引用论文为基础方法提供依据，并不为算例中的每个数值背书。

同一小节可以同时包含这些表述。例如，第 12 章引用原始成对比较模型与正则化 MDP 理论，随后推导有限支持集上的最优解，并计算本教材构造的三回答算例。

## C.2 各章证据

| 章节 | 需要一手证据的内容 | 主要来源及用途 |
|---|---|---|
| [11](../chapters/11-language-model-as-policy.md#参考文献) | 训练阶段；得分函数估计器 | Llama 3、InstructGPT 和 DeepSeek-R1 记录具体训练流程；Williams 提供原始 REINFORCE 基础。概率树和最大似然反例是教材构造。 |
| [12](../chapters/12-reward-and-kl.md#参考文献) | 成对偏好、KL 正则、AI 与评分规则反馈、奖励可靠性 | Bradley–Terry 与正则化 MDP 理论提供基础。InstructGPT、Constitutional AI、deliberative alignment、Gemini 2.5 和 Gemma 3 记录实际反馈或训练组合。原始研究说明奖励过度优化和评估器偏差。 |
| [13](../chapters/13-ppo-rlhf.md#参考文献) | GAE、信赖域、PPO 裁剪及 RLHF 组件 | GAE、TRPO、PPO 原始论文及 InstructGPT。正文区分信赖域理论结论与实际裁剪。 |
| [14](../chapters/14-direct-preference-optimization.md#参考文献) | 直接偏好目标与在线采集 | DPO 和 Llama 3 报告提供主目标及真实迭代配方，后者包含偏好回答似然与格式掩码。相近损失变体只作有限比较。 |
| [15](../chapters/15-reinforce-rloo-grpo.md#参考文献) | 基线不变性、留一估计和组标准化 | 策略梯度与基线的基础工作；DeepSeekMath/R1、Qwen2.5/Qwen3 和 Command A 支持实际采用的组方法及留一机制。ReMax、REINFORCE++ 属选读比较。 |
| [16](../chapters/16-stable-reasoning-optimization.md#参考文献) | 近期优化变体的精确定义 | Qwen 的 GSPO/SAPO 报告、MiniMax-M1/CISPO 及后续 MiniMax 披露、Seed 和 Kimi 提供代表性配方；归一化分析区分机制影响与同名算法的实际采用。 |
| [17](../chapters/17-verifiable-rewards-and-exploration.md#参考文献) | 可验证和生成式反馈、任务供给与课程、验证局限；选读的过程反馈和搜索分析 | Qwen3、Seed1.5-Thinking 和 DeepSeek-V3.2 记录任务选择或构建；DeepSeekMath-V2 和 V4 支持生成式验证。Let's Verify Step by Step、Math-Shepherd、塑形理论和 AlphaGo Zero 支持选读分析；pass@k 与奖励过度优化研究支持评估边界。 |
| [18](../chapters/18-multiturn-agent-rl.md#参考文献) | 部分可观测、时间抽象与工具智能体训练 | POMDP 和半马尔可夫基础；Kimi K2/K2.5 与 MiniMax 环境报告支持实际智能体训练。查询成本和关键路径算例是教材构造。 |
| [19](../chapters/19-offpolicy-and-systems.md#参考文献) | V-trace、采样变换与异步采集 | Kimi K3、MiniMax Forge 支持 partial rollout、队列和概率来源记录。IMPALA/V-trace 保留为经典选读推导，不据此声称这些生产系统使用了 V-trace。 |
| [20](../chapters/20-pretraining-distillation.md#参考文献) | 筛选训练、教师能力整合及已披露的阶段依赖 | DeepSeek-R1 提供完整流程案例；DeepSeek-V4、Kimi K3 和 MiniMax M4 证明 OPD 用于专家能力整合。经典 KD/GKD 与筛选分析解释机制。基于 RL 的预训练研究移至附录 E。 |
| [21](../chapters/21-experiments-and-evaluation.md#参考文献) | 评估估计器、计算预算与模型选择偏差 | pass@k 原始论文、模型选择分析、InstructGPT 评估、LLM 评判者研究、RewardBench 2 和 Anthropic 奖励投机研究。有限策略和新增评估算例属于教材计算。 |

## C.3 版本与实现约定

带有 `v2` 等后缀的 arXiv 编号，标明核对过的论文版本。正式会议论文页面或 DOI 标明已发表工作。原始发表年份与后续核对的预印本日期可能不同；相关章节会在必要时区分。

官方仓库有助于确认会改变实际目标的细节，例如掩码、分母的统计范围和停止梯度。可变的仓库链接只提供阅读入口，不能确定冻结的复现环境。如果用某段具体代码作为证据，章节会给出核对时的 commit。本教材交付的数值实验使用本地程序，不依赖这些训练仓库。

文献审查关注来源能否支持具体主张，不以引用数量为目标。当近期语言模型论文不足以说明数学来源时，会补充基础文献。同一论文在不同章重复出现，可能因为它支持不同推导；不能将这些引用视为多项独立研究。

## C.4 原书与教学衔接

原书核查基线为上游提交 [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。代表性英文章节包括：第 2 章的网格动机与 Bellman 方程、第 9 章的策略表示与目标，以及第 10 章的 actor–critic 方法与基线不变性。

本补充教材沿用这一教学顺序：解释问题、定义数学量、推导更新，再回到具体算例。正文采用新写的叙述和独立网格任务，没有复制原书章节段落。[中文历史核查](../research/book-audit-notes.md)记录了原书提供哪些前置知识，以及补充内容从哪里开始。

## C.5 采用证据与公开披露的边界

[2026-12-14 覆盖审查](../../review/coverage-and-literature-audit-2026-12-14.md)替代了此前主要按文献安排的增补优先级。[模型训练证据清单](../../review/model-training-evidence-2026-12-14.md)记录了对 OpenAI、Anthropic、Google DeepMind、Meta、DeepSeek、Qwen、Kimi 和 MiniMax 的独立核查，并在需要时加入其他模型报告作为佐证。

课程优先讲授反复被实际采用的机制，允许用单个重要模型家族的方案作简短案例，并保留少量理解原理所需的经典或研究性对照。正式发表有助于追溯来源，但不能证明采用情况。对于已部署的采样、奖励和调度细节，官方工程文章可能提供最直接的依据。其中的性能表述仍归于作者报告，不视为本教材独立复现的结果。

证据清单也记录了只披露广义 RL 类别的近期模型卡。这类记录说明公开证据的边界，不能据模型跑分或前代配方反推出当前优化器。

## C.6 审阅记录与剩余边界

[英文审阅记录](../../en/review/README.md)列出编写分组、独立评审者、修正内容与剩余局限。编写记录进一步对应具体主张与已核对来源，并区分数学分析与论文中的实验主张。本次中文按英文同步的范围和检查记录见[中文同步报告](../../review/chinese-sync-2026-12-14/README.md)。

本教材没有运行大模型训练，也没有完整复现所引研究。关于近期预训练研究的引用，只说明原文记录的目标和实验，不据此认定这些方案能普遍替代常规下一 token 预训练。

[中文目录](../README.md) · [验证与复现说明](validation-and-reproducibility.md)
