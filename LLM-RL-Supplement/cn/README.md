# 大模型训练中的强化学习：数学原理与算法

**《Mathematical Foundations of Reinforcement Learning》独立中文补充教材，第 11—21 章。**

初版编写与核查：2026-12-13；本轮双语教学修订：2026-12-14。原书核查基线：[`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。

本目录由本 fork 新增，文字、算例、习题与实验独立编写，经 AI 协助调研、推导和交叉核查。它承接赵世钰原书的数学教学结构，不属于原作者撰写或审定的正式章节。原书 PDF、课程材料及其权利归属保持各自原有状态。

## 原书是否已经覆盖大模型训练中的强化学习？

原书提供了重要的基础：MDP、Bellman 方程、Monte Carlo、TD、策略梯度、REINFORCE、Actor-Critic、优势基线和重要性采样。**这些基础可以用于理解大模型 RL，但原书没有系统讲授大模型的预训练与后训练链路。**

覆盖状态需要精确区分：PPO、TRPO 在原书第 10.5 节、第 235 页作为进阶方法被提及，并附参考文献；正文没有展开它们的目标函数和算法。RLHF、GAE、DPO、GRPO、语言模型奖励建模、可验证奖励及多轮工具训练需要补充。详见[覆盖核查与章节设计](research/roadmap-and-coverage.md)和[原书页码证据](research/book-audit-notes.md)。

预训练也应分开理解：常规 next-token prediction 和 SFT 通常使用最大似然；RPT、RLP、Quiet-STaR 等工作为文本训练引入了采样推理与奖励。这些研究路线的初始化和实验范围在第 20 章明确说明。

## 目录与阅读顺序

每章都包含动机、定义、逐步推导、可手算例子、算法说明、Q&A、习题与解题要点。更深入的内容放在选读部分。公式使用 GitHub 支持的 Markdown 数学格式。

| 章 | 正文 | 核心问题与算法 |
|---|---|---|
| 11 | [从语言建模到序列决策](chapters/11-language-model-as-policy.md) | token MDP、整段赌博机、EOS、NTP/SFT 与策略梯度、训练链路 |
| 12 | [偏好奖励与 KL 正则](chapters/12-reward-and-kl.md) | Bradley–Terry、奖励建模、RLHF/RLAIF、KL 最优策略、soft Bellman |
| 13 | [从 GAE、TRPO 到 PPO-RLHF](chapters/13-ppo-rlhf.md) | 信用分配、GAE、信赖域、PPO 裁剪、完整 RLHF 更新 |
| 14 | [直接偏好优化](chapters/14-direct-preference-optimization.md) | DPO 完整推导、IPO、KTO、ORPO、SimPO、在线偏好迭代 |
| 15 | [从 REINFORCE 到 RLOO 与 GRPO](chapters/15-reinforce-rloo-grpo.md) | 基线不变性、留一估计、组均值偏差、ReMax、REINFORCE++ |
| 16 | [长回答中的优化目标与稳定性](chapters/16-stable-reasoning-optimization.md) | Dr. GRPO、DAPO、GSPO、CISPO、Soft Adaptive Policy Optimization |
| 17 | [可验证奖励、过程反馈与探索](chapters/17-verifiable-rewards-and-exploration.md) | RLVR、ORM/PRM、reward shaping、验证器误差、best-of-N、MCTS/PUCT |
| 18 | [多轮工具智能体强化学习](chapters/18-multiturn-agent-rl.md) | POMDP、可见历史、环境观测 mask、跨轮次收益与工具成本 |
| 19 | [行为策略与异步训练](chapters/19-offpolicy-and-systems.md) | 四种策略、支持集、轨迹 IS、V-trace、策略滞后、分布式权重 |
| 20 | [预训练、自训练与蒸馏的衔接](chapters/20-pretraining-distillation.md) | STaR、ReST、ReST-EM、蒸馏/GKD、RPT、Quiet-STaR、RLP |
| 21 | [实验与评估](chapters/21-experiments-and-evaluation.md) | 可运行有限策略实验、梯度核验、pass@k、计算预算、对照设计 |

本轮中英文教学审阅、匿名对照与修订进展见[双语教学审阅报告](../review/pedagogy-review-2026-12-14.md)。

后续[逐章独立复审](../review/independent-recheck-2026-12-14/README.md)记录新的全章检查、匿名比较、实际修订与逐轮验证；共同数学问题同步修正，保留两版已有的选读范围差异。

此前审阅进展与逐章修改见 [审阅与修订报告](research/review-report.md)，匿名评审依据见 [方法与原始记录](research/review/README.md)。

辅助材料：[统一符号与术语](appendices/notation-and-glossary.md) · [算法定位速查](appendices/algorithm-map.md) · [一手来源索引](research/source-index.md) · [验证说明](research/validation.md)。

### 三条阅读路线

- **完整学习：**原书第 1—10 章，然后顺读本补充教材第 11—21 章。
- **先理解 RLHF 与偏好学习：**原书第 9—10 章 → 本教材第 11—14 章 → 第 19、21 章。
- **先理解推理模型与 agent：**第 11—13 章 → 第 15—19 章 → 第 20—21 章；DPO 可在需要时回读第 14 章。

预训练研究与蒸馏依赖前面的策略梯度、KL 和组基线，因此第 20 章安排在后面。第 11 章先给出全链路位置，避免学习过程中失去阶段关系。

## 贯穿算例：从网格到文本再到工具

本教材使用一个原创的四格导航任务：从 $`(0,0)`$ 到 $`(1,1)`$，模型生成 `R/D/L/U/STOP` 命令。先把整段回答视为三个候选的策略，再展开 token 前缀树；随后加入路线偏好、可变长度、过程反馈、隐藏障碍与查询工具。

这种设计保留了原书通过小型 grid world 理解数学的教学思路，同时让同一个任务支持 DPO、GRPO、工具成本和离策略修正的比较。为隔离某个机制而改变奖励或候选空间时，各章会明确声明。

## 运行配套实验

在仓库根目录执行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

实验使用 NumPy，可选用 Matplotlib 绘图，不需要 GPU 或下载模型。它通过精确枚举和有限差分核验公式，并展示一个满足理想条件时的 KL 正则策略优化与总体 DPO 共同最优解。输出与解释见[第 21 章](chapters/21-experiments-and-evaluation.md)。

已有运行结果：[数值报告](../examples/results/report.json) · [训练数据](../examples/results/training.csv) · [收敛图](../examples/results/convergence.svg)。这些是教学环境中的真实计算结果，不能作为真实大模型的性能比较。

### 生成连续阅读版 Markdown

分章文件是正文的维护入口，也可以合并为包含 11 章、附录和来源的一份 Markdown：

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py --language cn --output /tmp/llm-rl-mathematical-supplement-zh.md --revision main
```

`--revision` 可以改为具体提交 SHA，使代码和图片链接固定到该版本。合并脚本只依赖 Python 标准库，保留公式和代码块，章间链接改为文档内跳转。

## 本教材的范围

核心内容是大模型训练中 RL 的数学目标、估计器、算法与训练接口。Transformer 架构、分词器设计、通用分布式预训练和 GPU 内核优化不在这些章节中展开；它们与 RL 的关系会在必要处说明。

算法比较采用已核对的一手论文版本。近期方法用于说明原理变化，不把名称数量等同于覆盖深度，也不依据单篇报告宣布某个算法普遍最优。参考文献置于每章末尾，原书覆盖与调研依据另存于 `research/`，便于后续核查和修订。
