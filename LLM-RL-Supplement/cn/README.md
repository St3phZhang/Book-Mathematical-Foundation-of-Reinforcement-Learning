# 大模型训练中的强化学习：数学原理与算法

**《Mathematical Foundations of Reinforcement Learning》独立中文补充教材，第 11—21 章。**

本教材面向已经学过原书前十章的读者，讲解现代语言模型训练中的强化学习原理：从下一 token 预测与策略优化的区别，逐步进入偏好学习、推理、工具交互、异步训练和蒸馏。

原书提供了所需基础：马尔可夫决策过程、Bellman 方程、Monte Carlo 与时序差分学习、函数近似、策略梯度、REINFORCE、actor–critic、基线和重要性采样。新增章节以贯穿的网格算例承接这些知识，先建立目标和估计器，再给出算法、问答及带解题要点的习题。

**当前中文版以英文提交 [`154724a`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/154724aa57f3412eb52a8c7427232c30ad71bbc6) 为基准，于 2026-12-14 同步第 11—21 章及附录 A—E。** 课程范围、展示公式、算例、算法、习题与参考文献均与该英文基线对应。原书核查基线为 [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。按重要模型实际采用情况安排内容的依据见[覆盖审查](../review/coverage-and-literature-audit-2026-12-14.md)与[模型证据清单](../review/model-training-evidence-2026-12-14.md)；本次范围和核验见[中文同步报告](../review/chinese-sync-2026-12-14/README.md)。

这些材料经 AI 协助独立编写，不属于原作者撰写或审定的正式章节。

[中文连续阅读版](BOOK.md) · [English edition](../en/README.md) · [双语入口](../README.md) · [独立教学复审](../review/independent-recheck-2026-12-14/README.md) · [早期中文审阅记录](research/review-report.md)

## 目录与学习顺序

| 章 | 正文 | 核心数学问题 |
|---|---|---|
| 11 | [从语言建模到序列决策](chapters/11-language-model-as-policy.md) | token 概率如何定义策略？最大似然与策略梯度有何区别？ |
| 12 | [偏好奖励与 KL 正则](chapters/12-reward-and-kl.md) | 如何从比较定义奖励？相对参考分布进行正则化后，什么策略最优？ |
| 13 | [从 GAE、TRPO 到 PPO-RLHF](chapters/13-ppo-rlhf.md) | 如何分配信用、估计优势，并复用轨迹进行受控策略更新？ |
| 14 | [直接偏好优化](chapters/14-direct-preference-optimization.md) | 奖励重参数化如何得到直接偏好损失？这一关系依赖哪些假设？ |
| 15 | [从 REINFORCE 到 RLOO 与 GRPO](chapters/15-reinforce-rloo-grpo.md) | 独立基线、组中心化、标准化和裁剪如何改变梯度估计器？ |
| 16 | [长回答中的优化目标与稳定性](chapters/16-stable-reasoning-optimization.md) | 长度加权、裁剪、筛选和比率定义如何改变更新？ |
| 17 | [可验证奖励、过程反馈与探索](chapters/17-verifiable-rewards-and-exploration.md) | 验证、过程标签、塑形和搜索如何提供有效信息？ |
| 18 | [多轮工具智能体强化学习](chapters/18-multiturn-agent-rl.md) | 历史、工具观测、成本和跨轮信用如何进入策略梯度计算？ |
| 19 | [行为策略与异步训练](chapters/19-offpolicy-and-systems.md) | 数据来自哪个分布？重要性采样或 V-trace 能修正哪些差异？ |
| 20 | [预训练、自训练与蒸馏的衔接](chapters/20-pretraining-distillation.md) | 在已披露的训练流程中，筛选、RL 和教师能力整合如何连接？ |
| 21 | [实验与评估](chapters/21-experiments-and-evaluation.md) | 如何核验公式，并在明确预算下比较训练或推理过程？ |

### 附录

- [A. 统一符号与术语](appendices/notation-and-glossary.md)：策略角色、奖励下标、掩码与贯穿算例的变化。
- [B. 训练机制与实现阅读指南](appendices/algorithm-map.md)：目标、估计器、假设及实现阅读顺序。
- [C. 来源与证据的适用范围](appendices/source-guide.md)：一手来源、版本约定、论文结论与教材推导的区别。
- [D. 验证与复现说明](appendices/validation-and-reproducibility.md)：可运行算例、文档检查与验证边界。
- [E. 从普通文本构造 RL 目标的选读研究](appendices/rl-pretraining-research.md)：保留 RPT、Quiet-STaR、RLP 分析，作为主线之外的扩展。

### 三条阅读路线

1. **完整学习：**原书第 1—10 章，再依次学习本教材第 11—21 章。
2. **偏好学习与 RLHF：**复习原书第 9—10 章，再学习第 11—14、19、21 章。
3. **推理与工具智能体：**学习第 11—13、15—21 章；需要直接偏好损失时再回读第 14 章。

第 11 章先将预训练与后训练放在同一流程中定位。第 20 章通过 DeepSeek-R1 案例连接各阶段，并推导如何用同策略蒸馏整合经 RL 训练的专家。附录 E 在所需前置知识之后讨论从文本构造 RL 目标；这些研究方案不被列为标准预训练阶段。

学习主线时，按每章的问题、推导、算例和算法依次阅读。标出的选读讨论提供有限的理论对照。第 14 章重点讲 DPO 实践；第 15—16 章按基线、样本权重和更新几何组织优化方法；第 17—21 章重点讲反馈、环境构建、系统行为、训练依赖和评估。

## 贯穿算例：网格命令、回答与工具动作

本教材使用独立设计的四格任务。智能体从 $`(0,0)`$ 出发，生成 `R`、`D`、`L`、`U` 和 `STOP`，目标是到达 $`(1,1)`$。起初，完整回答属于一个只有三个候选的集合；随后将其展开为 token 决策，加入路线偏好和可变长度，最后加入隐藏障碍和获取信息的工具。

三个回答的基本成功奖励为 $`(1,1,0)`$。部分章节改用偏好分数 $`(2,1,0)`$，以区分两条成功路线。这是不同的目标。每次改变都会在所在章节说明，并汇总于[附录 A.5](appendices/notation-and-glossary.md#a5-贯穿网格算例如何变化)。

同一算例支持用明确计算比较概率分解、偏好损失、组基线、工具成本和离策略修正。它不试图表示真实语言模型的全部性质。

## 运行配套实验

在仓库根目录执行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

程序使用 NumPy，并可选用 Matplotlib 绘图，不需要 GPU、下载模型或推理服务。精确枚举和有限差分核验有限算例中的数学恒等式。优化实验在允许共同最优解的假设下，比较精确 KL 正则目标和总体 DPO。

已记录的输出包括[数值报告](../examples/results/report.json)、[训练数据](../examples/results/training.csv)和[收敛图](../examples/results/convergence.svg)。[第 21 章](chapters/21-experiments-and-evaluation.md)解释如何理解这些结果。

## 生成连续阅读版

分章文件是正文维护入口。仅依赖标准库的脚本将全部章节与附录合并，保留数学表达式，并将章间链接改为文档内导航：

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language cn \
  --output /tmp/llm-rl-supplement-cn.md \
  --revision main
```

可将 `main` 替换为 commit SHA，把链接中的代码与图片固定到指定版本。[仓库中的中文连续版](BOOK.md)由这些分章文件和附录生成。

## 范围与证据

本教材重点讨论语言模型强化学习的数学目标、估计器和训练接口。只有当 Transformer 架构、分词器设计、通用分布式预训练和 GPU 内核优化影响这些问题时，才讨论相关内容。

各章文献列出算法与实验主张所依据的一手来源，优先使用明确的论文版本或正式发表版本。一篇论文的实验只支持其所报告的模型、任务和预算，不能建立算法的普遍排名。本教材独立构造的教学算例与推导会另行说明。当前同步情况见[中文同步报告](../review/chinese-sync-2026-12-14/README.md)；`research/` 中的旧设计和审阅资料保留为历史记录。
