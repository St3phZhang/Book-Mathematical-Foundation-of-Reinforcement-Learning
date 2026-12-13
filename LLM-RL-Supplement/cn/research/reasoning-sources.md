# 推理强化学习章节：来源核查与数学审阅记录

本记录服务于第 15—17 章的编辑与复核。资料核对截止日期为 **2026-12-13**。正文使用明确版本的一手论文；未把论文中的实验结论表述为普遍定理，也未把一个训练框架的默认配置当作所有同名算法的定义。

## 1. 章节定位

| 章节 | 完整主线 | 教学补充 |
|---|---|---|
| 第 15 章 | REINFORCE → 基线 → RLOO → GRPO | ReMax、REINFORCE++、组内标准化偏差、KL 样本值与梯度区别 |
| 第 16 章 | 长度与样本权重 → Dr. GRPO → DAPO → GSPO | CISPO、Qwen 的 Soft Adaptive Policy Optimization、裁剪与梯度门控 |
| 第 17 章 | RLVR → 校验误差 → ORM/PRM → 过程标注 → 塑形 → 探索 | best-of-N、MCTS/PUCT、搜索统计与权重训练的区别 |

三章围绕统一的四格命令任务展开。算法公式后均有适用条件、算例、伪代码或可执行过程，并包含问答与五道带解题要点的习题。第 21 章另行提供完整实验与评估，所以第 17 章只介绍 pass@k 的基本概率含义。

## 2. 优化算法的一手来源

| 主题 | 已核对来源与位置 | 采用时需要保留的条件 |
|---|---|---|
| RLOO | Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. [2402.14740v2](https://arxiv.org/html/2402.14740v2)，第 2.2—2.3 节 | 整条回答作为动作；leave-one-out 基线与当前回答在给定题目后独立；同策略、冻结奖励与基线 |
| GRPO | Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [2402.03300v3](https://arxiv.org/html/2402.03300v3)，第 4.1 节，式 (3)—(4) 与过程奖励部分 | 原目标含回答内长度平均、组标准化、token 比率及参考 KL；终局奖励版本优势整段恒定，过程奖励版本不必如此 |
| DeepSeek-R1 | DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [2501.12948v2](https://arxiv.org/html/2501.12948v2)，2026-01-04；第 2—3 节、附录 B.5、G.2 | v2 是扩展版本；“纯 RL”训练阶段仍从已有预训练模型出发；未成功尝试只代表报告中的实验 |
| ReMax | Li et al., *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. [2310.10505v4](https://arxiv.org/abs/2310.10505v4) | 贪心生成回报作为基线；基线在对策略梯度计算时停止梯度；采样策略与基线生成策略承担不同职责 |
| REINFORCE++ | Hu et al., *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. [2501.03262v2](https://arxiv.org/html/2501.03262v2)，2025-04-03，第 3 节 | v2 标题与初版不同；全批次归一化、包含 KL 的回报与加入基线的版本必须分别说明 |
| Dr. GRPO | Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*. [2503.20783v2](https://arxiv.org/html/2503.20783v2)，2025-10-06，第 3 节、附录 A | 去掉组标准差与按实际回答长度平均，使用固定长度常数；“去偏”针对具体权重，不能忽略组均值有限样本缩放和离策略问题 |
| DAPO | Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. [2503.14476v1](https://arxiv.org/html/2503.14476v1)，式 (8)—(13) | Clip-Higher、动态采样、token 归一化、超长奖励共同组成配方；原始设置无 KL；原奖励使用 ±1，教学二元 0/1 要注明变换条件 |
| GSPO | Zheng et al., *Group Sequence Policy Optimization*. [2507.18071v1](https://arxiv.org/html/2507.18071v1)，式 (6)、(8)、(11)、(14)—(18) | 几何均值比率不等于精确轨迹重要性权重；共享序列门控与 token 级门控区别；另有 GSPO-token 变体 |
| CISPO | MiniMax et al., *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. [2506.13585v1](https://arxiv.org/html/2506.13585v1)，第 3.1 节，式 (4)—(7) | 裁剪的是停止梯度的重要性权重，再乘 logp；不是 PPO 的 min 裁剪；原实验下界设置没有形成有效下裁剪 |
| Soft Adaptive Policy Optimization | Gao et al., *Soft Adaptive Policy Optimization*. [2511.20347v1](https://arxiv.org/html/2511.20347v1)，第 3—4 节，式 (5)—(6)、(14)—(15) | 温度控制 sigmoid 门控，正负优势温度不同；正文式 (7) 似漏优势因子，后续式 (15) 包含它；本书从目标自行求导并保留优势 |

这些来源足以建立数学主线。生产系统中的温度、batch reduction、KL 系数、数据过滤与 rollout 版本需要按具体实现另行记录，不应从算法简称推断。

## 3. 奖励、探索与搜索的一手来源

| 主题 | 已核对来源 | 正文采纳的具体内容 |
|---|---|---|
| 过程监督与结果监督 | Lightman et al., [*Let's Verify Step by Step*, 2305.20050v1](https://arxiv.org/html/2305.20050v1)，第 2.1、2.5、2.6 节与附录 F | 奖励模型监督粒度；该论文固定生成器，使用候选选择，明确未做生成器 RL |
| 自动过程标签 | Wang et al., [*Math-Shepherd*, 2312.08935v2](https://arxiv.org/html/2312.08935v2)，第 3.3—3.5 节 | 多次补全成功率作为软标签、是否存在成功补全作为硬标签；另有排序和过程奖励 PPO 两类使用 |
| 势函数奖励塑形 | Ng, Harada, Russell, [*Policy Invariance under Reward Transformations*, ICML 1999](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf) | 用有限时域望远镜求和重新推导；强调所有终止状态势函数边界 |
| PUCT、搜索与训练 | Silver et al., [*Mastering the Game of Go without Human Knowledge*, Nature 2017](https://doi.org/10.1038/nature24270)；[原始论文公开副本](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf) | Methods 的 PUCT 选择与回传；正文区分树搜索统计与神经网络权重训练。本章改为单智能体终端奖励版本 |
| PUCT 官方实现核对 | DeepMind [OpenSpiel MCTS 源码](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py)，SearchNode.puct_value | 核对 prior、访问计数、平均回报的定义。该链接未固定 commit，正文以论文为引用依据 |
| pass@k | Chen et al., [*Evaluating Large Language Models Trained on Code*, 2107.03374v2](https://arxiv.org/html/2107.03374v2)，第 2.1 节 | 区分单次成功率、至少一个成功候选与筛选结果；完整有限样本估计放第 21 章 |
| 奖励过度优化 | Gao, Schulman, Hilton, [*Scaling Laws for Reward Model Overoptimization*, 2210.10760v1](https://arxiv.org/html/2210.10760v1) | 代理奖励提高可能与另一评价分离；明确该研究使用金标准奖励模型的受控设置 |
| RLVR 与覆盖范围 | Yue et al., [*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, 2504.13837v4](https://arxiv.org/html/2504.13837v4) | 不同采样预算下的经验覆盖结果；不推导关于所有 RL 算法和模型的能力不变定理。本文明确固定 v4，未声称它是该论文最新版本 |

## 4. 最重要的数学易错点

### 4.1 基线不只是“减一个数”

在给定题目后，leave-one-out 的其他回答独立于当前回答，因而可以作不引入偏差的基线。把当前回答包含在组均值中，会使纯 REINFORCE 估计的期望乘以 $(K-1)/K$；这不等于完全不同的梯度方向，却也不能写成严格无偏。再除以随机的组标准差，一般还会改变不同题目的相对权重。

基线依赖参数不自动破坏其作为控制变量的作用，但实现必须停止对基线的梯度。奖励模型、优势、参考策略与行为策略的可导/冻结范围需要逐项声明。

### 4.2 KL 数值与 KL 梯度不同

固定状态下，若 $a\sim p_\theta$ 且支持集条件成立，$u=q/p_\theta$ 的 $u-\log u-1$ 期望等于 $D_{\mathrm{KL}}(p_\theta\|q)$。但固定已采动作后直接求导，其期望为 $\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta)$。前向 KL 总导数还包含采样分布的 score 项。旧策略采样时，需要进一步处理分布不一致。第 15.5.2 节已经给出完整短推导。

### 4.3 长度权重、比率粒度、裁剪位置必须分开

每回答平均、固定常数归一化与全 token 平均具有不同权重。对一个固定 batch，后两者可能只差常数；跨随机长度 batch、微批次或不同题目时，该解释需要重新检查。

精确轨迹比率是 token 比率的乘积。GSPO 使用乘积的 $1/T$ 次幂，是长度归一化的代理比率。它不是用于任意函数换测度的精确重要性权重。单 token 比率本身能够对该固定前缀下的条件动作分布换测度，但没有修正前缀状态分布。

PPO/GRPO 裁剪并不在每个区间都截断梯度：正优势主要受上界、负优势主要受下界影响。所谓 clipping 也不是参数更新后策略概率必须满足的硬约束。CISPO 对停止梯度的权重裁剪，仍可以保留越界样本的 logp 梯度。

### 4.4 动态采样的条件分布不直接证明方向偏移

混合组接收概率是 $h(x)=1-p(x)^K-(1-p(x))^K$，接受题目分布与 $D(x)h(x)$ 成比例。但是，如果丢弃的组在整个待估计任务梯度中严格为零，并且保留组聚合方式不变，则条件采样可以只是对该估计的整体重标度。加入 KL、额外奖励、长度预算或更改组权重后，需重新分析。第 16 章同时写出这两层结论，避免把“采样分布改变”直接简化成“梯度方向必然改变”。

### 4.5 过程标签与搜索价值不是逻辑证明

多次补全的成功比例估计的是固定补全策略下的成功概率。至少一次成功的硬标签均值则是 $1-(1-q)^m$，它还依赖补全预算。无论哪种标签，都不能自动等同于“当前推理步骤在逻辑上正确”。

势函数塑形的有限时域结论需要显式终端边界。任意 PRM 分数求和不具备目标不变性。MCTS 回传更新 $N,W,Q$，不会自行训练神经网络；搜索分布产生的数据也不能自动视为原始策略独立样本。

## 5. 截止日期附近的缩写冲突

**SAPO 不再是唯一指代。** 第 16 章始终写明 Qwen 的 **Soft Adaptive Policy Optimization**。检索同时发现以下原始论文，已将信息交给负责多轮智能体章节的作者，避免错误合并算法：

- *Single-Rollout Autoregressive Policy Optimization for Agentic Reinforcement Learning*，arXiv:2608.19842，核对到 v4，2026-10-26：<https://arxiv.org/abs/2608.19842>。与 Qwen 的 soft gate 方法不同。
- *Improving Search Agent with One Line of Code*，arXiv:2603.10069，v1：<https://arxiv.org/abs/2603.10069>。论文中的 Search Agent Policy Optimization 也缩写为 SAPO。

这两项未作为第 15—17 章的同名优化器扩展。检索发现但未可靠打开核实的条目没有写成算法事实；截止日期之后的网页信息也未纳入。

## 6. 已完成的复核

正文中的数值例子使用 Python 做了针对性核对，没有运行真实大模型训练。以下检查均通过：

1. 对三个候选、组大小四的全部 $3^4$ 个样本组精确枚举，验证 RLOO 期望梯度为 $(0.125,0.0625,-0.1875)$，组均值版本为其 $3/4$。
2. 有限差分验证 K3 样本表达式的冻结样本梯度与反向 KL 梯度相同，并与前向 KL 总梯度区分；同时确认其数值期望等于前向 KL。
3. 有限差分验证 SAPO 对 log 比率的导数包含优势系数；在 $\rho=1.3,\tau=4,A=1$ 时梯度系数约为 $0.92505109$。
4. 核对过程硬标签概率、稀疏成功发现概率、势函数算例和 PUCT 选择/回传数值。
5. 检查三章显示数学分隔符、代码围栏、details 标签配对及章内参考文献编号定义；均未发现缺项。

另有独立交叉审阅记录 [review-preference.md](review-preference.md)。三章的算法说明以原始目标为准；模型规模、GPU 内存、吞吐或基准成绩没有在本工作中进行复现实验，正文也没有作出这类复现声明。
