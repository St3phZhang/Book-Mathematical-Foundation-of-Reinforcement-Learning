# 附录 B：训练机制与实现阅读指南

本附录索引各章的数学内容。选择算法前，应先确定可获得的反馈、优化目标和采样预算；方法名称不能完整规定这三项。下表描述核心数学形式，实际实现可以叠加其他组件。

**核心**指被广泛采用的机制，或解释这些机制所必需的前置知识。**代表性**指已在重要模型中披露、但采用范围较窄的训练配方。**选读**指研究比较或更深入的经典分析，其具体采用情况尚未在本次调研的模型中得到确认。这些分类用于安排课程，不代表数学有效性的高低。依据见[采用情况审查](../../review/coverage-and-literature-audit-2026-12-14.md)和[模型训练证据清单](../../review/model-training-evidence-2026-12-14.md)。

## B.1 训练机制与实现案例

表中同时列出核心机制、代表性模型配方和选读比较，后文的阅读优先级进一步区分其作用。

| 方法 | 主要反馈 | 学习信号 | 主要假设或选择 | 章节 |
|---|---|---|---|---|
| NTP / SFT | 数据中的目标 token | 交叉熵 | 数据前缀、掩码和样本权重 | [11](../chapters/11-language-model-as-policy.md) |
| Bradley–Terry 奖励模型 | 成对回答偏好 | 奖励差的 logistic 似然 | 奖励加性偏移的不可识别性与分布偏移 | [12](../chapters/12-reward-and-kl.md) |
| KL 正则化策略优化 | 标量奖励 | 期望奖励减去 KL | 参考策略支持集及奖励／KL 的相对尺度 | [12](../chapters/12-reward-and-kl.md) |
| Soft Bellman 方程 | 逐步奖励 | 参考分布加权的 log-sum-exp | 充分状态、终止与折扣 | [12](../chapters/12-reward-and-kl.md) |
| GAE | 奖励与价值预测 | TD 残差的加权和 | 自举误差、$`\lambda`$ 与终止条件 | [13](../chapters/13-ppo-rlhf.md) |
| TRPO | 优势 | 信赖域内的替代目标优化 | KL 方向与近似约束 | [13](../chapters/13-ppo-rlhf.md) |
| PPO | 优势 | 按优势符号处理的局部比率裁剪 | 旧状态分布；裁剪不提供硬性 KL 保证 | [13](../chapters/13-ppo-rlhf.md) |
| DPO | 偏好／非偏好回答对 | 隐式奖励差的 logistic 损失 | 偏好模型、比较覆盖与参考策略 | [14](../chapters/14-direct-preference-optimization.md) |
| 迭代／在线偏好优化 | 新生成回答的比较 | 在本次更新固定的数据上计算偏好损失 | 在线采集本身不会产生 REINFORCE 梯度 | [14](../chapters/14-direct-preference-optimization.md) |
| REINFORCE | 标量回报 | 得分函数乘以回报 | 方差与完整回答概率 | [11](../chapters/11-language-model-as-policy.md)、[15](../chapters/15-reinforce-rloo-grpo.md) |
| RLOO | 同一输入的多个回报 | 留一基线 | 条件独立性、组大小与采样快照 | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GRPO | 组内回报 | 标准化组系数与裁剪 | 难度／长度加权、恒定奖励组及 KL | [15](../chapters/15-reinforce-rloo-grpo.md) |
| 归一化分析（Dr. GRPO 案例） | 组内回报 | 去掉长度和组内标准差归一化 | 仍需考虑包含自身样本的均值所产生的缩放及裁剪 | [16](../chapters/16-stable-reasoning-optimization.md) |
| DAPO | 正确性与长度反馈 | 非对称裁剪和 token 聚合 | 动态采样、长回答与采集成本 | [16](../chapters/16-stable-reasoning-optimization.md) |
| GSPO | 组内回报 | 回答级几何比率与裁剪 | 几何比率不构成精确的轨迹重要性采样 | [16](../chapters/16-stable-reasoning-optimization.md) |
| CISPO | 组内回报 | 经裁剪并停止梯度的权重乘以对数概率 | 梯度行为与 PPO 的平坦区间不同 | [16](../chapters/16-stable-reasoning-optimization.md) |
| Soft Adaptive Policy Optimization | 组内回报 | 依赖概率比率的平滑梯度衰减 | 温度、长度权重与局部近似 | [16](../chapters/16-stable-reasoning-optimization.md) |
| RLVR | 基于规则或执行的验证 | 可验证任务奖励 | 假阳性与可被利用的验证器 | [17](../chapters/17-verifiable-rewards-and-exploration.md) |
| 过程奖励／奖励塑形 | 步骤反馈或势函数 | 修改逐步回报 | 策略不变性需要条件，包括终止势函数条件 | [17](../chapters/17-verifiable-rewards-and-exploration.md) |
| Best-of-N / MCTS / PUCT | 候选或过程分数 | 推理时搜索与选择 | 用固定模型搜索不会更新模型参数 | [17](../chapters/17-verifiable-rewards-and-exploration.md)、[20](../chapters/20-pretraining-distillation.md) |
| 多轮策略训练 | 环境奖励与成本 | 轨迹回报与轮次优势 | 部分可观测、工具掩码和压缩历史 | [18](../chapters/18-multiturn-agent-rl.md) |
| 轨迹重要性采样 | 行为概率与目标概率 | 轨迹上的精确换测度 | 支持集覆盖，以及可能很大的方差 | [19](../chapters/19-offpolicy-and-systems.md) |
| V-trace（经典选读分析） | 离策略 TD 残差 | 使用截断比率的多步价值目标 | 不动点依赖截断方式；还需覆盖条件 | [19](../chapters/19-offpolicy-and-systems.md) |
| 筛选后 SFT（STaR / ReST-EM 分析） | 接受或筛选反馈 | 生成、筛选，再拟合似然目标 | 任务接受率、支持集和近似 EM | [20](../chapters/20-pretraining-distillation.md) |
| 序列蒸馏 / GKD | 教师回答或分布 | 似然或分布匹配 | 教师／学生前缀，以及采样过程的求导约定 | [20](../chapters/20-pretraining-distillation.md) |
| 生成式反馈与评分规则反馈 | 评判标准、已观测证据和 AI 比较 | 将评判结果转为标量分数或偏好 | 评判者能力、聚合方式与独立验证 | [12](../chapters/12-reward-and-kl.md)、[17](../chapters/17-verifiable-rewards-and-exploration.md) |
| Kimi 从 KL 推导的更新 | 组中心化奖励与变化的参考策略 | 使对数策略比率回归到相对奖励目标 | 配分函数近似与局部替代目标 | [16](../chapters/16-stable-reasoning-optimization.md) |
| PARL（代表性配方） | 任务结果与调度反馈 | 冻结执行智能体，更新调度智能体 | 委派激励与关键路径成本 | [18](../chapters/18-multiturn-agent-rl.md) |
| 多教师同策略蒸馏 | 指定专家在学生前缀上的分布 | 全词表局部 KL，或采样 token 的对数比率反馈 | 教师分配、状态访问、裁剪与数据新鲜度 | [20](../chapters/20-pretraining-distillation.md) |

算法归属与来源版本见相应章节。本表不表示使用相同反馈的方法具有相同目标，也不表示它们的计算成本可以直接比较。

### 实际采用与阅读优先级

PPO、DPO 和 GRPO 在多个重要模型家族中有直接采用证据，但具体版本与辅助损失各不相同。GSPO（后续 Qwen3）、CISPO（MiniMax）和 Soft Adaptive Policy Optimization（Qwen3-VL）适合用代表性案例讲授，现有证据不足以把其中任何一种称为行业默认方案。DAPO 已披露的影响包括组件复用；应区分采用某个组件与使用完整算法。各章文献给出一手证据。

DeepSeek-V4、Kimi K3 和 MiniMax M4 都披露了多教师同策略蒸馏，因此其机制属于核心内容。全词表 KL 与经过裁剪的采样 token 实现仍需区分。Constitutional AI、deliberative alignment，以及 Gemma 3 改进的 BOND/WARM/WARP 路线，在第 12 章以实际模型为依据作简短案例介绍，各自无需独立成章。

| 选读比较 | 教学作用 | 位置 |
|---|---|---|
| IPO；KTO/ORPO/SimPO | 有限间隔对照；标签、分数和参考策略选择的变化 | 第 14 章 |
| ReMax / REINFORCE++ | 其他基线或归一化案例 | 第 15 章 |
| 过程估计器、势函数塑形、树搜索 | 信用分配、策略不变性与推理时计算 | 第 17 章 |
| V-trace | 经典截断修正方法的不动点，不据此宣称旗舰模型采用 | 第 19 章 |
| RPT / Quiet-STaR / RLP | 预测目标、采样动作与停止梯度奖励的区别 | [附录 E](rl-pretraining-research.md) |

本轮不把 SDPO、RLVE、PAV、PretrainZero、TRIP、WebRL/RAGEN 和 SCoRe 列为必须增加的内容。这些方法提出的问题仍可能重要；具体命名方案要获得较多课程篇幅，需要相应的采用或影响证据。本次审查未确认采用，不等于无人使用过该方法。

## B.2 阅读实现的基本步骤

1. 写明任务与奖励，识别仅用于诊断的量。
2. 识别实际行为分布、当前策略、旧策略快照和正则化参考策略。
3. 标出可训练动作 token、工具观测、EOS、padding 和截断边界。
4. 写出回报或优势估计器，包括每一个停止梯度操作。
5. 展开概率比率、裁剪、KL 项和分母。说明各统计量按回答、任务组、微批次、工作进程还是全局计算。
6. 区分单次更新的数学目标、数据刷新循环，以及分布式执行引入的近似。
7. 在明确计算预算下，使用独立任务评估。

例如，两个实现可以使用相同的 token 裁剪目标，却除以不同范围的 token 数。即使都被称为 GRPO，它们的平均参数更新方向也可能不同。第 16 章给出这一效应的有限算例，第 19 章解释工作进程级归约如何引入同类差异。

本图谱聚焦离散 token 的语言模型训练。DDPG、TD3 和 SAC 对其他场景仍然重要，但不属于这里的主线学习顺序。学习额外方法时，仍可沿用关于目标、分布和估计器的这些问题。

[中文目录](../README.md) · [统一符号与术语](notation-and-glossary.md)
