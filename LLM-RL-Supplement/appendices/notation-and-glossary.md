# 附录 A：统一符号与术语

## A.1 从原书到补充章节

原书常把第 $t$ 步动作后得到的奖励记为 $r_{t+1}$。本补充教材统一写为 $r_t$，即“$a_t$ 之后得到的奖励”。对应关系只是下标平移。除特别说明外，语言生成使用有限时域，取 $\gamma=1$；所有回答长度均包含实际生成的终止 token，不包含 padding。

| 符号 | 含义 | 需要注意 |
|---|---|---|
| $x\sim\mathcal D$ | 输入或任务 | 任务分布变化也会改变优化目标 |
| $y=(a_1,\ldots,a_T)$ | 完整回答 | $T$ 可以随机，EOS 属于动作 |
| $s_t=(x,a_{<t})$ | 无外部反馈的单轮 token 状态 | 多轮环境需增加观测与历史 |
| $\pi_\theta$ | 当前待优化策略 | 由概率模型实现 |
| $\pi_{\mathrm{old}}$ | 一轮优化的冻结快照 | 不等同于固定参考策略 |
| $\pi_{\mathrm{ref}}$ | 正则化参考策略 | 通常固定，更新时需声明 |
| $\mu$ | 实际行为分布 | 包括温度、截断和运行中版本变化 |
| $R(x,y)$ | 完整回答的任务奖励 | 可以由规则、环境或模型提供 |
| $r_t$ | 逐步奖励 | 可含任务奖励、成本或正则项 |
| $G_t$ | 从 $t$ 开始的折扣收益 | $\sum_{k=t}^{T}\gamma^{k-t}r_k$ |
| $V_\phi(s)$ | 价值估计器 | 与奖励模型职责不同 |
| $Q^\pi(s,a)$ | 动作价值 | 当前动作后按策略继续的收益 |
| $A^\pi(s,a)$ | 理论优势 | $Q^\pi(s,a)-V^\pi(s)$ |
| $\widehat A$ | 用于更新的优势估计或系数 | 组标准化系数不一定等于真实优势 |
| $r_\psi(x,y)$ | 学习到的奖励模型 | 预测反馈，与终局真实性有差距 |
| $\beta$ | KL 或隐式奖励标度 | 不同方法中需看具体定义 |
| $\lambda$ | GAE 的 trace 参数 | 其他用途在局部另行说明 |
| $K$ | 每个输入生成的回答数 | “组大小” |
| $B$ | 批次中输入数或回答数 | 各公式需说明统计单位 |
| $\rho_t$ | $\pi_\theta/\pi_{\mathrm{old}}$ 的 token 比率 | PPO/GRPO 局部代理使用 |
| $\varrho_t$ | $\pi_\theta/\mu$ 的真实行为比率 | 第 19 章使用 |
| $w$ | 完整回答或轨迹的重要性权重 | 相同环境下是各动作比率乘积 |
| $q_i=w_i^{1/T_i}$ | GSPO 的几何平均比率 | 一般不是精确 IS 权重 |
| $\epsilon$ | 裁剪范围参数 | 与数值稳定项分开 |
| $\varepsilon_{\mathrm{num}}$ | 避免除零的数值项 | 不会产生新的任务信号 |
| $\operatorname{sg}$ | 停止梯度 | 保留数值，改变自动微分路径 |

完整回答概率始终为条件概率的乘积：

$$
\pi_\theta(y\mid x)=\prod_t\pi_\theta(a_t\mid s_t),
\qquad\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(a_t\mid s_t).
$$

平均 token log probability 是另一个量。使用它时必须显式写出 $1/T$，不能把几何均值称为完整回答的归一化概率。

## A.2 多轮交互符号

| 符号 | 含义 |
|---|---|
| $z_j$ | 交互环境的完整或隐藏状态 |
| $h_j$ | 第 $j$ 轮可见历史，包含已有动作与环境观测 |
| $u_j$ | 一轮由模型生成的回复或工具动作 |
| $o_j$ | 环境给出的观测或工具返回 |
| $j$ | 交互轮次索引 |
| $t$ | token 索引或某一明确粒度下的决策索引 |
| $\tau$ | 完整交互轨迹 |

工具返回是环境结果，通常不作为本次策略动作求 log probability。上下文窗口中的文字可以同时包括动作、观测、用户输入与模板，训练时必须明确其来源。

## A.3 缩写并不属于同一个分类维度

| 名称 | 展开 | 所处维度 |
|---|---|---|
| NTP | Next-Token Prediction | 预测任务与最大似然目标 |
| SFT | Supervised Fine-Tuning | 监督更新阶段/方式 |
| RLHF | Reinforcement Learning from Human Feedback | 反馈来源与训练流程 |
| RLAIF | Reinforcement Learning from AI Feedback | 反馈来源 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 奖励构造方式 |
| RM | Reward Model | 评分模型 |
| ORM / PRM | Outcome / Process Reward Model | 结果级/过程级反馈模型 |
| GAE | Generalized Advantage Estimation | 优势估计器 |
| PPO / GRPO / DPO | 见各章 | 不同的优化目标与更新方法 |
| IS | Importance Sampling | 分布转换与估计技术 |
| KD / GKD | Knowledge Distillation / Generalized KD | 教师到学生的学习方式 |
| RPT / RLP | Reinforcement Pre-Training / Reinforcement as a Pretraining Objective | 文本预训练任务中的研究方案 |

例如，“使用 AI 标注的在线 DPO”同时描述了反馈来源、数据刷新方式和优化损失；单写“RLAIF”无法确定它是否训练了显式奖励模型、是否使用 PPO。

## A.4 容易混淆的词

**on-policy。** 需要说明相对于哪个目标策略，以及指数据生成还是梯度算法。温度/top-p 可能使真实行为分布与原始模型概率不同。

**offline。** 可以指使用固定数据。直接偏好优化的离线损失与离策略 RL 的价值学习并非同一个问题。

**baseline。** 可以指方差降低基线、奖励评分参照或实验对照组。三者角色不同。

**无偏。** 需要指定估计什么量、对哪些随机性取期望、在哪个参数处成立。统一缩放、随机归一化和裁剪应分别处理。

**等价。** 需要区别同一最优解、同一点的梯度相同、不同数据下的整个训练过程相同。DPO 与正则化 RL 的关系依赖明确条件。

**终止与截断。** 任务结束时后继价值为零；采集窗口或系统分片结束时，任务可能仍有后续收益。若预算本身就是任务终止规则，则按相应环境定义处理。

**SAPO。** 第 16 章的 Soft Adaptive Policy Optimization 与第 18 章拓展阅读中的 Search Agent Policy Optimization、Single-Rollout Autoregressive Policy Optimization 是不同工作，不能只凭缩写合并。
