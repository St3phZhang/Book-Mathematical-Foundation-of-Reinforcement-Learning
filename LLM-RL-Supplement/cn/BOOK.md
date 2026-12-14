# 大模型训练中的强化学习：数学原理与算法

《Mathematical Foundations of Reinforcement Learning》独立中文补充教材，第 11—21 章。

中文同步版：2026-12-14，以英文提交 154724aa57f3412eb52a8c7427232c30ad71bbc6 为基准。正文、算例与习题独立编写，经 AI 协助调研与交叉核查，不属于原作者撰写或审定的正式章节。

[分章阅读与代码](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/main/LLM-RL-Supplement/cn) · 仓库版本 `main`。

本文件包含第 11—21 章、全部习题与解题要点，以及附录 A—E：统一符号、算法定位、来源指南、验证说明和选读研究。参考文献编号在每章重新开始。随附实验验证有限策略的数学性质；没有运行真实大模型训练。

<a id="contents"></a>

## 目录

- [第 11 章 从语言建模到序列决策](#chapter-11)
- [第 12 章 从偏好到奖励与 KL 正则化](#chapter-12)
- [第 13 章 从优势估计到 PPO 与 RLHF](#chapter-13)
- [第 14 章 训练流程中的直接偏好优化](#chapter-14)
- [第 15 章 从 REINFORCE 到 RLOO 与 GRPO](#chapter-15)
- [第 16 章 长回答的目标与稳定性](#chapter-16)
- [第 17 章 可验证奖励、过程监督与探索](#chapter-17)
- [第 18 章 多轮工具智能体的强化学习](#chapter-18)
- [第 19 章 行为策略、异步采样与训练系统](#chapter-19)
- [第 20 章 预训练、自训练、强化学习与蒸馏](#chapter-20)
- [第 21 章 从手算到可信的实验结论](#chapter-21)
- [附录 A：统一符号与术语](#notation)
- [附录 B：训练机制与实现阅读指南](#algorithms)
- [附录 C：来源与证据的适用范围](#sources)
- [附录 D：验证与复现说明](#validation)
- [附录 E：选读研究——从普通文本构造强化学习目标](#research-extension)

---

<a id="chapter-11"></a>

<a id="chapter-11--第-11-章-从语言建模到序列决策"></a>

# 第 11 章 从语言建模到序列决策

> 本章接续原书第 1 章介绍的状态、动作与轨迹，以及第 9 章的策略梯度方法。我们将学习如何把语言生成描述为决策问题，区分数据集提供的目标 token 与策略采样的动作，并辨认预训练、监督微调、偏好学习和强化学习各自使用的目标。

<a id="chapter-11--111-动机同一个模型为什么需要几种训练方法"></a>

## 11.1 动机：同一个模型为什么需要几种训练方法？

设任务要求模型描述一条从小网格左上角到右下角的路线。模型可以生成两条成功路线中的任意一条，也可能在到达目标前停止。我们希望模型理解任务，生成合法命令，并在多条路线都合法时选择更受偏好的路线。

这些要求对应不同的学习信号。阅读路线描述可以学习命令与环境之间的关系；模仿示范可以学习回答格式；比较两条路线可以表达偏好；执行生成的路线可以提供成功或失败的奖励。这些过程都可能通过梯度下降更新神经网络，但它们使用的数据分布、目标函数和梯度估计不同。

原书已经介绍了如何优化参数化策略。现在把这个思路用于语言生成：下一 token 的分布成为策略，回答成为动作序列。首先需要辨认每种训练过程中的随机变量。Llama 3、InstructGPT 和 DeepSeek-R1 的技术报告提供了具体的训练流程示例，其阶段及顺序各不相同。[1–3] 我们将借助这些报告确定各种方法在流程中的位置，并在一个可以手算核验的小问题中推导数学原理。

<a id="chapter-11--112-一个文本网格世界"></a>

## 11.2 一个文本网格世界

<a id="chapter-11--1121-环境命令与回答"></a>

### 11.2.1 环境、命令与回答

我们引入一个贯穿本补充教材的四格导航任务。坐标按行、列书写，行号向下增加，列号向右增加。

| 坐标 | 含义 |
|---|---|
| $`(0,0)`$ | 起点 $`S`$ |
| $`(0,1)`$ | 右上格 |
| $`(1,0)`$ | 左下格 |
| $`(1,1)`$ | 目标 $`G`$ |

命令 `R`、`D`、`L`、`U` 分别表示向右、向下、向左、向上移动。尝试越界时，位置保持不变。token `STOP` 结束回答，在本例中充当序列结束 token，即 EOS。生成结束后，验证器执行命令序列：若最终位置为目标，奖励为 1；否则奖励为 0。

目前，模型先生成完整回答，再接收反馈。[第 18 章](#chapter-18)将改为模型执行一个动作、接收一次观测，然后决定下一步。

为了简化计算，先把回答空间限制为三种可能。

| 回答 | 命令序列 | 长度 $`T`$，含 `STOP` | 奖励 $`R(x,y)`$ |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 3 | 1 |
| $`y_B`$ | `D R STOP` | 3 | 1 |
| $`y_C`$ | `R STOP` | 2 | 0 |

这一限制定义了一个有限的教学问题。真实语言模型的词表和回答空间要大得多。下面三个概率仅在这个受限问题中构成完整分布。

<a id="chapter-11--1122-从回答概率到-token-概率"></a>

### 11.2.2 从回答概率到 token 概率

假设回答概率为

```math
\pi(y_A\mid x)=\frac12,\qquad
\pi(y_B\mid x)=\frac14,\qquad
\pi(y_C\mid x)=\frac14.
\qquad\text{(11.1)}
```

先把共享前缀的叶节点概率相加，再计算条件概率，就能恢复 token 策略。例如，

```math
P(R)=P(y_A)+P(y_C)=\tfrac34,\qquad
P(D\mid R)=\frac{P(y_A)}{P(y_A)+P(y_C)}=\tfrac23.
```

对其余前缀使用同一规则，得到下面的 token 策略。

| 已有前缀 | 下一 token 的分布 |
|---|---|
| 空前缀 | $`P(R)=3/4,\ P(D)=1/4`$ |
| `R` | $`P(D)=2/3,\ P(STOP)=1/3`$ |
| `D` | $`P(R)=1`$ |
| `R D` 或 `D R` | $`P(STOP)=1`$ |

例如，$`P(y_A)=(3/4)(2/3)(1)=1/2`$。回答概率等于其路径上各个条件概率的乘积。因此，单个位置的概率不足以确定完整回答出现的可能性。

```mermaid
flowchart TD
    S["空前缀"] -->|"R：3/4"| R["R"]
    S -->|"D：1/4"| D["D"]
    R -->|"D：2/3"| A["R D STOP：奖励 1"]
    R -->|"STOP：1/3"| C["R STOP：奖励 0"]
    D -->|"R：1"| B["D R STOP：奖励 1"]
```

叶节点包含最后的 `STOP` 动作，该动作在两条成功路径上的概率均为 1。后面的公式仍会显式计入终止 token。

<a id="chapter-11--113-把语言模型描述为决策过程"></a>

## 11.3 把语言模型描述为决策过程

设输入采样为 $`x\sim\mathcal D`$，生成的回答为 $`y=(a_1,\ldots,a_T)`$。在第 $`t`$ 步，定义

```math
s_t=(x,a_1,\ldots,a_{t-1}),\qquad
a_t\sim\pi_\theta(\cdot\mid s_t).
\qquad\text{(11.2)}
```

一个动作就是一个 token。状态包含输入和此前已经生成的 token。在这个单轮问题中，生成期间没有外部反馈，因此转移是确定的：把新 token 接在前缀末尾。策略可以由 Transformer 表示，但策略梯度的推导不依赖其内部架构。

给定输入，回答概率及其对数为

```math
\pi_\theta(y\mid x)
=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),\qquad
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(11.3)}
```

假设最多生成 $`H`$ 个动作。生成 EOS 的回答立即结束；达到 $`H`$ 仍未生成 EOS 的前缀则单独记录为截断结果。对这两种情况，式 (11.3) 都只相乘实际采样的动作概率。截断标志由预算规则决定，不能额外虚构一个 EOS 动作并乘上它的概率。由 EOS 终止的结果与截断结果共同构成总概率为 1 的有限样本空间。长度无上限的模型还需要额外条件，例如几乎必然终止。

若任务只在回答完成时给出奖励，可写为

```math
r_t=0\quad(t\lt T),\qquad r_T=R(x,y),\qquad
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k.
\qquad\text{(11.4)}
```

本补充教材始终用 $`r_t`$ 表示执行动作 $`a_t`$ **之后**获得的奖励。原书常把该奖励写作 $`r_{t+1}`$，这只是下标平移。在本章的有限时域例子中，目标是最终成功，因此取 $`\gamma=1`$。此时每个生成位置的回报都等于 $`R(x,y)`$。长回答会给采样和信用分配带来困难。引入 $`\gamma\lt1`$ 还会改变目标，需要单独说明理由。

**回答级与 token 级描述。** 也可以把完整回答 $`y`$ 视为上下文赌博机中的一个动作。这种描述适合讨论 DPO、组基线和回答级 KL 散度。token 级描述则保留了前缀、停止决策、中间价值和过程奖励。当两种描述对应相同的回答分布与终局目标时，它们是一致的。长度归一化、局部裁剪等近似可能使实际实现的更新规则产生差异。

<a id="chapter-11--114-常规预训练与监督微调的目标"></a>

## 11.4 常规预训练与监督微调的目标

第 11.4–11.5 节依次回答两个问题：似然训练拟合哪个数据分布，以及采样得到的奖励如何定义策略梯度。先明确预训练与 SFT 的目标，才能比较两者的训练信号和样本来源。

<a id="chapter-11--1141-数据集提供下一个-token"></a>

### 11.4.1 数据集提供下一个 token

设语料中的文本序列为 $`z=(z_1,\ldots,z_N)`$。常规自回归预训练最小化负对数似然：

```math
\mathcal L_{\mathrm{NTP}}(\theta)
=-\mathbb E_{z\sim\mathcal D_{\mathrm{text}}}
\left[\sum_{t=1}^{N}\log\pi_\theta(z_t\mid z_{\lt t})\right].
\qquad\text{(11.5)}
```

前缀和目标 token 都来自数据集。根据数据中记录的前缀预测下一个 token，称为 *teacher forcing*。模型在某个位置预测出错误 token 时，该预测不会自动替换后续训练前缀中的数据 token。

对固定前缀 $`s`$，设数据分布为 $`p_{\mathrm{data}}(a\mid s)`$。它与模型之间的交叉熵满足

```math
\begin{aligned}
H(p_{\mathrm{data}},\pi_\theta)
&=-\sum_a p_{\mathrm{data}}(a\mid s)\log\pi_\theta(a\mid s)\\
&=H(p_{\mathrm{data}})
+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert\pi_\theta).
\end{aligned}
\qquad\text{(11.6)}
```

数据分布的熵不依赖 $`\theta`$。因此，当模型表达能力足够且优化成功时，最小化交叉熵会拟合数据的条件分布。第 12 章将比较这里的 KL 方向与策略优化中正则项的 KL 方向。

<a id="chapter-11--1142-监督微调改变数据与计分位置"></a>

### 11.4.2 监督微调改变数据与计分位置

监督微调（SFT）使用输入及示范回答 $`(x,y^*)`$。常见目标是

```math
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,y^*)\sim\mathcal D_{\mathrm{demo}}}
\sum_t m_t\log\pi_\theta(y_t^*\mid x,y_{\lt t}^*).
\qquad\text{(11.7)}
```

掩码 $`m_t`$ 指定一个位置是否计入损失。例如，训练过程可以只对助手回答计分，排除用户输入、填充位置以及选定的模板位置。掩码属于训练目标的一部分，必须与数据格式一起明确说明。

常规预训练与 SFT 都使用最大似然。它们的数据来源、任务分布、格式和损失掩码不同。使用 Adam、SGD 或反向传播并不能决定一种训练过程是否属于强化学习。要作出区分，必须检查它的目标和采样过程。

<a id="chapter-11--1143-反例匹配采样标签与最大似然的差异"></a>

### 11.4.3 反例：匹配采样标签与最大似然的差异

假设在同一个固定前缀之后，数据集中 token $`A`$ 的概率为 $`0.7`$，token $`B`$ 的概率为 $`0.3`$。设模型赋予 $`A`$ 的概率为 $`p`$。

最大似然求解

```math
\min_p\ -0.7\log p-0.3\log(1-p).
\qquad\text{(11.8)}
```

当 $`0\lt p\lt1`$ 时，导数为

```math
-\frac{0.7}{p}+\frac{0.3}{1-p}
=\frac{p-0.7}{p(1-p)}.
```

导数在 $`p\lt0.7`$ 时为负，在 $`p>0.7`$ 时为正，因此唯一最小点为 $`p=0.7`$。现在定义另一个实验：模型采样一个 token，数据集独立提供一个 token，两者相同时模型得到奖励 1。期望奖励为

```math
J_{\mathrm{match}}(p)=0.7p+0.3(1-p)=0.3+0.4p.
\qquad\text{(11.9)}
```

这个目标在 $`p=1`$ 时取得最大值。它奖励始终选择频率更高的 token，交叉熵则拟合整个条件分布。

这个例子说明，数据来源不能决定目标函数。接下来推导一种对模型自身采样的回答取期望的更新。第 11.6 节的训练阶段对照将说明相关预训练问题的位置。

<a id="chapter-11--115-从回答奖励推导策略梯度"></a>

## 11.5 从回答奖励推导策略梯度

现在让模型生成自己的回答，并最大化

```math
J(\theta)=\mathbb E_{x\sim\mathcal D}
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
\qquad\text{(11.10)}
```

先假设奖励函数不依赖 $`\theta`$，回答空间有限，且所有需要对其对数求导的概率都为正。对一个固定输入，

```math
\begin{aligned}
\nabla_\theta J_x
&=\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\pi_\theta(y\mid x)
\nabla_\theta\log\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{y\sim\pi_\theta}
\left[R(x,y)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(11.11)}
```

第三行使用 $`\nabla p=p\nabla\log p`$，最后一行使用式 (11.3)。这就是原书第 9 章的 REINFORCE 构造在语言生成中的应用。[4] 奖励不必可微。导航成功或程序通过测试都可以提供离散奖励；求导的对象是策略概率。

对 $`B`$ 个独立的输入与回答样本，可构造估计量

```math
\widehat g=\frac1B\sum_{i=1}^{B}
R(x_i,y_i)\sum_{t=1}^{T_i}\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.12)}
```

自动微分系统可以通过最小化下式得到这一更新：

```math
\widehat{\mathcal L}_{\mathrm{PG}}
=-\frac1B\sum_i\mathrm{sg}[R(x_i,y_i)]
\sum_t\log\pi_\theta(a_{i,t}\mid s_{i,t}),
\qquad\text{(11.13)}
```

其中 $`\mathrm{sg}`$ 表示*停止梯度*：保留数值，但不对产生该数值的计算过程求导。对固定的采样回答，$`\nabla_\theta\widehat{\mathcal L}_{\mathrm{PG}}=-\widehat g`$。因此，对这个样本损失进行梯度下降，会对期望奖励执行一次随机梯度上升。样本损失的数值用于构造更新，其本身并不等于期望回报 $`J`$。

奖励可能显式依赖策略参数，例如 KL 惩罚中包含当前策略的对数概率。此时必须检查总导数，不能假定对每个依赖参数的奖励停止梯度都有效。第 12 章将分析其中有关项的抵消。

<a id="chapter-11--算例-111三个回答的更新方向"></a>

### 算例 11.1：三个回答的更新方向

给三个回答分别设置 logit $`\theta_A,\theta_B,\theta_C`$，并通过 softmax 得到式 (11.1) 的概率。softmax 概率的导数为

```math
\frac{\partial\pi_j}{\partial\theta_i}
=\pi_j(\mathbf1\{i=j\}-\pi_i).
```

代入 $`J=\sum_j\pi_jR_j`$，得到

```math
\frac{\partial J}{\partial\theta_i}
=\sum_jR_j\pi_j(\mathbf1\{i=j\}-\pi_i)
=\pi_iR_i-\pi_i\sum_j\pi_jR_j
=\pi_i(R_i-J).
\qquad\text{(11.14)}
```

这里 $`J=0.5+0.25=0.75`$，因此

```math
\nabla_\theta J=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(11.15)}
```

两个成功回答的 logit 都增大，失败回答的 logit 减小。各分量之和为零。这与给所有 softmax logit 加上同一个常数不会改变概率的性质一致。

再对 token 策略进行参数化。设第一个位置选择 `R` 的概率为 $`p`$，前缀 `R` 后选择 `D` 的概率为 $`q`$，其余动作保持确定。三个叶节点的概率分别为 $`\pi(y_A)=pq`$、$`\pi(y_B)=1-p`$ 和 $`\pi(y_C)=p(1-q)`$。由于只有 $`y_A`$ 和 $`y_B`$ 获得奖励 1，

```math
J(p,q)=pq+(1-p)=1-p(1-q).
\qquad\text{(11.16)}
```

取 $`p=3/4`$、$`q=2/3`$，令 $`p=\sigma(\alpha)`$、$`q=\sigma(\eta)`$。这里 $`\sigma(z)=1/(1+e^{-z})`$ 将无约束 logit 映射为概率，并满足 $`\sigma'(z)=\sigma(z)(1-\sigma(z))`$。由链式法则可得

```math
\frac{\partial J}{\partial\alpha}
=-p(1-p)(1-q)=-\frac1{16},\qquad
\frac{\partial J}{\partial\eta}
=pq(1-q)=\frac16.
\qquad\text{(11.17)}
```

在当前策略下，第一步选择 `D` 总能成功。因此，更新会降低第一步选择 `R` 的概率，同时提高 `R` 后继续选择 `D` 的概率。这两种变化都提高了期望成功率。不同参数化的坐标梯度不同，因此不能直接比较式 (11.15) 与式 (11.17) 的各个分量。

<a id="chapter-11--116-训练流程中各阶段的位置"></a>

## 11.6 训练流程中各阶段的位置

理解一个训练流程，需要回答四个问题：数据从哪里来？可以获得什么反馈？优化哪个目标？如何生成样本并更新参数？

| 阶段或方法 | 典型数据或反馈 | 主要目标 | 与 RL 的关系 |
|---|---|---|---|
| 常规预训练与持续预训练 | 原始文本中的下一 token | 交叉熵或最大似然 | 通常属于自监督学习 |
| SFT 与冷启动示范 | 指令与高质量回答 | 回答 token 的负对数似然 | 通常属于监督学习 |
| 奖励建模 | 人类或 AI 的比较 | 预测比较结果 | 训练一个可能供 RL 使用的反馈模型 |
| 基于 PPO 的 RLHF | 由策略生成、奖励模型评分的回答 | 正则化的期望奖励 | 直接优化策略 |
| 直接偏好优化 | 偏好回答与非偏好回答 | 拟合相对于策略的偏好分数 | 与正则化奖励最大化有关；原始离线 DPO 没有轨迹采样与策略梯度循环 |
| 使用可验证奖励的 RL，即 RLVR | 由验证器评分的生成回答 | 期望任务奖励 | 属于奖励类别；策略优化器需要另行选择 |
| 工具使用与多轮智能体 RL | 动作、观测和轨迹奖励 | 期望交互回报 | 需要处理历史以及跨轮次信用分配 |
| 筛选、自训练与蒸馏 | 筛选后的回答或教师分布 | 加权似然或分布匹配 | 可以与 RL 交替进行；每次更新都有自己的目标 |

这些机制可以按不同顺序组合。对照已公开的训练方案，可以具体看出这些区别。

| 已公开的模型 | 与本章相关的后训练安排 | 该示例说明什么 |
|---|---|---|
| InstructGPT | 示范 SFT → 比较式奖励模型 → PPO；PPO-ptx 还混入预训练似然目标 [2] | 学习评估器与优化策略是两个独立步骤 |
| Llama 3 | 在不断更新的数据上，反复进行按奖励排序的筛选、SFT 和 DPO [1] | DPO 可以与用于流程中其他环节的奖励模型并存 |
| Llama 4 | 轻量 SFT → 在线 RL → 轻量 DPO [5] | 偏好拟合与在线奖励优化可以用于不同阶段 |
| DeepSeek-R1 | 冷启动 SFT、推理 RL、筛选数据后的 SFT，以及随后混合任务的 RL 阶段 [3] | 成功的 RL 输出可以成为下一阶段的监督数据 |

R1-Zero 实验省略了冷启动 SFT 阶段，但这并不构成适用于所有 RL 训练起点的通用方案。[3] 第 20 章将详细还原 R1 的数据与检查点依赖。本章只确定数学接口的位置。

实际采用了什么方法与其数学细节是否公开，是两个不同的问题。Llama 4 的官方说明确认使用了在线 RL，但没有说明具体优化器。[5] 当闭源模型报告提到“推理 RL”时，也需要作出同样区分。我们将推导必要细节已经公开的方法，避免用熟悉的算法名称指代尚未公开的实现。

```mermaid
flowchart TD
    A["文本与预训练"] --> B["基础模型"]
    B --> C["SFT 或冷启动"]
    C --> D["偏好数据"]
    D --> E["奖励建模与 PPO"]
    D --> J["直接偏好优化"]
    C --> F["可验证任务与环境"]
    B --> F
    F --> G["RLVR 或多轮策略优化"]
    E --> H["评估与数据筛选"]
    J --> H
    G --> H
    H --> I["蒸馏或下一轮训练"]
    I --> C
```

一条边表示一种可能的数据或模型依赖关系。主路径以常规预训练为起点。针对原始文本持续训练的 RL 目标仍属于研究边界，第 20 章将作简要介绍，附录 E 提供可选的进一步讨论；它们并非图中必需的额外阶段。

<a id="chapter-11--117-从数学式到训练张量"></a>

## 11.7 从数学式到训练张量

<a id="chapter-11--1171-哪些-token-属于动作"></a>

### 11.7.1 哪些 token 属于动作？

提示词 token 构成策略的条件，但它们由用户或数据集提供，不能自动计入模型回答动作的对数概率。同样，多轮任务中的工具输出由环境提供。策略梯度对模型实际生成的动作求和。一个 token 出现在训练张量中，并不能证明它是策略动作。

EOS 也是一次生成决策。将它从回答概率中去掉，可能丢失关于何时停止的学习信号。填充 token 用于对齐张量，不代表动作，因此必须排除。

<a id="chapter-11--1172-把求和改为平均会改变什么"></a>

### 11.7.2 把求和改为平均会改变什么？

对一个回答，式 (11.11) 包含各动作对数概率梯度的**和**。若改为在每条回答内取平均，得到

```math
\frac1B\sum_i R_i\frac1{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.18)}
```

在回答空间固定、终局奖励不依赖参数的条件下，这是目标 $`\mathbb E[R(x,y)/T(y)]`$ 的得分函数估计量。它通常与式 (11.12) 不同。较长回答中的每个位置会得到更小的系数。

另一种常见做法是除以批次中的有效 token 总数。对一个固定批次，这相当于给未归一化梯度乘上一个共享标量。跨批次看，这个标量会随随机的回答长度变化，因此可能影响有效步长和样本的统计权重。第 16 章将在推理优化中分析这些选择。

<a id="chapter-11--算法-111基本的回答级-reinforce"></a>

### 算法 11.1：基本的回答级 REINFORCE

```text
输入：提示词分布 D，策略 πθ，奖励 R，有限生成预算 H。
目标：增大 E[R(x,y)]，不加入 KL 惩罚或价值模型。

重复：
    从 D 采样一批提示词 x。
    使用当前策略 πθ 生成回答 y。
    记录所有生成 token 及其终止状态。
    计算每条回答的 R(x,y)。
    在生成位置计算 log πθ(a_t | x,a_<t)。
    排除提示词和填充位置。
    L ← -mean_over_responses[
             stop_gradient(R) × sum_over_generated_positions(log πθ)
         ]。
    对 θ 执行一次梯度下降，然后丢弃这些轨迹。
```

生成策略必须与求梯度时的策略相同。缓存轨迹、在同一批回答上反复更新，或者通过温度与 top $`p`$ 采样改变采样分布，都需要进一步分析。第 13 章和第 19 章将分别讨论局部策略更新与行为策略校正。

<a id="chapter-11--118-问答"></a>

## 11.8 问答

**Q1：预训练也偏向正确 token，为什么通常不称为 RL？**

最大似然可以有不同的奖励或控制解释，但仍需考察实际训练规则。常规下一 token 预测使用数据集提供的前缀和标签，对交叉熵求导。式 (11.10) 则对策略采样的回答取期望。式 (11.8) 与式 (11.9) 表明，两种目标可能具有不同的最优解。

**Q2：生成过程具有序列性，是否意味着每种语言模型训练方法都在优化 MDP 目标？**

生成过程可以建模为序列决策，训练仍可能使用模仿、偏好分类或其他准则。模型的表示形式与训练目标应分别描述。

**Q3：如果只给最终答案评分，较早的 token 是否就得不到梯度？**

式 (11.11) 对完整回答的对数概率求导，每个由策略生成的 token 都可以获得学习信号。困难在于方差和信用分配：单个终局分数无法识别每个 token 的贡献。

**Q4：完整文本前缀是否总是智能体的完整状态？**

对本章定义的生成问题，它已经足够。工具环境可能包含隐藏状态，上下文窗口也可能省略部分历史。第 18 章将区分环境状态与智能体可见的历史。

<a id="chapter-11--119-习题与解题要点"></a>

## 11.9 习题与解题要点

**习题 11.1。** 将式 (11.1) 的概率改为 $`(0.2,0.5,0.3)`$。构造与之相符的前缀概率，并计算成功率。

**解题要点。** 第一个位置有 $`P(R)=0.5`$、$`P(D)=0.5`$。在 `R` 之后，$`P(D)=0.2/0.5=0.4`$、$`P(STOP)=0.6`$。其余动作保持确定。成功率为 $`0.2+0.5=0.7`$。

**习题 11.2。** 对 softmax 概率证明式 (11.14)，并解释三个梯度分量之和为什么为零。

**解题要点。** 将 $`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$ 代入 $`J=\sum_j\pi_jR_j`$ 的导数，得到 $`\pi_i(R_i-J)`$。对 $`i`$ 求和得到 $`J-J\sum_i\pi_i=0`$。

**习题 11.3。** 两条回答的奖励都为 1，长度分别为 2 和 10。如果两条回答中各有一个位置的得分函数梯度相同，按回答长度取平均时，这两个位置的系数如何比较？这是否足以证明较短回答的总概率一定增加得更多？

**解题要点。** 系数相差 5 倍。这不能确定完整回答概率的变化。位置数量、各位置得分函数梯度的方向以及参数共享也会影响更新。

**习题 11.4。** 将式 (11.9) 的数据概率改为 $`(q,1-q)`$。分别求交叉熵目标与匹配奖励目标的最优 $`p`$。

**解题要点。** 交叉熵在 $`p=q`$ 时最小。匹配奖励为 $`1-q+p(2q-1)`$，因此当 $`q>1/2`$ 时最优解为 $`p=1`$，当 $`q\lt1/2`$ 时最优解为 $`p=0`$；当 $`q=1/2`$ 时，每个 $`p`$ 都是最优解。匹配奖励无法使报告真实分布成为唯一最优选择，因此不属于严格适当评分规则。

<a id="chapter-11--参考文献"></a>

## 参考文献

1. Grattafiori et al. *The Llama 3 Herd of Models*. 2024；核对版本：arXiv v3，2024 年 11 月 23 日。第 3–4 节介绍预训练与后训练。[论文](https://arxiv.org/abs/2407.21783v3)。
2. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022；核对版本：arXiv v1，2022 年 3 月 4 日。第 3 节与图 2 介绍示范、奖励模型和策略优化阶段。[论文](https://arxiv.org/abs/2203.02155v1)。
3. DeepSeek-AI et al. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 首次发表于 2025 年；核对版本：arXiv v2，2026 年 1 月 4 日。用于区分 R1-Zero、冷启动 R1 与蒸馏。[论文](https://arxiv.org/abs/2501.12948v2)。
4. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. *Machine Learning* 8, 229–256, 1992。REINFORCE 的原始论文。[已发表文章](https://doi.org/10.1007/BF00992696)。
5. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025。“Post-training our new models”部分记录了轻量 SFT、在线 RL、轻量 DPO 的顺序，但没有公开具名的 RL 优化器。[官方文章](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)。

本章的网格、概率表与数值推导均为本补充教材原创的教学构造，并非大语言模型训练中报告的实验结果。

---

[目录](#contents) · [下一章：奖励建模与 KL 正则化](#chapter-12)

---

<a id="chapter-12"></a>

<a id="chapter-12--第-12-章-从偏好到奖励与-kl-正则化"></a>

# 第 12 章 从偏好到奖励与 KL 正则化

> 本章接续第 11 章的策略表示，以及原书第 2–3 章的价值函数与 Bellman 方程。我们将把回答比较转化为可训练的奖励模型，解释参考策略的作用，推导 KL 正则化的最优回答分布，并将这一结果连接到逐 token 决策。

<a id="chapter-12--121-为什么需要另一个评价标准"></a>

## 12.1 为什么需要另一个评价标准？

第 11 章将回答概率写为

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad s_t=(x,a_{\lt t}).
```

监督微调给定一个目标回答，并提高它的概率。任务还可能提供另一类信息：两个回答都合法，但其中一个更受偏好。在四格导航任务中，`R D STOP` 与 `D R STOP` 都能到达目标。用户可能由于路线约束而更偏好前者。这样的比较没有指定每个位置唯一正确的 token。

我们保留三个回答，同时引入新的奖励。

| 回答 | 命令 | 基础任务是否成功 | 本章的路线偏好奖励 |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 1 | 2 |
| $`y_B`$ | `D R STOP` | 1 | 1 |
| $`y_C`$ | `R STOP` | 0 | 0 |

最后一列定义了教学奖励 $`R=(2,1,0)`$，替代第 11 章的成功奖励 $`(1,1,0)`$。这一变化使我们能够区分完成任务与采用更受偏好的方式完成任务。后面的数值结果适用于这个有限候选集。

本章将回答两个问题。

1. 能否利用回答比较学习一个描述偏好的标量函数 $`r_\psi(x,y)`$？
2. 学到这个函数以后，策略是否应无限制地提高高分回答的概率？

第一个问题引出奖励建模，第二个问题引出 KL 正则化。RLHF 流程将这两个部分与策略优化连接起来；InstructGPT 提供了一个有公开记录的实例。[1]

这种分工有更早的研究基础：Christiano 等人从行为片段的比较中学习奖励，Stiennon 等人将比较、奖励学习、策略训练这一流程用于语言摘要。[3,14] 这些例子说明了学习信号的来源，并未将人类偏好视为完全无误的任务奖励。

<a id="chapter-12--122-bradleyterry-偏好模型"></a>

## 12.2 Bradley–Terry 偏好模型

<a id="chapter-12--1221-从分数差到比较概率"></a>

### 12.2.1 从分数差到比较概率

设 $`y_1`$ 与 $`y_2`$ 是对同一输入 $`x`$ 的两个回答。一个常用模型假设，偏好 $`y_1`$ 的对数几率等于两个回答的分数差：

```math
\log\frac{P(y_1\succ y_2\mid x)}{1-P(y_1\succ y_2\mid x)}
=r_\psi(x,y_1)-r_\psi(x,y_2).
\qquad\text{(12.1)}
```

这里 $`y_1\succ y_2`$ 表示标注者偏好 $`y_1`$。将该概率记为 $`p`$，分数差记为 $`d`$，则

```math
\frac{p}{1-p}=e^d,\qquad
p=\frac{e^d}{1+e^d}=\sigma(d),
```

其中 $`\sigma(d)=1/(1+e^{-d})`$。因此，

```math
P_\psi(y_1\succ y_2\mid x)
=\sigma\big(r_\psi(x,y_1)-r_\psi(x,y_2)\big).
\qquad\text{(12.2)}
```

这就是 Bradley–Terry 模型在回答比较中的应用。[6] 在其以正数表示实力的经典参数化中，令实力参数为 $`w_i=e^{r_i}`$，就有 $`P(i\succ j)=w_i/(w_i+w_j)`$，与上式相同。

式 (12.2) 是统计假设，不能作为人类偏好的定义。它允许不同标注者持不同意见，也允许重复比较产生不同结果。对分数 $`(2,1,0)`$，

```math
P(y_A\succ y_B)=\sigma(1)\approx0.7311,\qquad
P(y_A\succ y_C)=\sigma(2)\approx0.8808.
```

分数更高的回答不必在每次比较中获胜。分数差越大，模型给出的获胜概率就越接近 1。

<a id="chapter-12--1222-从最大似然到训练损失"></a>

### 12.2.2 从最大似然到训练损失

将一次比较表示为 $`(x,y_w,y_l)`$，其中 $`y_w`$ 是偏好回答，$`y_l`$ 是非偏好回答。在观测相互独立的条件下，似然等于各次比较概率的乘积。取负对数并除以观测数量，得到

```math
L_{\mathrm{RM}}(\psi)
=-\frac1N\sum_{i=1}^{N}
\log\sigma\big(r_\psi(x_i,y_{w,i})-r_\psi(x_i,y_{l,i})\big).
\qquad\text{(12.3)}
```

这是监督学习损失。训练奖励模型本身不需要策略梯度。对于可微的 $`r_\psi`$，可以使用原书第 6 章介绍的随机梯度方法进行训练。

对单次比较，令 $`d=r_\psi(x,y_w)-r_\psi(x,y_l)`$，则

```math
\ell(d)=\log(1+e^{-d}),\qquad
\frac{d\ell}{dd}=\sigma(d)-1.
\qquad\text{(12.4)}
```

若 $`d`$ 较小或为负，模型还不能很好地解释该比较，更新会较强地提高分数差。若 $`d`$ 已经很大，同一次观测产生的梯度就会变小。实现时可以用 `softplus(-d)` 计算损失，避免直接对很大的数取指数。

**算例 12.1：由重复比较推断分数差。** 假设 $`y_A`$ 与 $`y_B`$ 比较 10 次，其中 $`y_A`$ 获胜 8 次。令 $`p=\sigma(d)`$，经验负对数似然为

```math
\ell(d)=-8\log\sigma(d)-2\log(1-\sigma(d)).
```

其导数为 $`10\sigma(d)-8`$，因此最优解满足

```math
\sigma(d^*)=0.8,\qquad
d^*=\log\frac{0.8}{0.2}=\log4\approx1.3863.
```

如果 $`y_A`$ 在 10 次比较中全部获胜，无正则的似然会随 $`d\to+\infty`$ 持续改善，不存在有限的最优分数差。有限数据中的一致判断，并不能证明潜在分数差为无穷大。仍需考虑有限采样与过拟合。

<a id="chapter-12--1223-比较数据能够识别什么"></a>

### 12.2.3 比较数据能够识别什么？

对任意仅依赖输入的函数 $`c(x)`$，将奖励替换为

```math
\widetilde r_\psi(x,y)=r_\psi(x,y)+c(x)
```

不会改变同一输入下的任何分数差。因此，偏好数据无法确定奖励的绝对零点。如果回答比较图不连通，不同连通分量之间的相对偏移也无法识别。

奖励尺度则不同。将 sigmoid 温度固定为 1 时，给分数乘上一个常数通常会改变比较概率。如果改为 $`\sigma((r_1-r_2)/\tau)`$，并同时学习 $`\tau`$，分数尺度与温度就会相互混淆。

标量分数也无法表示所有可能的偏好。假设真实的成对比较概率满足

```math
P(A\succ B)>\tfrac12,\qquad
P(B\succ C)>\tfrac12,\qquad
P(C\succ A)>\tfrac12.
```

式 (12.2) 将要求 $`r_A>r_B`$、$`r_B>r_C`$ 且 $`r_C>r_A`$，这构成矛盾。增大奖励网络规模不能消除这一限制。标注群体之间的冲突、变化的评价标准或循环偏好，可能需要更丰富的反馈模型。

<a id="chapter-12--123-奖励模型与价值模型"></a>

## 12.3 奖励模型与价值模型

critic 也会输出一个数值，但它回答的问题与奖励模型不同。

| 对象 | 输入与输出 | 回答的问题 | 典型训练信号 |
|---|---|---|---|
| 奖励模型 $`r_\psi(x,y)`$ | 输入与完整回答 $`\to`$ 分数 | 这个回答在多大程度上满足评价标准？ | 人类或 AI 的比较与评分 |
| 价值模型 $`V_\phi(s_t)`$ | 当前前缀 $`\to`$ 期望剩余回报 | 策略从这个前缀继续生成，预期会获得多少回报？ | 采样轨迹的回报或 TD 目标 |
| 策略 $`\pi_\theta(a_t\mid s_t)`$ | 当前前缀 $`\to`$ token 分布 | 下一步应采取哪个动作？ | 策略优化目标 |

奖励模型可以在一轮策略训练中保持冻结。价值模型通常需要跟随策略变化：随着策略改进，同一前缀的期望回报也可能提高。一个模型即使能够准确排列完整回答的优劣，也不自动成为未完成前缀的准确价值估计器。

本补充教材统一用 $`\theta`$ 表示策略参数，$`\psi`$ 表示奖励模型参数，$`\phi`$ 表示价值模型参数。

<a id="chapter-12--124-为什么加入-kl-惩罚"></a>

## 12.4 为什么加入 KL 惩罚？

若只最大化 $`\mathbb E_{y\sim\pi}[r_\psi(x,y)]`$，有限回答集上的最优分布会把全部概率放在分数最高的回答上。对真实语言任务，学到的奖励只是基于有限数据的近似，优化可能将概率集中到它的错误上。奖励过度优化的实证研究展示了这种失效方式；其中的具体缩放规律依赖实验设置。[8]

一种方法是固定参考策略 $`\pi_{\mathrm{ref}}`$，并优化

```math
J_\beta(\pi)
=\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}R(x,y)
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)
\right],\quad\beta>0.
\qquad\text{(12.5)}
```

奖励 $`R`$ 可以由冻结的奖励模型或验证器给出。KL 的方向由公式明确指定：在当前策略下取期望，分母为参考策略。

对固定输入，

```math
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
=\sum_y\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
```

若某个回答的参考概率为零、当前概率为正，KL 就为无穷大。因此必须明确支持集。下面的推导假设回答集有限、参考概率严格为正、奖励有限。无限回答空间还需要额外条件，包括配分函数有限。

式 (12.5) 也可以通过对奖励最大化施加 KL 约束，写出拉格朗日函数得到。不过，选定一个固定 $`\beta`$，本身并不等于求解了某个指定约束阈值的对偶问题。

<a id="chapter-12--1241-推导最优策略"></a>

### 12.4.1 推导最优策略

暂时省略 $`x`$，记 $`p_y=\pi(y\mid x)`$、$`q_y=\pi_{\mathrm{ref}}(y\mid x)`$。我们要求解

```math
\max_{p_y\ge0,\ \sum_y p_y=1}
\left[\sum_y p_yR_y-\beta\sum_y p_y\log\frac{p_y}{q_y}\right].
\qquad\text{(12.6)}
```

为归一化约束引入乘子 $`\alpha`$：

```math
\mathcal F(p,\alpha)=\sum_y p_yR_y
-\beta\sum_y p_y\log\frac{p_y}{q_y}
+\alpha\left(\sum_y p_y-1\right).
```

在内部驻点处，

```math
R_y-\beta\left(\log\frac{p_y}{q_y}+1\right)+\alpha=0.
```

整理可得 $`p_y=q_y\exp(R_y/\beta)\exp(\alpha/\beta-1)`$。最后一个因子对所有回答相同，因此归一化得到

```math
\boxed{
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta)}{Z(x)},
\quad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta).
}
\qquad\text{(12.7)}
```

上述假设保证式 (12.7) 中每个概率都为正，与内部点的计算一致。下面的选读论证将证明全局最优性，也涵盖与边界分布的比较。该结果讨论在全部回答分布上进行的优化。[2] 受限的神经网络模型族可能无法精确表示 $`\pi^*`$，梯度优化也未必能找到该模型族中的最优成员。

---

**选读：用 KL 散度非负性证明全局最优性**

由式 (12.7)，有 $`\log\pi^*(y)=\log q_y+R_y/\beta-\log Z`$。因此，

```math
\begin{aligned}
\beta D_{\mathrm{KL}}(p\|p^*)
&=\beta\sum_y p_y\log\frac{p_y}{q_y}
-\sum_y p_yR_y+\beta\log Z,\\
J_\beta(p)&=\beta\log Z-\beta D_{\mathrm{KL}}(p\|p^*).
\end{aligned}
```

KL 散度非负，在给定的有限支持集假设下，仅当 $`p=p^*`$ 时为零。因此式 (12.7) 是唯一最优解，最优目标值为 $`\beta\log Z`$。

---

<a id="chapter-12--1242-数值计算"></a>

### 12.4.2 数值计算

取参考概率 $`(0.5,0.25,0.25)`$、奖励 $`(2,1,0)`$，并令 $`\beta=1`$。未归一化权重为

```math
(0.5e^2,\ 0.25e,\ 0.25)
\approx(3.694528,\ 0.679570,\ 0.250000).
```

其和为 $`Z\approx4.624099`$，得到

```math
\pi^*\approx(0.798973,\ 0.146963,\ 0.054065).
```

进一步计算可得

```math
\mathbb E_{\pi^*}R\approx1.744908,\quad
D_{\mathrm{KL}}(\pi^*\|\pi_{\mathrm{ref}})\approx0.213627,\quad
J_1(\pi^*)\approx1.531281=\log Z.
```

参考策略的目标值为 $`0.5\times2+0.25\times1=1.25`$。将全部概率集中于 $`y_A`$ 的策略获得奖励 2，但其 KL 为 $`\log2`$，因此正则化目标值约为 $`1.306853`$，低于 $`1.531281`$。最优解在奖励与改变分布的代价之间取得平衡。

由式 (12.7) 可以直接得到三个性质。

1. 给所有奖励加上相同的 $`c(x)`$，会使各分子与 $`Z(x)`$ 同乘 $`e^{c(x)/\beta}`$，策略保持不变。
2. 将奖励和 $`\beta`$ 同乘一个正数，策略保持不变。因此，奖励归一化与 KL 系数需要一起解释。
3. 当 $`\beta\to\infty`$ 时，策略趋向参考策略；当 $`\beta\to0^+`$ 时，概率集中于奖励最大的回答。若多个回答并列最优，极限下它们的相对概率遵循参考分布。

<a id="chapter-12--125-从回答级-kl-到-token-级惩罚"></a>

## 12.5 从回答级 KL 到 token 级惩罚

由自回归分解可得

```math
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=\sum_{t=1}^{T}
\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(12.8)}
```

将第 $`t`$ 项记为 $`k_t`$。对当前策略生成的回答取期望，得到 KL 的链式法则：

```math
\begin{aligned}
D_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\|\pi_{\mathrm{ref}}(y\mid x)\big)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_t k_t\right]\\
&=\sum_{t=1}^{H}\sum_s d_{\theta,t}(s\mid x)
D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)\big).
\end{aligned}
\qquad\text{(12.9)}
```

这里 $`d_{\theta,t}(s\mid x)=P_{\pi_\theta}(T\ge t,s_t=s\mid x)`$ 表示生成尚未结束且前缀为 $`s`$ 的概率。对 $`s`$ 求和得到 $`P(T\ge t\mid x)`$，其值可能小于 1。式 (12.9) 使用有限时域，计入生成的 EOS 动作，并将终止后的所有项视为零。两个策略对截断使用相同的确定性预算规则。

前缀权重由当前策略诱导。若直接对另一行为策略产生的样本取平均而不作校正，通常无法得到当前策略回答级 KL 的无偏估计。

**在网格上核验链式法则。** 保留参考分布 $`(0.5,0.25,0.25)`$，考虑当前策略 $`(0.6,0.25,0.15)`$。两者第一步选择 `R` 的概率都是 $`0.75`$，因此根节点的 KL 为零。在 `R` 之后，当前策略选择 `D` 和 `STOP` 的概率为 $`(0.8,0.2)`$，参考概率为 $`(2/3,1/3)`$。其余决策均为确定性的。因此，

```math
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=0.75\left[0.8\log\frac{0.8}{2/3}
+0.2\log\frac{0.2}{1/3}\right]
\approx0.032769.
```

直接在回答层面计算，得到 $`0.6\log(0.6/0.5)+0.25\log1+0.15\log(0.15/0.25)`$，数值相同。系数 $`0.75`$ 不可省略：只有到达前缀 `R` 时，才会产生该前缀处的条件 KL 代价。第 13 章和第 14 章将用不同更新目标考察同一个候选策略。

**样本值可以为负。** 如果一个采样 token 的当前概率小于参考概率，那么 $`k_t\lt0`$。这不违反 KL 的非负性；非负性是对正确加权的期望而言的。

对终局任务奖励，定义

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}R(x,y)-\beta k_t.
\qquad\text{(12.10)}
```

当 $`\gamma=1`$ 时，轨迹回报为 $`R(x,y)-\beta\sum_tk_t`$。第 13 章将使用这些逐步奖励估计优势。该惩罚改变了优化目标，无法保证奖励模型始终可靠。

---

**选读：对采样奖励依赖策略的目标求导**

固定 $`x`$、任务奖励 $`R`$ 和参考策略。令 $`k_\theta(y)=\log(\pi_\theta(y)/\pi_{\mathrm{ref}}(y))`$，同时对采样分布与被积函数求导，得到

```math
\begin{aligned}
\nabla_\theta J_\beta
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
-\beta\nabla_\theta\log\pi_\theta(y)
\right]\\
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
\right].
\end{aligned}
```

最后一步使用了 $`\mathbb E_{\pi_\theta}\nabla\log\pi_\theta =\nabla\sum_y\pi_\theta(y)=0`$。因此，在采样分布匹配的同策略（on-policy）采样下，得分函数估计量可以对采样得到的正则化回报停止梯度，同时仍然估计上述梯度。

这一抵消依赖于任务奖励和参考策略冻结、期望分布正确，以及求导操作有效。它不能证明对任意依赖参数的奖励停止梯度都合理。在固定的一批旧回答上反复优化，需要使用第 13 章引入的局部替代目标。

---

<a id="chapter-12--126-kl-正则化的-bellman-方程"></a>

## 12.6 KL 正则化的 Bellman 方程

式 (12.7) 很简洁，但对真实语言模型枚举全部回答并不可行。与原书第 2–3 章一样，我们可以将当前动作与后续价值分开。

考虑有限时域，将剩余时间计入状态，并令终止状态的价值为零。定义

```math
Q^*(s,a)=r^{\mathrm{task}}(s,a)+\mathbb E_{s'\mid s,a}[V^*(s')].
\qquad\text{(12.11)}
```

在状态 $`s`$，最优价值满足

```math
V^*(s)=\max_{p(\cdot)}\left\{
\sum_a p(a)Q^*(s,a)
-\beta\sum_a p(a)\log\frac{p(a)}{\pi_{\mathrm{ref}}(a\mid s)}
\right\}.
```

这与式 (12.6) 形式相同。将回答换成动作、奖励换成动作价值，得到

```math
\boxed{
V^*(s)=\beta\log\sum_a\pi_{\mathrm{ref}}(a\mid s)e^{Q^*(s,a)/\beta},
\quad
\pi^*(a\mid s)=\pi_{\mathrm{ref}}(a\mid s)e^{(Q^*(s,a)-V^*(s))/\beta}.
}
\qquad\text{(12.12)}
```

式 (12.11)–(12.12) 是该设置下的 soft Bellman 最优方程。[7] 普通 Bellman 最优方程取最大的动作价值，KL 正则化则将这个最大值替换为参考分布加权的 log-sum-exp。这里的有限时域、无折扣推导，是本补充教材对正则化动态规划原理的具体应用。

**算例 12.2：在前缀树上恢复同一个最优分布。** 回答级参考概率为 $`(0.5,0.25,0.25)`$。因此，第一步选择 `R` 的参考概率为 $`0.75`$，选择 `D` 的参考概率为 $`0.25`$。在 `R` 之后，选择 `D` 和 `STOP` 的参考概率分别为 $`2/3`$ 和 $`1/3`$。其余后续动作均为确定性的。

令 $`\beta=1`$。在前缀 `R` 之后，继续选择 `D` 最终得到奖励 2，停止则得到 0。因此，

```math
V^*(R)=\log\left(\tfrac23e^2+\tfrac13e^0\right)\approx1.660011.
```

在前缀 `D` 之后，唯一路径到达 $`y_B`$，所以 $`V^*(D)=1`$。在根节点，

```math
\pi^*(R)=
\frac{0.75e^{1.660011}}{0.75e^{1.660011}+0.25e^1}
\approx0.853037.
```

此外，$`\pi^*(D\mid R)\approx0.936621`$。因此，

```math
\pi^*(y_A)=0.853037\times0.936621\approx0.798973,
```

这与回答级解式 (12.7) 一致。

这棵树的前缀转移是确定的。与随机环境交互的智能体无法选择环境的转移概率。因此，通常不能将任意完整环境轨迹视为可自由选择的回答，再对它们应用式 (12.7)。第 18 章将建立相应的交互模型。

<a id="chapter-12--127-反馈来自-ai-时会改变什么"></a>

## 12.7 反馈来自 AI 时，会改变什么？

RLHF 中的 H 表示人类反馈。如果比较由另一个模型提供，仍可用相同的损失式 (12.3) 训练奖励模型，并用相同的目标式 (12.5) 训练策略。这是基于 AI 反馈的强化学习（RLAIF）的一种形式。

<a id="chapter-12--1271-已公开的训练应用"></a>

### 12.7.1 已公开的训练应用

Constitutional AI 首先构造依据原则修订的回答，用于监督学习；随后利用 AI 比较训练偏好模型，再用于 RL。[4] Anthropic 明确记录了该方法在 Claude 中的应用。[12] 原始方案还包含来自人类的有用性比较。替换无害性标签，并未消除人类在宪法原则及其余反馈上的选择。

OpenAI 的 deliberative alignment 提供了另一个具体应用：先通过合成样例和 SFT 教授依据规范进行推理，再用知晓规范的奖励模型指导 o 系列的 RL。[11] 监督更新提高给定推理与回答样例的似然；RL 更新评估策略自身采样的结果。规范同时影响数据和奖励，但两者仍对应不同的学习规则。

Gemini 2.5 公开记录了人类偏好奖励模型，以及一个通过提示词按评分细则评分的 Critic，还使用了可验证奖励和生成式模型奖励。[10] 这里的 *Critic* 指回答评估器，未必是第 12.3 节中的价值函数。这类生成式评估器可以直接给出判定，也可以为学得的奖励模型或 DPO 提供比较数据。[5] 使用了这类评估器，并不能确定具体的策略优化器。

<a id="chapter-12--1272-从生成的判断到奖励"></a>

### 12.7.2 从生成的判断到奖励

为网格任务考虑一个新的教学目标：到达目标，并清楚地解释路线。设 $`e`$ 是网格模拟器生成的执行记录，$`u`$ 给出解释的评分细则。评估器接收 $`(x,y,e,u)`$，可以先生成评述 $`c`$，再给出二元判定 $`v`$。一个有界分数为

```math
p_\psi(x,y,e,u)
=\sum_c q_\psi(c\mid x,y,e,u)
q_\psi(v=\mathrm{yes}\mid x,y,e,u,c).
\qquad\text{(12.13)}
```

这是将生成的评述边缘化后，评估器给出肯定判定的概率。它并不自动等于回答确实优良的概率。可以采样多份评述，对各自的条件判定概率取平均来估计这个量；也可以对采样出的二元判定取平均。两种估计方式都会增加评估成本，平均仍无法消除相关的系统性错误。

仅对本例，选择

```math
R_{\mathrm{mix}}(x,y)=R_{\mathrm{exec}}(x,y)+0.25p_\psi(x,y,e,u).
\qquad\text{(12.14)}
```

该公式及其系数是本教材的教学设计，未用于描述 Gemini 尚未公开的混合规则。

| 回答动作 | 独立执行奖励 | 评估器的解释分数 | 混合奖励 |
|---|---:|---:|---:|
| $`y_A`$：`R D STOP`，附有清晰解释 | 1 | 0.8 | 1.20 |
| $`y_B`$：`D R STOP`，解释较不清晰 | 1 | 0.6 | 1.15 |
| $`y_C`$：`R STOP`，附有看似可信但错误的成功声明 | 0 | 0.9 | 0.225 |

对 $`y_C`$ 的错误判断说明，评估器输出与执行证据需要保持区分。在给定分数范围内，解释项无法超过一个单位的执行成功奖励。这种保护依赖正确的执行检查与选定的权重，不能证明奖励普遍可靠。

这里有两种不同的训练接口。一种是冻结评估器，将 $`R_{\mathrm{mix}}`$ 作为式 (12.5) 的终局奖励；另一种是依据声明的规则比较候选回答，保存偏好对，供式 (12.3) 或第 14 章使用。标量分数不会自动成为经过校准的 Bradley–Terry logit，将分数转成明确胜负的偏好对也会丢失不确定性。平局和无效判断需要明确处理。环境记录必须由检查器提供；回答自行声称通过了测试，不能提供同等证据。

<a id="chapter-12--1273-条件与限制"></a>

### 12.7.3 条件与限制

评判模型只能看到提供给它的证据。连贯的评述无法确认隐藏事实、执行未运行的测试，也无法证明每个中间推理步骤。AI 判断还可能受到展示顺序与冗长程度的影响。[5,9] 有用的控制措施包括交换回答对的顺序，用独立的人类评审或程序测试检查当前策略输出，以及将评判模型错误与策略奖励分开跟踪。第 21 章将展开评估循环。

已有公开实现的方法未必需要各占一个独立章节。Gemma 3 报告使用了基于改进版 BOND、WARM 和 WARP 的 RL，并结合人类、代码执行和数学反馈。[13] WARM 涉及奖励模型权重的平均，WARP 涉及奖励优化后的策略权重；这些对象与式 (12.13) 中取平均的判定不同。该报告说明了这些方法在其方案中的作用，但未公开所有修改。这里将其保留为反馈与训练组合的一个代表性应用。第 20 章将解释共同的筛选和蒸馏原理，不再逐一复现这三个额外算法。

<a id="chapter-12--128-算法从比较构造奖励"></a>

## 12.8 算法：从比较构造奖励

下面的算法涵盖奖励模型训练与正则化采样奖励。策略优化留到下一章。

```text
算法 12.1  偏好数据与 KL 正则化奖励

输入：偏好数据 D_pref，奖励参数 ψ，
      参考策略 π_ref，系数 β > 0。
目标：得到冻结的回答奖励，以及采样轨迹中的逐步奖励。

1. 训练奖励模型：
     a. 从 D_pref 采样一批 (x, y_w, y_l)。
     b. d ← r_ψ(x, y_w) - r_ψ(x, y_l)。
     c. L_RM ← mean(softplus(-d))。
     d. ψ ← ψ - α_R ∇_ψ L_RM。
2. 检查留出比较数据上的误差，选择检查点，
   并冻结 ψ 与 π_ref。
3. 在一轮轨迹采样中，冻结 π_old 并生成回答 y：
     a. R ← r_ψ(x, y)。
     b. 在每个生成位置，
          k_t ← log π_old(a_t | s_t) - log π_ref(a_t | s_t)。
     c. r_t_reg ← -β k_t；在最后一个生成位置加上 R。
     d. 保存 token、终止位置、旧对数概率，
        以及正则化奖励。
4. 将保存的数据交给策略优化器。
   对旧奖励和旧对数概率保持停止梯度。
```

第 3 步使用采样快照 $`\pi_{\mathrm{old}}`$ 计算本轮奖励。在第一次更新时，当前策略与该快照相同。后续小批次更新使用局部近似，需要控制策略变化。旧策略与参考策略承担不同作用，即使它们最初的数值恰好相同。

<a id="chapter-12--129-问答"></a>

## 12.9 问答

**奖励模型准确率达到 90%，是否足以支持无限制地优化？**

这个准确率描述的是某个特定比较分布。随着策略变化，输出可能暴露不同的错误，优化也可能集中到剩余错误上。应同时评估当前策略输出上的奖励可靠性与独立任务表现。

**为什么不直接选择分数最高的回答？**

从生成的候选回答中选择最优者，是推理时的选择过程。策略训练会改变未来生成的分布。二者的采样成本和学习效果不同。式 (12.5) 还显式规定了分布变化的代价。

**参考策略必须是 SFT 模型吗？**

推导要求参考策略是满足给定支持集条件的固定概率分布。SFT 检查点是一种有用的选择，并非数学要求。更换参考策略会改变目标。

**更大的 $`\beta`$ 是否总能避免能力下降？**

无法得到这样的保证。更大的 $`\beta`$ 倾向于让策略更接近参考策略，也可能限制任务改进。奖励、提示词、模型容量和优化共同决定结果。

<a id="chapter-12--1210-习题与解题要点"></a>

## 12.10 习题与解题要点

<a id="chapter-12--习题-121奖励的零点"></a>

### 习题 12.1：奖励的零点

对同一输入的三个奖励全部加上 100，比较概率和式 (12.7) 会如何变化？如果只有 $`y_A`$ 与 $`y_B`$ 的奖励增加，结论是否仍然成立？

**解题要点。** 共同平移不会改变任何分数差或比较概率。所有未归一化策略权重同乘 $`e^{100/\beta}`$，该因子在归一化时抵消。期望奖励与正则化目标增加 100。只平移 $`y_A`$ 与 $`y_B`$，会保留二者之间的比较，但改变它们与 $`y_C`$ 的分数差，也改变完整的最优分布。

<a id="chapter-12--习题-122并列最高奖励"></a>

### 习题 12.2：并列最高奖励

将奖励恢复为 $`(1,1,0)`$，保留参考概率 $`(0.5,0.25,0.25)`$。求 $`\beta\to0^+`$ 时最优分布的极限。

**解题要点。** 最高奖励集合为 $`\lbrace y_A,y_B\rbrace`$，它们的参考概率之比为 $`2:1`$，因此极限为 $`(2/3,1/3,0)`$。并列最高奖励不意味着极限为均匀分布。

<a id="chapter-12--习题-123负的-kl-样本"></a>

### 习题 12.3：负的 KL 样本

某个采样 token 的当前概率为 $`0.2`$，参考概率为 $`0.4`$。计算 $`k_t`$。结果是否说明实现有误？

**解题要点。** $`k_t=\log0.5\approx-0.6931`$。采样得到的对数比可以为负。要检查 KL，应考察采样分布、完整词表上的条件 KL，或在正确分布下使用足量样本得到的估计。

<a id="chapter-12--习题-124奖励缩放"></a>

### 习题 12.4：奖励缩放

将 $`R`$ 替换为 $`3R`$。为了保持式 (12.7) 的最优解不变，$`\beta`$ 应如何变化？

**解题要点。** 将 $`\beta`$ 替换为 $`3\beta`$，使 $`R/\beta`$ 保持不变。只缩放奖励会改变正则化的有效强度。

<a id="chapter-12--习题-125soft-bellman-方程中的参考分布"></a>

### 习题 12.5：soft Bellman 方程中的参考分布

某状态有两个动作，参考概率均为 $`1/2`$，动作价值为 $`Q^*=(0,\log3)`$，且 $`\beta=1`$。求最优动作概率和状态价值。

**解题要点。** 未归一化权重为 $`(1/2,3/2)`$，因此策略为 $`(1/4,3/4)`$，$`V^*=\log2`$。正则化状态价值包含 KL 代价，并不简单等于动作价值的期望。

<a id="chapter-12--参考文献"></a>

## 参考文献

1. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022；核对版本：arXiv v1，2022。第 3.1、3.5 节及式 (1)–(2)：奖励建模与基于 PPO 的训练。[论文](https://arxiv.org/html/2203.02155v1)。
2. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023；核对版本：arXiv v3，2024。第 3–4 节与附录 A.1：偏好模型和 KL 正则化最优解。[论文](https://arxiv.org/html/2305.18290v3)。
3. Christiano et al. *Deep Reinforcement Learning from Human Preferences*. NeurIPS 2017。基于比较学习奖励的基础研究。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html)。
4. Bai et al. *Constitutional AI: Harmlessness from AI Feedback*. 2022；核对版本：arXiv v1。第 1.2、3、4 节区分监督修订与基于 AI 反馈的 RL。[论文](https://arxiv.org/html/2212.08073v1)。
5. Lee et al. *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*. 首次发表于 2023 年；核对版本：arXiv v3，2024。第 2.1–2.2 节区分标注偏差、常规 RLAIF 与直接 RLAIF。[论文](https://arxiv.org/html/2309.00267v3)。
6. Bradley, R. A., and Terry, M. E. *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. *Biometrika* 39(3–4), 324–345, 1952。成对比较模型的原始论文。[已发表文章](https://doi.org/10.1093/biomet/39.3-4.324)。
7. Geist, M., Scherrer, B., and Pietquin, O. *A Theory of Regularized Markov Decision Processes*. ICML 2019, PMLR 97, 2160–2169。正则化 Bellman 算子的基础论述。[会议论文](https://proceedings.mlr.press/v97/geist19a.html)。
8. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023, PMLR 202, 10835–10866。在合成的真实奖励与代理奖励设置下进行的实证分析；本章用它说明失效方式，不将其视为普适的定量规律。[会议论文](https://proceedings.mlr.press/v202/gao23h.html)。
9. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS 2023 Datasets and Benchmarks。关于位置、冗长程度及其他评判偏差的原始研究。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)。
10. Gemini Team. *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. 2025；核对版本：arXiv v1。第 2.4–2.5 节与第 5.3 节记录了可验证奖励、生成式奖励，以及人类与按评分细则评判的 Critic 共同提供的反馈。[官方报告](https://arxiv.org/html/2507.06261v1)。
11. Guan et al. *Deliberative Alignment: Reasoning Enables Safer Language Models*. 2024；核对版本：arXiv v2，2025 年 1 月。论文方法与官方说明明确将合成数据 SFT、依据规范的 RL 与 o 系列模型联系起来。[论文](https://arxiv.org/abs/2412.16339v2) · [官方说明](https://openai.com/index/deliberative-alignment/)。
12. Anthropic. *Claude's constitution*. 2023 年 5 月 9 日。“What is Constitutional AI?”部分将监督学习和基于 AI 反馈的 RL 流程与已部署的 Claude 联系起来。[官方文章](https://www.anthropic.com/news/claudes-constitution)。[2026 年更新](https://www.anthropic.com/news/claude-new-constitution)记录了继续使用依据宪法原则生成的合成数据，但未说明策略优化器。
13. Gemma Team. *Gemma 3 Technical Report*. 2025；核对版本：arXiv v1。第 3 节在已采用的训练方案中列出改进版 BOND、WARM、WARP，并说明奖励来源；参考文献列出原始方法。[官方报告](https://arxiv.org/html/2503.19786v1)。
14. Stiennon et al. *Learning to summarize from human feedback*. NeurIPS 2020；核对版本：arXiv v3，2022 年 2 月。人类对摘要的比较、奖励学习与策略训练。[论文](https://arxiv.org/abs/2009.01325v3)。

所有网格数值、有限支持集证明与数值算例都是本补充教材的教学构造。文中将已发表的实证发现与这些推导分别说明。

---

[上一章：语言模型作为策略](#chapter-11) · [目录](#contents) · [下一章：PPO 与 RLHF](#chapter-13)

---

<a id="chapter-13"></a>

<a id="chapter-13--第-13-章-从优势估计到-ppo-与-rlhf"></a>

# 第 13 章 从优势估计到 PPO 与 RLHF

> 本章接续原书第 9 章的策略梯度、第 10 章的 actor–critic 方法，以及本补充教材第 12 章的 KL 正则化奖励。我们将推导广义优势估计，区分精确重要性采样与局部替代目标，解释信赖域更新和裁剪更新，并将这些组件组成一轮完整的语言模型 RLHF 训练。

<a id="chapter-13--131-三个需要分别处理的问题"></a>

## 13.1 三个需要分别处理的问题

策略梯度需要通过样本估计。对于语言模型，一条回答可能很长，生成它的成本也可能高于一次训练前向计算。由此产生三个问题。

1. 同一个最终奖励怎样转换成各 token 的更新信号？
2. 一批回答能否用于多次参数更新？
3. 怎样降低一次幅度过大且有害的更新所带来的风险？

本章依次介绍优势估计、在旧策略数据上计算的替代目标，以及信赖域或裁剪机制。GAE、TRPO 和 PPO 分别处理这个问题的不同部分，也可以与其他组件组合使用。[1–3]

默认设定是有限时域、$`\gamma=1`$。语言模型生成回答时，状态为 $`s_t=(x,a_{\lt t})`$。冻结奖励模型 $`r_\psi`$ 和参考策略 $`\pi_{\mathrm{ref}}`$，使用第 12 章的正则化奖励

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}
{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

$`\pi_{\mathrm{old}}`$ 是本轮采样前保存的旧策略快照。首先假设回答确实从这一分布采样。第 19 章将处理温度、top $`p`$ 采样与异步策略版本造成的变化。

<a id="chapter-13--132-策略梯度与优势"></a>

## 13.2 策略梯度与优势

对于一个不显含策略参数的整段任务奖励，

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,y\sim\pi_\theta}[R(x,y)].
```

对有限回答空间展开求导，

```math
\begin{aligned}
\nabla_\theta J
&=\mathbb E_x\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{x,y}\left[R(x,y)\nabla_\theta\log\pi_\theta(y\mid x)\right]\\
&=\mathbb E_{x,y}\left[\sum_{t=1}^{T}
R(x,y)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(13.2)}
```

对于一般的逐步奖励，动作 $`a_t`$ 无法改变已经收到的奖励。取条件期望可消去过去奖励与当前得分函数的乘积，得到从当前时刻起计算回报的 reward-to-go 形式：

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

式 (13.3) 不含折扣。若目标改为 $`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$，对应展开中，第 $`t`$ 时刻的梯度项还要乘上外层因子 $`\gamma^{t-1}`$。有些表述将这个因子吸收进状态访问测度。仅在 $`G_t`$ 内部加入折扣，无法得到同一个起始状态目标的梯度。

给定状态，任何与当前动作无关的基线 $`b(s)`$ 都满足

```math
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta1=0.
\end{aligned}
```

因此可以把 $`G_t`$ 替换为 $`G_t-b(s_t)`$ 而保持期望梯度不变。取基线为价值函数，就引出

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

优势衡量当前动作相对于该状态平均表现的差别。实际训练需要估计它，而估计方式会影响偏差、方差和计算成本。

第 12 章检查了 KL 奖励显式依赖策略参数时的总导数。当任务奖励与参考策略冻结时，同策略（on-policy）的得分函数估计可以在当前策略点使用停止梯度的正则化回报。本章将冻结由 $`\pi_{\mathrm{old}}`$ 计算的奖励，并围绕这一点进行多次更新。这是一种局部优化构造。

<a id="chapter-13--133-广义优势估计-gae"></a>

## 13.3 广义优势估计 GAE

<a id="chapter-13--1331-一步与多步估计"></a>

### 13.3.1 一步与多步估计

本节的 $`r_t^{\mathrm{reg}}`$ 是式 (13.1) 已经使用冻结旧策略构造的正则化奖励。为了显式区分折扣，定义

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

设 $`V_{\phi_{\mathrm{old}}}`$ 是采样时保存的价值模型，简写为 $`V_{\mathrm{old}}`$。它估计相同奖励与折扣下的 $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$；本章主要算例使用 $`\gamma=1`$。一步 TD 残差为

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

真正终止后令 $`V_{\mathrm{old}}(s_{T+1})=0`$。如果 $`V_{\mathrm{old}}`$ 恰好等于旧策略的真实价值，$`\delta_t`$ 在给定 $`(s_t,a_t)`$ 后的条件期望就是旧策略优势。如果价值估计有误，一步估计也会带入这种误差。

一个 $`n`$ 步估计可以写成

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

连续相加 TD 残差后，中间价值项抵消，得到

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

较短的估计更多依赖价值模型；较长的估计使用更多实际奖励，同时暴露于更多未来随机性。GAE 用一个参数 $`\lambda\in[0,1]`$ 将不同长度的估计组合起来。[1]

<a id="chapter-13--1332-从混合多步估计到递推式"></a>

### 13.3.2 从混合多步估计到递推式

设当前位置距离终止还有 $`H_t=T-t+1`$ 个动作。对 $`n\lt H_t`$ 的 $`n`$ 步估计赋权 $`(1-\lambda)\lambda^{n-1}`$，最后的 $`H_t`$ 步估计赋权 $`\lambda^{H_t-1}`$。这些权重之和为 1。把式 (13.6) 代入，$`\delta_{t+l}`$ 的总系数为

```math
\gamma^l\left[
(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}
+\lambda^{H_t-1}
\right]
=(\gamma\lambda)^l.
```

所以

```math
\boxed{
\widehat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\qquad
\widehat A_t^{\mathrm{GAE}}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
}
\qquad\text{(13.7)}
```

第二个形式可以从后向前在线性时间内计算。在轨迹结束处令 $`\widehat A_{T+1}=0`$；跨越不同回答时必须重新置零，不能把相邻样本连成同一条轨迹。

在两个端点处，$`\lambda=0`$ 只保留一步 TD 残差，$`\lambda=1`$ 则在完整终止轨迹上得到 $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$。中间值会混合不同长度的估计量。

通常将其解释为偏差与方差的权衡，但需要区分两类偏差。当 $`\lambda=1`$ 时，基线不准确意味着 $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ 未必是真实优势的无偏数值估计。不过，在当前状态下，基线与动作无关，因此使用第 13.2 节所述的时间权重时，它不会使同策略的策略梯度估计产生偏差。当 $`\lambda\lt1`$ 时，后续状态依赖当前动作，因此这些状态上的误差可能进入期望梯度。价值函数精确且采样匹配时，每个 $`\lambda`$ 都具有正确的优势条件期望。没有一个 $`\lambda`$ 对所有任务都最优。

---

**选读：价值误差从哪里进入 GAE？**

记 $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$，终止状态满足 $`e=0`$。比较分别用近似价值函数与精确价值函数构造的 GAE，得到二者之差：

```math
\widehat A_t[V_{\mathrm{old}}]
-\widehat A_t[V^{\pi_{\mathrm{old}}}]
=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
```

合并相邻 TD 残差中的价值误差项，就能得到这个恒等式。第一项只依赖当前状态，乘上当前得分函数后，其期望为零。后续各项依赖当前动作之后访问的状态，因此通常不能同样消去。当 $`\lambda=1`$ 时，这些后续项全部消失。

如果片段在系统边界被截断，且继续执行的价值误差不为零，还需要保留边界项 $`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$。这说明了终止语义与自举精度为何会影响偏差。

---

<a id="chapter-13--1333-手算三个-token-的优势"></a>

### 13.3.3 手算三个 token 的优势

考虑 `R D STOP`，其终局任务奖励为 2。假设本轮 $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$，采样得到的 KL 惩罚为零。逐步奖励为 $`(0,0,2)`$。选取以下示例价值预测：

```math
V_{\mathrm{old}}(s_1)=1.2,\qquad
V_{\mathrm{old}}(s_2)=1.5,\qquad
V_{\mathrm{old}}(s_3)=1.8,\qquad
V_{\mathrm{old}}(s_4)=0.
```

取 $`\gamma=1`$，TD 残差为

```math
\delta_1=0.3,\qquad\delta_2=0.3,\qquad\delta_3=0.2.
```

取 $`\lambda=0.5`$，从后向前计算：

```math
\widehat A_3=0.2,\qquad
\widehat A_2=0.3+0.5\times0.2=0.4,\qquad
\widehat A_1=0.3+0.5\times0.4=0.5.
```

相应的价值学习目标可以取

```math
\widehat V_t
=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

这里 $`\mathrm{sg}`$ 表示停止梯度：保留数值，在更新 critic 时保持回归目标不变。得到的目标为 $`(1.7,1.9,2.0)`$。若 $`\lambda=1`$，优势为 $`(0.8,0.5,0.2)`$，三个价值目标都等于观测到的回报 2。若 $`\lambda=0`$，优势就是 $`(0.3,0.3,0.2)`$。

**价值误差如何改变期望更新。** 回到整棵网格前缀树，令旧回答概率为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，保持 $`\gamma=1`$、$`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$。根状态选择 `R` 的概率为 $`p=\sigma(\alpha)=0.75`$。其中，`R` 分支包含概率 0.5、奖励 2 和概率 0.25、奖励 0 的两条回答，`D` 分支包含概率 0.25、奖励 1 的回答。因此，两个后继前缀的真实价值为 $`V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3`$、$`V^\pi(D)=1`$，所以

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

现在使用 $`V_{\mathrm{old}}(s_1)=1.25`$、$`V_{\mathrm{old}}(R)=2`$、$`V_{\mathrm{old}}(D)=1`$ 的 critic。第一步选择 `R`、`D` 后的 TD 残差分别为 $`0.75`$、$`-0.25`$。用对应的得分函数加权后，更新的期望为

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

因此，即使采样轨迹数量无限增加，$`\lambda=0`$ 仍会高估这个梯度。使用完整轨迹和 $`\lambda=1`$ 时，后续价值项逐项抵消，期望恢复为 $`0.0625`$。这个例子单独考察了自举偏差，没有比较这些估计量的方差。

**终止与截断。** 真正的终止 EOS 之后没有未来奖励，因此后继价值为零。如果系统只是从一条仍将继续的环境轨迹中截取片段，通常需要在边界处进行自举。如果任务本身将达到长度预算定义为终止，并在该处评分，就应遵循任务定义。一个没有说明含义的 `done` 标志无法区分这些情况。

<a id="chapter-13--134-为什么要保存旧策略"></a>

## 13.4 为什么要保存旧策略

假设回答来自 $`\pi_{\mathrm{old}}`$，参数却已经更新为 $`\theta`$。定义 token 概率比

```math
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\qquad\text{(13.9)}
```

对完整回答，精确的重要性采样权重是

```math
w(y)=\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}
=\prod_t\rho_t(\theta).
```

在支持集覆盖且期望存在时，$`\mathbb E_{\pi_\theta}f=\mathbb E_{\pi_{\mathrm{old}}}[wf]`$。长回答包含很多概率比，它们的乘积可能有很大的方差。

PPO 的核心对象是另一项局部替代目标：

```math
L^{\mathrm{sur}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[\sum_t\rho_t(\theta)\widehat A_t\right].
\qquad\text{(13.10)}
```

这里的 $`\widehat A_t`$ 在优化过程中固定。对这个替代目标求导，并在 $`\theta=\theta_{\mathrm{old}}`$ 处代入 $`\rho_t=1`$，

```math
\left.\nabla_\theta L^{\mathrm{sur}}\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\widehat A_t
\right]_{\theta_{\mathrm{old}}}.
\qquad\text{(13.11)}
```

因此，在优势估计量满足相应准确性条件时，替代目标在采样点具有所需的优势加权梯度。

为什么它只是局部近似？式 (13.10) 保留了旧策略的前缀分布。token 比率修正的是**给定该前缀时**的动作分布，无法修正到达这个前缀的概率。

一个精确恒等式可以揭示遗漏的变化。对固定且不依赖参数的奖励、精确的旧策略优势以及完整的有限时域轨迹，有

```math
J(\pi)-J(\pi_{\mathrm{old}})
=\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t).
```

要验证它，可以代入优势的旧策略 Bellman 定义，再取期望：

```math
\begin{aligned}
\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t)
&=\mathbb E_{\tau\sim\pi}\sum_t
\left[r_t+V^{\pi_{\mathrm{old}}}(s_{t+1})-V^{\pi_{\mathrm{old}}}(s_t)\right]\\
&=J(\pi)-\mathbb E_{s_1}V^{\pi_{\mathrm{old}}}(s_1)
=J(\pi)-J(\pi_{\mathrm{old}}).
\end{aligned}
```

终止价值为零，两个策略使用相同的初始状态分布。将这个恒等式中的**新策略**访问分布替换为旧策略访问分布，就得到式 (13.10) 形式的局部替代目标。这里的恒等式针对固定奖励；式 (13.1) 的旧策略 KL 奖励在局部更新中保持冻结，与新策略的精确正则化目标不同。

因此，离开旧策略后，式 (13.10) 通常不等于真实回报，也不等于完整轨迹重要性采样。更新越大，这种局部近似越需要谨慎。

<a id="chapter-13--135-信赖域与-trpo"></a>

## 13.5 信赖域与 TRPO

信赖域策略优化（Trust Region Policy Optimization，TRPO）在提高替代目标的同时限制策略变化。一种实用形式为

```math
\max_\theta L^{\mathrm{sur}}(\theta),\qquad
\mathbb E_{s\sim d_{\mathrm{old}}}
D_{\mathrm{KL}}\big(
\pi_{\mathrm{old}}(\cdot\mid s)\|
\pi_\theta(\cdot\mid s)
\big)
\le\eta_{\mathrm{KL}}.
\qquad\text{(13.12)}
```

这里 $`d_{\mathrm{old}}`$ 是指定的旧策略状态访问分布，有限时域的状态中包含时间；$`\eta_{\mathrm{KL}}`$ 是允许的平均 KL 变化。该 KL 的分母是新策略。这是局部更新约束，与第 12 章相对于固定参考策略的目标惩罚项不同。[2]

在旧参数附近，令 $`\Delta=\theta-\theta_{\mathrm{old}}`$。把目标作一阶近似，把 KL 作二阶近似，得到

```math
\max_\Delta g^\top\Delta,\qquad
\tfrac12\Delta^\top F\Delta\le\eta_{\mathrm{KL}},
\qquad\text{(13.13)}
```

其中 $`g`$ 是替代目标梯度。为什么 KL 从二阶开始？在新旧策略相同处 KL 为零且取得最小值，一阶导数为零。记 $`u(s,a)=\left.\nabla_\theta\log\pi_\theta(a\mid s)\right\rvert_{\theta_{\mathrm{old}}}`$，在有限固定支持、可交换求导与求和等条件下，二阶矩阵为

```math
F=\mathbb E_{s\sim d_{\mathrm{old}},a\sim\pi_{\mathrm{old}}}
[u(s,a)u(s,a)^\top].
```

它也叫 Fisher 信息矩阵；$`\Delta^\top F\Delta`$ 衡量同一次参数移动造成的局部概率变化。若 $`F`$ 可逆、$`g\ne0`$，引入乘子 $`\kappa>0`$。对 $`g^\top\Delta-\kappa(\tfrac12\Delta^\top F\Delta-\eta_{\mathrm{KL}})`$ 求导，得到

```math
g-\kappa F\Delta=0,\qquad
\Delta=\kappa^{-1}F^{-1}g.
```

非零线性目标会用尽二次预算，因此 $`\tfrac{1}{2\kappa^2}g^\top F^{-1}g=\eta_{\mathrm{KL}}`$。解出 $`\kappa`$ 后代回，得到

```math
\Delta^*
=\sqrt{\frac{2\eta_{\mathrm{KL}}}{g^\top F^{-1}g}}\,F^{-1}g.
\qquad\text{(13.14)}
```

对于只有两个动作的前缀，将第一个动作的概率写为 $`p=\sigma(\theta)`$。两个动作的得分函数分别为 $`1-p`$ 和 $`-p`$，所以

```math
F=p(1-p)^2+(1-p)p^2=p(1-p).
```

在 $`p=1/2`$ 时，若只有第一个动作获得奖励 1，就有 $`g=p(1-p)=1/4`$。取 $`\eta_{\mathrm{KL}}=0.005`$，式 (13.14) 给出 $`\Delta^*=0.2`$，新概率约为 $`0.5498`$。直接计算这两个伯努利分布之间的 KL，可以核验局部近似。

若 $`g=0`$，局部线性模型没有提供改进方向，应选择 $`\Delta=0`$，避免计算分母为零的式 (13.14)。

神经网络的参数冗余也可能使 $`F`$ 奇异。实际算法使用 Fisher 矩阵与向量的乘积、共轭梯度等近似线性求解方法、阻尼和线搜索，避免显式构造大型逆矩阵。

TRPO 的理论改进分析为约束更新提供了依据。实际使用的平均约束、有限样本和近似求解，与该分析的理想假设存在差异，不能保证每次实际更新都提高真实回报。

<a id="chapter-13--136-ppo-的裁剪目标"></a>

## 13.6 PPO 的裁剪目标

PPO-Clip 使用适合一阶优化的目标。[3] 对一个样本，定义

```math
\ell_t^{\mathrm{clip}}(\theta)
=\min\left(
\rho_t(\theta)\widehat A_t,\,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right).
\qquad\text{(13.15)}
```

我们最大化按指定方式聚合的这些项。为匹配有限时域的回答目标，默认在每条回答内部对 token 项求和，再对回答取平均：

```math
L^{\mathrm{clip}}(\theta)
=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}
\ell_{i,t}^{\mathrm{clip}}(\theta).
\qquad\text{(13.16)}
```

归一化是更新定义的一部分。每条回答除以自身长度，会改变不同长度之间的相对权重。整个批次除以 token 总数与除以回答数相比，在同一个固定批次内只改变共同尺度，但该尺度会随批次变化，也会改变其他损失的相对强度。第 16 章将研究这些影响。

<a id="chapter-13--1361-为什么同时使用裁剪与最小值"></a>

### 13.6.1 为什么同时使用裁剪与最小值？

固定优势 $`A`$，把式 (13.15) 看成概率比 $`\rho`$ 的函数。

当 $`A>0`$ 时，

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
\rho A,&\rho\le1+\epsilon,\\
(1+\epsilon)A,&\rho>1+\epsilon.
\end{cases}
\qquad\text{(13.17)}
```

增加好动作的概率会提高该样本项，直到达到上阈值。超过阈值后，这一项不再为继续增加概率提供额外改进。

当 $`A\lt0`$ 时，

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
(1-\epsilon)A,&\rho\lt1-\epsilon,\\
\rho A,&\rho\ge1-\epsilon.
\end{cases}
\qquad\text{(13.18)}
```

降低差动作的概率会提高该项，直到达到下阈值。不过，增加差动作的概率仍会受到惩罚，即使概率比已经超过上阈值。

例如 $`\epsilon=0.2`$：

| 优势 $`A`$ | 比率 $`\rho`$ | 未裁剪项 $`\rho A`$ | 裁剪目标 | 含义 |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | 继续提高好动作的概率不再带来额外改进 |
| 2 | 0.6 | 1.2 | 1.2 | 降低好动作的概率仍然不利 |
| -2 | 0.6 | -1.2 | -1.6 | 继续降低差动作的概率不再带来额外改进 |
| -2 | 1.4 | -2.8 | -2.8 | 增加差动作的概率仍然受到惩罚 |

只使用 $`\mathrm{clip}(\rho)A`$，会同时抹掉某些不利方向上的惩罚；取 `min` 正是为了保留这些惩罚。

<a id="chapter-13--1362-裁剪没有提供什么保证"></a>

### 13.6.2 裁剪没有提供什么保证

每个裁剪后的样本项都不大于对应的未裁剪项。这是该替代目标项的下界，并不构成真实回报的全局下界。

PPO 也没有将所有概率比强制投影到 $`[1-\epsilon,1+\epsilon]`$。参数由许多样本共享，一个样本自己的梯度变为零之后，其他更新仍可能改变它的概率。未采样动作的概率同样可能变化。因此，实现中可以监控相对于旧策略的 KL，并在观察到的偏移过大时提前停止本轮更新。

<a id="chapter-13--137-回答级-ppo-计算"></a>

## 13.7 回答级 PPO 计算

为了直接考察目标，暂时将每个完整回答视为上下文赌博机的一个动作。设

```math
\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}=(0.5,0.25,0.25),
\qquad R=(2,1,0).
```

旧策略的平均奖励为 1.25，准确优势为 $`(0.75,-0.25,-1.25)`$。考虑候选新策略 $`(0.6,0.25,0.15)`$，概率比为 $`(1.2,1,0.6)`$。

取 $`\epsilon=0.2`$，三个裁剪项为

```math
\begin{aligned}
\ell_A&=\min(1.2\times0.75,1.2\times0.75)=0.9,\\
\ell_B&=\min(1\times(-0.25),1\times(-0.25))=-0.25,\\
\ell_C&=\min(0.6\times(-1.25),0.8\times(-1.25))=-1.
\end{aligned}
```

按照旧策略概率求期望，

```math
L^{\mathrm{clip}}
=0.5\times0.9+0.25\times(-0.25)+0.25\times(-1)
=0.1375.
```

未裁剪替代目标为 $`0.2`$。两者的差别来自 $`y_C`$：它的概率已经降低很多，裁剪目标不再鼓励这个样本继续降低。

这个例子可以枚举，因此还能检查真实的正则化目标。当 $`\beta=1`$ 时，新的平均奖励为 $`1.45`$，KL 约为 $`0.032769`$，目标约为 $`1.417231`$，高于旧值 $`1.25`$。这验证了该候选变化，但不对任意 PPO 更新提供保证。

<a id="chapter-13--138-在-rlhf-中组合各组件"></a>

## 13.8 在 RLHF 中组合各组件

本章介绍 PPO，既因为它有助于理解如何控制策略更新，也因为重要模型公开记录了对它的使用。InstructGPT 在示范训练与奖励模型训练之后使用 PPO。[4] Llama 2-Chat 后来将 PPO 与拒绝采样微调结合。[5] 后者先选择高奖励回答进行监督更新，再用 PPO 改进得到的策略；第 20 章将解释筛选后的数据分布。因此，完整训练方案还包含本章优化器以外的部分。

GAE 和简要的 TRPO 推导，提供了理解 PPO 所需的估计量与局部更新依据。介绍这些内容，并不意味着每个现代语言模型都使用学得的 critic 或 TRPO 求解器训练。同样，一份报告即使公开使用了推理 RL，若未给出更新方程，也不能据此确定它使用了 PPO。OpenAI 的 o1 公告就属于这类高层次披露。[6]

应区分以下五个角色。它们不必对应五个同时驻留内存的独立大模型。

| 角色 | 是否在本轮内更新 | 作用 |
|---|---|---|
| 当前策略 $`\pi_\theta`$ | 是 | 计算当前对数概率并接受策略更新 |
| 旧策略 $`\pi_{\mathrm{old}}`$ | 否 | 生成采样轨迹并提供概率比的分母 |
| 参考策略 $`\pi_{\mathrm{ref}}`$ | 否 | 定义正则化代价 |
| 奖励模型 $`r_\psi`$ | 通常否 | 评价完整回答 |
| 价值模型 $`V_\phi`$ | 是 | 预测剩余回报并支持优势估计 |

采样数据的旧策略对数概率与旧价值预测可以保存为张量。后续使用这些量时，不必每次都保留一个冻结的旧模型副本。即使参考策略与旧策略在第一轮相同，后续轮次也通常会分离。

价值损失可以使用

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ is detached}.
\qquad\text{(13.19)}
```

用于最小化的策略损失为 $`L_\pi=-L^{\mathrm{clip}}`$。熵奖励、价值裁剪、奖励归一化与辅助监督损失都是额外选择，均未自动包含在式 (13.15) 中。若策略模型与价值模型共享参数，价值损失也会通过这些共享参数影响策略。

InstructGPT 还研究了把预训练语言建模梯度混入后训练的 PPO-ptx。[4] 用本书符号表示，目标为

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad \alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

第二项仍然是预训练数据上的最大似然。与 RL 目标组合，不会改变这一项的数学性质。这里用 $`\alpha_{\mathrm{ptx}}`$ 区分它的权重与折扣因子 $`\gamma`$。

<a id="chapter-13--算法-131ppo-rlhf-的教学实现"></a>

### 算法 13.1：PPO-RLHF 的教学实现

```text
输入：初始策略 πθ，价值模型 Vφ，冻结的奖励模型 rψ，
      固定参考策略 π_ref，提示词分布 D，
      系数 β、ε、λ，以及学习率。
假设：有限时域，γ = 1，采样行为等于 π_old。
目标：提高第 12 章的 KL 正则化期望奖励。

重复若干轮轨迹采样：
  1. 保存 π_old ← πθ 和 V_old ← Vφ。
  2. 采样提示词，使用 π_old 生成完整回答。
     记录 EOS 与任务终止位置。
  3. 保存回答位置上的旧对数概率、参考对数概率，
     以及旧价值预测。
  4. 为每条回答评分，并用式 (13.1) 构造正则化奖励。
  5. 在每条回答内部反向计算 TD 残差和 GAE。
     保存 A_hat 与 V_target = A_hat + V_old；两者都停止梯度。
  6. 执行有限次小批次更新：
       a. 在保存的前缀上计算当前对数概率。
       b. ρ ← exp(logp_current - logp_old)。
       c. 使用明确的掩码与聚合方式计算式 (13.15)。
       d. 最小化 Lπ = -L_clip 以更新 θ。
       e. 最小化 LV 以更新 φ。
       f. 监控相对于旧策略的 KL、裁剪比例及数值表现；
          按预设条件提前结束本轮。
  7. 丢弃旧数据，或按明确的离策略规则处理。
     为下一轮采样新的回答。

输出：训练后的策略与训练记录。
```

提示词 token、填充位置与工具观测都不属于该损失中的回答动作。生成的 EOS 是停止动作，应按照任务定义一致处理。为便于教学，本算法固定了具体的聚合、奖励和掩码约定，并未声称每个框架都采用这些默认设置。

<a id="chapter-13--139-问答"></a>

## 13.9 问答

**PPO 与 RLHF 是同一回事吗？**

PPO 是策略优化算法。RLHF 描述利用人类反馈构造目标并进行学习的过程。RLHF 可以使用其他优化器，PPO 也可以优化程序验证奖励或其他非人类信号。

**为什么 PPO 使用 critic，而 REINFORCE 可以不需要？**

critic 提供价值基线与自举估计，以额外计算和近似误差换取可能更低的方差。裁剪公式本身只需要优势估计，这些估计不必来自独立的 critic。第 15 章将讨论无需训练价值模型的替代方法。

**减小 $`\epsilon`$ 是否等价于增大 $`\beta`$？**

不等价。裁剪参数控制相对于旧策略的局部更新，$`\beta`$ 则定义相对于固定参考策略的目标。多次小更新可以累积成对参考策略的大幅偏离。

**为什么不在每次更新后用当前对数概率替换旧对数概率？**

这样会改变概率比的分母，使它不再描述生成该批次的分布。使用未改变的旧检查点重新计算概率是有效的，但已缓存数值时通常没有必要。必须保持固定的是分母所表示的采样分布。

**奖励模型与 critic 能否从同一组权重开始？**

这是一种初始化选择。它们后续的目标和作用仍然不同：前者评估完整回答，后者估计持续变化的策略下的剩余回报。

<a id="chapter-13--1310-习题与解题要点"></a>

## 13.10 习题与解题要点

<a id="chapter-13--习题-131gae-的两个端点"></a>

### 习题 13.1：GAE 的两个端点

使用第 13.3.3 节的奖励与价值，分别计算 $`\lambda=0`$ 和 $`\lambda=1`$ 的优势，并解释差别。

**解题要点。** $`\lambda=0`$ 为 $`(0.3,0.3,0.2)`$；$`\lambda=1`$ 为 $`(0.8,0.5,0.2)`$。后者等于实际回报减当前价值，前者只使用一步奖励与下一状态的价值估计。

<a id="chapter-13--习题-132裁剪方向"></a>

### 习题 13.2：裁剪方向

设 $`A=-3`$、$`\epsilon=0.2`$。分别求 $`\rho=0.5`$ 与 $`\rho=1.5`$ 时的裁剪目标。

**解题要点。** 前者 $`\min(-1.5,-2.4)=-2.4`$；后者 $`\min(-4.5,-3.6)=-4.5`$。差动作的概率增加时，惩罚不会被上端裁剪抹掉。

<a id="chapter-13--习题-133token-比率与整段比率"></a>

### 习题 13.3：token 比率与整段比率

一条三 token 回答的概率比分别为 $`1.1`$、$`0.9`$ 和 $`1.2`$。求精确的回答重要性权重。平均概率比能否替代它？

**解题要点。** 精确权重为 $`1.1\times0.9\times1.2=1.188`$，平均概率比约为 $`1.0667`$。它们是不同的量，平均值通常不满足精确重要性采样恒等式。

<a id="chapter-13--习题-134替代目标在旧策略点的梯度"></a>

### 习题 13.4：替代目标在旧策略点的梯度

证明 $`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$，并据此解释式 (13.11)。

**解题要点。** 求导时分母保持不变。在旧参数处，$`\rho_t=1`$，得到优势加权的得分函数。在这一计算中，优势必须停止梯度。

<a id="chapter-13--习题-135两种-kl-的职责"></a>

### 习题 13.5：两种 KL 的职责

某模型每轮与上一轮的 KL 都很小，但与初始 SFT 模型的 KL 已经很大。这个观测与 PPO 的裁剪矛盾吗？

**解题要点。** 不矛盾。局部小更新可以累积为整体大变化，且裁剪本身也不保证每轮 KL 的硬上界。还需要监控固定参考策略正则项和独立的质量指标。

<a id="chapter-13--参考文献"></a>

## 参考文献

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. 首次发表于 2015 年；ICLR 2016；核对版本：arXiv v6，2018 年 10 月 20 日。第 3 节：多步估计量、GAE 及其准确性条件。[论文](https://arxiv.org/html/1506.02438v6)。
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015；核对版本：arXiv v5，2017 年 4 月 20 日。第 3–6 节与附录 C：性能界、替代目标、实用约束及近似更新。[论文](https://arxiv.org/html/1502.05477v5)。
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017；核对版本：arXiv v2，2017 年 8 月 28 日。第 2–5 节、式 (6)–(9) 与算法 1。PDF 是可用的全文来源；该版本的实验性 HTML 不含论文正文。[论文](https://arxiv.org/pdf/1707.06347v2)。
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022；核对版本：arXiv v1。第 3.5 节、式 (2) 与附录 C.4：基于 PPO 的语言模型训练与 PPO-ptx。[论文](https://arxiv.org/html/2203.02155v1)。
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023；核对版本：arXiv v2。第 3.2.3 节记录了迭代式拒绝采样微调，以及后续与 PPO 的结合。[报告](https://arxiv.org/html/2307.09288v2)。
6. OpenAI. *Learning to reason with LLMs*. 2024 年 9 月 12 日。公开介绍了 o1 的大规模推理 RL，但未说明策略优化器。[官方文章](https://openai.com/index/learning-to-reason-with-llms/)。

有限时域 GAE 展开、价值误差分解、伯努利信赖域计算，以及三个回答的 PPO 示例，都是本补充教材的推导算例。其数值是教学选择，并非已报告的大模型实验结果。

---

[上一章：奖励与 KL 正则化](#chapter-12) · [目录](#contents) · [下一章：直接偏好优化](#chapter-14)

---

<a id="chapter-14"></a>

<a id="chapter-14--第-14-章-训练流程中的直接偏好优化"></a>

# 第 14 章 训练流程中的直接偏好优化

> 本章接续第 12 章的偏好奖励与 KL 正则化，以及第 13 章的 RLHF 流程。我们将从一个明确的优化问题推导 DPO，区分离线偏好拟合与在线策略梯度，并考察实际训练方案如何结合偏好拟合、监督约束与数据更新。相关研究目标将作为简短的选读比较。

<a id="chapter-14--141-能否通过比较直接更新策略"></a>

## 14.1 能否通过比较直接更新策略？

上一章先拟合奖励模型，再生成回答，最后根据回答的奖励更新策略。现在假设已经有比较数据

```math
D_{\mathrm{pref}}
=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^{N}.
```

能否只利用这些比较，直接调整策略的回答概率？

回答这个问题需要两个步骤。首先，将奖励函数与其理想策略联系起来；其次，将奖励拟合问题改写为策略拟合问题。第 12 章给出了第一步所需的闭式关系。直接偏好优化（Direct Preference Optimization，DPO）将这一关系代入偏好似然，得到直接训练语言模型的损失。[1]

第 14.2–14.4 节展开主要推导，第 14.7–14.8 节将其联系到有公开记录的模型训练方案。第 14.5–14.6 节提供关于偏好假设与分数定义的选读比较。DPO 及其数据循环是本章教学重点。

我们先讨论在固定数据集上、使用固定参考策略的原始 DPO。其训练损失只需要给定回答的对数概率。候选生成与偏好收集仍有成本，这些步骤可以在这一优化阶段之前完成。

<a id="chapter-14--142-从正则化最优策略推导-dpo"></a>

## 14.2 从正则化最优策略推导 DPO

<a id="chapter-14--1421-奖励与最优策略之间的关系"></a>

### 14.2.1 奖励与最优策略之间的关系

固定输入 $`x`$、奖励 $`R`$、参考策略 $`\pi_{\mathrm{ref}}`$ 和 $`\beta>0`$。第 12 章的目标是

```math
\max_\pi\left\{
\mathbb E_{y\sim\pi}[R(x,y)]
-\beta D_{\mathrm{KL}}\big(
\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)
\big)
\right\}.
\qquad\text{(14.1)}
```

对于参考概率为正、奖励有限的有限回答空间，有

```math
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}}{Z(x)}.
```

两边取对数，再解出奖励，

```math
R(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
\qquad\text{(14.2)}
```

对于同一输入的两个回答，相减会消去配分函数项：

```math
R(x,y_w)-R(x,y_l)
=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
\qquad\text{(14.3)}
```

两个回答共享同一输入至关重要。不同输入下的回答通常具有不同的配分函数，因此任意跨输入配对都无法保证这一抵消。

<a id="chapter-14--1422-将奖励差代入偏好似然"></a>

### 14.2.2 将奖励差代入偏好似然

令待训练策略为 $`\pi_\theta`$，定义

```math
u_\theta(x,y)
=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h_\theta(x,y_w,y_l)
=u_\theta(x,y_w)-u_\theta(x,y_l).
\qquad\text{(14.4)}
```

这里用 $`\beta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ 参数化一族奖励分数，并不假定当前模型已经等于某个未知最优解。每个严格为正的策略都会给出这样的分数函数，每个有限奖励也会通过式 (14.2) 对应一个最优策略；奖励允许相差一个依赖输入的偏移。偏好拟合从这个函数族中选择一个成员。

用这种策略参数化表示奖励差，Bradley–Terry 比较概率就成为 $`\sigma(\beta h_\theta)`$。取负对数似然得到

```math
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\big(\beta h_\theta(x,y_w,y_l)\big)\right].
}
\qquad\text{(14.5)}
```

该损失不需要计算 $`Z(x)`$，也不需要拟合独立的奖励网络。当前策略的隐式奖励可以写为

```math
\widehat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\qquad\text{(14.6)}
```

对这个分数，有 $`\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{\widehat r_\theta(x,y)/\beta}=1`$，因此它对应的正则化最优解恰好为 $`\pi_\theta`$。这是参数化恒等式，不能证明当前分数已经恢复了真实人类效用。

<a id="chapter-14--1423-等价需要哪些条件"></a>

### 14.2.3 等价需要哪些条件？

这一推导连接了两种优化表述，并未使所有有限样本训练过程等价。从总体偏好拟合恢复理想的正则化策略，需要满足以下一类条件：

- 偏好分布确实可以由相应的标量奖励差和 Bradley–Terry 模型表示。
- 参考策略覆盖需要学习的回答，相关概率比有定义。
- 比较数据足以识别所需的奖励差；有限候选集的比较图应有足够连通性。
- 策略模型能够表示相应的最优分布，并且优化达到所需解。
- 讨论的是总体分布或具有适当统计控制的估计，不能忽略有限样本噪声。

可以直接检查这些条件如何导出所需策略。固定回答对 $`y_1,y_2`$，设真实偏好概率为 $`q\in(0,1)`$，并记 $`h=u_\theta(x,y_1)-u_\theta(x,y_2)`$。对两种可能的标签取平均，得到

```math
C(h)=-q\log\sigma(\beta h)
-(1-q)\log(1-\sigma(\beta h)),\qquad
C'(h)=\beta[\sigma(\beta h)-q].
```

最小点满足 $`\beta h=\log(q/(1-q))`$。在 Bradley–Terry 假设下，右边就是 $`R(x,y_1)-R(x,y_2)`$。如果比较图连通，这些差值沿边传递，得到所有回答都满足 $`\beta u_\theta(x,y)=R(x,y)+c(x)`$；将对应概率归一化，就恢复式 (12.7)。比较图不连通时，每个连通分量仍有独立的未定偏移。这说明覆盖条件为什么必要，同时不要求每一种回答对都被观察到。

在这些理想条件下，DPO 的总体比较目标可以恢复与式 (14.1) 相应的策略。实际 DPO 与“先训练一个神经网络奖励模型，再运行有限轮 PPO”的参数化、数据分布、拟合误差和优化轨迹都不同。两者的数值训练损失也对应不同函数。

<a id="chapter-14--143-dpo-梯度改变什么"></a>

## 14.3 DPO 梯度改变什么？

对单个偏好对，令 $`z=\beta h_\theta`$，则

```math
\ell_{\mathrm{DPO}}=-\log\sigma(z),\qquad
\frac{d\ell}{dz}=-\sigma(-z).
```

由于参考策略冻结，

```math
\nabla_\theta\ell_{\mathrm{DPO}}
=-\beta\sigma(-\beta h_\theta)
\left[
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right].
\qquad\text{(14.7)}
```

排序尚未得到良好解释的回答对会获得较大系数，正间隔已经很大的回答对则获得较小系数。更新倾向于提高偏好回答的对数比相对于非偏好回答对数比的差值。

完整回答的对数概率仍然是求和：

```math
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(14.8)}
```

原始 DPO 推导不允许直接将这个和替换为 token 对数概率的平均值。部分后续方法有意进行长度归一化，这会改变目标。

<a id="chapter-14--1431-一个可手算的偏好对"></a>

### 14.3.1 一个可手算的偏好对

仍使用参考概率 $`(0.5,0.25,0.25)`$。训练样本表示 $`y_A\succ y_C`$。当策略等于参考策略时，$`h_\theta=0`$，损失为 $`\log2\approx0.693147`$。

现在考虑新策略 $`(0.6,0.25,0.15)`$，取 $`\beta=1`$，有

```math
h_\theta
=\log\frac{0.6}{0.5}-\log\frac{0.15}{0.25}
=\log2.
```

模型为该比较给出的概率是 $`\sigma(\log2)=2/3`$，损失为

```math
-\log(2/3)\approx0.405465.
```

对两个回答对数概率的偏导分别为 $`-1/3`$ 和 $`+1/3`$。梯度下降会沿参数允许的方向推动相对间隔增大。

**相对间隔无法确定绝对概率。** 再考虑策略 $`(0.4,0.5,0.1)`$。它同样满足

```math
\log\frac{0.4}{0.5}-\log\frac{0.1}{0.25}=\log2.
```

它在这个回答对上的损失相同，但偏好回答的概率已经从 $`0.5`$ 降到 $`0.4`$。未参与配对的回答获得了更多概率。

这个例子说明，一个偏好间隔无法唯一确定完整分布。它并未声称每次 DPO 梯度更新都会沿该具体轨迹移动。参数共享、其他提示词、未观测回答与数据覆盖共同决定最终行为。

<a id="chapter-14--1432-beta-的两种作用"></a>

### 14.3.2 $`\beta`$ 的两种作用

在理想的闭式关系中，$`\beta`$ 控制奖励与参考 KL 之间的权衡。在有限样本优化中，它还控制 sigmoid 的输入和局部梯度尺度。增大它会改变样本何时饱和。仅凭式 (14.7) 前面的 $`\beta`$，无法确定 $`\beta`$ 与最终模型距参考策略的距离之间存在单调关系。

可以用两个候选路线直接计算。令参考策略均匀，重复比较中第一条路线获胜的概率为 $`q=0.8`$。用 $`p=\sigma(\theta)`$ 表示选择它的概率，则对数比之差为 $`h=\theta`$。第 14.2.3 节的总体损失满足

```math
\theta^*=\frac{\log4}{\beta},\qquad
p^*=\sigma\!\left(\frac{\log4}{\beta}\right),\qquad
-C'(0)=0.3\beta.
```

| $`\beta`$ | 初始更新 $`-C'(0)`$ | 最优的第一条路线概率 $`p^*`$ |
|---:|---:|---:|
| 0.5 | 0.15 | $`16/17\approx0.9412`$ |
| 1 | 0.30 | $`0.8`$ |
| 2 | 0.60 | $`2/3\approx0.6667`$ |

从参考策略出发、保持学习率相同时，较大的系数给出较大的第一步更新，其总体最优点却更接近均匀参考策略。某一点的梯度大小与最优点的位置是两个不同问题。

<a id="chapter-14--144-算法与实现边界"></a>

## 14.4 算法与实现边界

```text
算法 14.1  固定偏好数据集上的原始 DPO

输入：偏好数据 D_pref，可训练策略 πθ，
      冻结的参考策略 π_ref，系数 β > 0。
目标：最小化式 (14.5) 的经验版本。

1. 可以预先计算参考策略的回答对数概率，
   使用与训练相同的分词器和模板。
2. 对训练批次重复：
     a. 读取 (x, y_w, y_l)。
     b. 使用 teacher forcing 计算每条回答当前的
        条件对数概率。
        对回答位置求和，一致地计入 EOS，
        并排除填充位置。
     c. u_w ← logπθ(y_w|x) - logπ_ref(y_w|x)。
        u_l ← logπθ(y_l|x) - logπ_ref(y_l|x)。
     d. L ← mean(softplus(-β(u_w-u_l)))。
     e. θ ← θ - α∇θL。
        参考概率和数据集条目均停止梯度。
3. 通过独立生成与评估选择检查点，
   不应只依据训练偏好准确率。
```

这里的 teacher forcing 指在给定回答的前缀上计算每个下一 token 的概率，无需重新生成回答。聊天模板、截断规则或 EOS 约定一旦改变，即使显示的文本看起来不变，所计算概率对应的事件也可能改变。

该损失同时存在建模与优化限制。循环偏好违反标量 Bradley–Terry 假设。确定性且可分的比较可能鼓励持续增大对数比间隔。固定数据无法直接评估训练后期新生成的回答。偏好分类与生成质量必须分别评估。[2,8]

<a id="chapter-14--145-选读理论比较有限的目标间隔"></a>

## 14.5 选读理论比较：有限的目标间隔

DPO 的逻辑斯蒂似然是一种建模选择。Identity Preference Optimization（IPO）提供了一个简短的对照：它的目标是在与行为分布 $`\mu`$ 产生的回答比较时获胜。[2] 本节用它澄清假设，不将其视为本书所研究的重要模型必须采用的额外训练方案。

对固定输入，定义

```math
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\qquad\text{(14.9)}
```

对这个有界偏好分数进行带参考正则化的优化：

```math
\max_\pi\left\{\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\right\},
\qquad \tau_{\mathrm{IPO}}>0.
\qquad\text{(14.10)}
```

由第 12 章可得最优对数比之差：

```math
\log\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}
{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\qquad\text{(14.11)}
```

若候选回答独立采自同一个 $`\mu`$，且交换回答对顺序后偏好概率互补，总体拟合问题给出

```math
L_{\mathrm{IPO}}(\theta)
=\mathbb E\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
\qquad\text{(14.12)}
```

记 $`\tau=\tau_{\mathrm{IPO}}`$。系数 $`1/2`$ 来自同时处理一次观测比较及其反向比较：它们的标签分别为 1 和 0，对数比之差分别为 $`h`$ 和 $`-h`$。因此，$`\tfrac12[(h-1/\tau)^2+(-h)^2]=(h-1/(2\tau))^2+1/(4\tau^2)`$。

为什么这个样本损失能够拟合式 (14.11)？令 $`f(y)=u_\theta(x,y)`$，因此 $`h(y,y')=f(y)-f(y')`$；再令 $`I`$ 表示 $`y`$ 是否获胜。当 $`y,y'\overset{\mathrm{iid}}\sim\mu`$，且比较概率互补时，

```math
\mathbb E[hI]
=2\,\mathrm{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
```

因此，以 $`I/\tau_{\mathrm{IPO}}`$ 和 $`(g(y)-g(y'))/\tau_{\mathrm{IPO}}`$ 为目标的两个平方损失具有相同的参数相关交叉项；二者之差相对于策略是常数。这个恒等式在对候选回答对取平均之后成立，并不表示每个回答对的两个目标都相等。要恢复完整的理想策略，还需要 $`\mu`$ 与 $`\pi_{\mathrm{ref}}`$ 的支持集匹配、模型能够表示目标，以及充分优化。任意筛选回答对未必保留这一总体论证。[2]

对于一个确定偏好方向的回答对，DPO 会持续偏向更大的间隔，式 (14.12) 则存在有限的最小点。设只有两个回答、参考分布均匀且 $`\tau_{\mathrm{IPO}}=0.5`$，目标间隔为 1，偏好回答的概率为 $`\sigma(1)\approx0.7311`$。这控制了该回答对的拟合，但不构成对策略变化或未观测回答的普遍约束。

<a id="chapter-14--146-选读替代方案反馈类型与回答分数"></a>

## 14.6 选读替代方案：反馈类型与回答分数

下面的替代方案展示了信息或目标的变化。对实际采用情况的核查，并未确认这些具体算法是本书涉及模型系列的核心训练方案。原始论文为方法定义提供依据，不能证明它们已广泛部署。[3–5] 理解表中的区别后，读者可以继续阅读第 14.7 节。

| 研究示例 | 改变的问题 | 需要检查的主要限制 |
|---|---|---|
| KTO | 能否在没有同输入回答对的情况下，对单个回答给出认可或不认可？ | 类别失衡、饱和及参考点估计 |
| ORPO | 能否将监督学习与基于归一化回答分数的比较结合？ | 分数的含义与监督 token 掩码 |
| SimPO | 能否在没有参考策略的情况下，以目标间隔比较归一化对数概率？ | 长度加权、分数尺度及残余长度效应 |

理解这些区别无需再引入一组实现方案。KTO 使用有界的 sigmoid 效用，其形式不同于 DPO 的对数似然；实际参考点估计和类别平衡都很重要。ORPO 将选中回答的拟合与归一化分数的几率比较结合。SimPO 则在平均 token 对数概率之间加入间隔进行比较。仅删除 DPO 的参考项，无法确定上述任何一种方法。[3–5]

值得保留的共同问题是长度归一化。定义 $`\overline\ell(y)=T^{-1}\log\pi_\theta(y\mid x)`$。它的指数是 token 概率的几何平均，并不构成归一化的完整回答分布。三 token 回答的总对数概率为 $`-3`$，两 token 回答的总对数概率为 $`-2.4`$ 时，总概率将较短回答排在前面；平均值 $`-1`$ 与 $`-1.2`$ 则反转了排序。各方法特有的损失可见原始论文；本章保留的共同结论是，改变回答分数会改变目标。

<a id="chapter-14--147-已采用的-dpo-方案筛选监督约束与新数据"></a>

## 14.7 已采用的 DPO 方案：筛选、监督约束与新数据

Llama 3 为核心思路提供了具体实现。其训练方案交替进行按奖励排序的回答筛选、SFT 与 DPO，并在六轮训练中更新数据。DPO 阶段会屏蔽格式 token，并加入选中回答的负对数似然项。[9] 这说明原始目标与实际生产训练方案需要分别描述。

设 $`M_t`$ 为明确规定的回答掩码，记 $`\ell_M(y)=\sum_t M_t\log\pi_\theta(a_t\mid s_t)`$。用相同掩码定义参考分数。一个示例组合目标为

```math
L_{\mathrm{pair+anchor}}
=-\log\sigma\!\left(\beta\left[
\ell_M(y_w)-\ell_{M,\mathrm{ref}}(y_w)
-\ell_M(y_l)+\ell_{M,\mathrm{ref}}(y_l)\right]\right)
+\alpha[-\ell_M(y_w)].
\qquad\text{(14.13)}
```

DPO 与 NLL 的掩码可以分别规定。式 (14.13) 仅为简化教学示例而使用共同掩码；报告并未确认两项使用相同的掩码和归约方式。

额外这一项直接鼓励拟合选中回答。回到第 14.3.1 节的两个分布，假设所有回答位置都计入分数，并取 $`\alpha=0.2`$。两者的 DPO 项相同，但监督约束项分别为 $`-0.2\log0.6\approx0.1022`$ 和 $`-0.2\log0.4\approx0.1833`$。组合损失现在更偏好选中回答概率较高的分布。这是在本章有限模型中的计算，不能证明在共享神经网络参数下，加入该项就能保证每个选中回答的概率单调提高。

Llama 3 公开的 NLL 系数为 0.2。[9] 复现时的数值效果还取决于 token 归约与掩码。特别是，从 $`\ell_M`$ 中排除已生成的格式或终止 token 后，得到的是掩码分数，与式 (14.8) 的完整回答对数概率不同。原本的奖励重参数化证明不能自动原样用于这个修改后的分数。用于稳定训练的实现选择与精确的分布恒等式应保持区分。

```text
算法 14.2  受迭代式模型训练方案启发的教学循环

1. 冻结候选生成检查点，并记录其版本。
2. 获取新的提示词、采样回答和比较判断。
3. 按需使用筛选出的高质量回答进行 SFT。
4. 初始化偏好训练策略，并记录其参考策略。
5. 使用明确规定的掩码，以及选用的选中回答似然项拟合偏好对；
   对候选生成与标签保持停止梯度。
6. 更新数据之前，独立评估新生成的回答。
```

这个循环解释了一种常见数据流，并未精确还原每个模型的参考策略、优化器安排或数据混合方式。即使 DPO 更新本身不调用奖励模型，奖励模型仍可能用于排列 SFT 候选。新数据集会减少与当前生成结果之间的部分不匹配，但无法消除评判模型偏差、选择效应，也不能免除独立评估。第 20 章将研究回答筛选诱导的数据分布。

<a id="chapter-14--148-在线与迭代偏好优化"></a>

## 14.8 在线与迭代偏好优化

固定数据集可能遗漏当前策略生成的回答。反复生成候选、获取比较并拟合更新后的数据，可以应对这种不断变化的覆盖问题。Llama 3 公开记录了这种迭代式数据收集。[9] Online AI Feedback（OAIF）与 Self-Rewarding Language Models 研究了具体的实验实现。它们有助于分析这一机制，但不能证明 Llama 3 使用了这些完全相同的算法。[6,7]

```text
算法 14.3  使用固定参考策略的在线 DPO 教学流程

固定 π_ref，选择独立比较器 Judge，并初始化 πθ。

重复：
  1. 采样提示词，使用当前策略快照生成两个或更多回答。
  2. 从 Judge 获取 (x, y_w, y_l)。
     按明确规则处理平局与无效回答。
  3. 冻结这些回答与标签。
     按规定次数执行算法 14.1 的更新。
  4. 独立评估生成质量，并采样下一批数据。
```

比较器可以是人类、另一个语言模型、奖励模型，也可以是包含程序验证的过程。改变比较器的来源本身，不会改变 DPO 损失。在线生成同样无法保证反馈可靠或探索充分。

<a id="chapter-14--1481-在线采样不能决定梯度"></a>

### 14.8.1 在线采样不能决定梯度

设 $`\ell_\theta`$ 为偏好损失。如果定义

```math
F(\theta)
=\mathbb E_{y_1,y_2\sim\pi_\theta}[\ell_\theta(y_1,y_2)],
```

完整导数通常同时包含

```math
\nabla F
=\mathbb E\left[
\nabla_\theta\ell_\theta
+\ell_\theta\left(
\nabla_\theta\log\pi_\theta(y_1)
+\nabla_\theta\log\pi_\theta(y_2)
\right)
\right].
\qquad\text{(14.14)}
```

这里省略了输入，候选回答在给定输入时条件独立，比较器的条件分布保持固定。如果比较器具有随机性，期望还包括其标签。

实际在线 DPO 通常对候选生成和标注停止梯度，仅保留 $`\nabla_\theta\ell_\theta`$。OAIF 明确规定了这一选择。[6] 这是先重新采样、再拟合当前比较的迭代过程，通常无法无偏估计式 (14.14) 的完整导数。仅有在线采样，也不会使它成为 REINFORCE 更新。

必须依据该过程自身的更新规则理解它。分别记录采样分布、拟合损失和梯度路径，才能准确比较算法。

<a id="chapter-14--1482-固定参考策略与更新参考策略"></a>

### 14.8.2 固定参考策略与更新参考策略

使用同一个固定 $`\pi_{\mathrm{ref}}`$ 时，相对参考策略的目标在各轮之间保持原有含义。如果每轮都将参考策略替换为上一轮策略，就会形成一系列相对于局部参考策略的目标。各阶段的小变化可以累积成很大的整体变化。报告“迭代 DPO”时应区分这些配置。

如果反馈模型也发生变化，就必须将策略改进与评价标准的变化分开。独立留出评估、外部可验证任务和固定比较器，有助于识别这种区别。反复使用模型自身不断变化的评估器给它评分，不足以证明持续改进。

<a id="chapter-14--149-选择要研究或实现的目标"></a>

## 14.9 选择要研究或实现的目标

| 训练决策 | 需要检查的机制 | 所需评估 |
|---|---|---|
| 拟合已有比较数据集 | DPO、参考分布与回答对覆盖 | 留出比较数据，以及独立评判的新生成回答 |
| 保持对选中回答的拟合 | 具有独立掩码与归约方式的显式监督似然项 | 选中回答似然、格式、任务成功率与偏好质量 |
| 跨轮次更新比较数据 | 候选策略、评判模型、保留规则与参考更新安排 | 分别评估数据新鲜度和目标变化的影响 |
| 将在线 RL 与偏好拟合结合 | 各阶段的奖励、数据和优化器 | 在可比数据与计算预算下开展阶段消融 |
| 改变反馈假设 | 第 14.5–14.6 节的可选目标 | 证明新信息或分数适合实际任务的证据 |

有用的比较应尽可能固定初始化、提示词、反馈、token 预算与评估。同时改变数据和损失，无法单独识别损失的影响。在线与离线对齐的研究提供了这种区别的受控实验示例，其结论限于相应设置。[8] Llama 4 官方公开的 SFT → 在线 RL → DPO 顺序，也说明这些阶段可以互相补充；该报告并未给出通用排名，也未说明其 RL 优化器。[10]

<a id="chapter-14--1410-问答"></a>

## 14.10 问答

**DPO 属于强化学习吗？**

它与 KL 正则化奖励最大化具有精确的数学联系，也常在广义 RLHF 或偏好对齐框架中讨论。原始 DPO 直接在固定比较数据上训练，不包含 REINFORCE 或 PPO 中的在线轨迹采样与策略梯度循环。描述它的目标、数据和更新方式，比单独赋予一个分类标签更有信息量。

**去掉独立奖励模型，是否也就消除了奖励过度优化？**

隐式奖励和偏好损失仍然反映有限样本、分布偏移与错误标签的影响。去掉一个网络，不会消除偏好建模的统计假设。

**删除 DPO 的参考项能得到 SimPO 吗？**

SimPO 还引入平均 token 对数概率与目标间隔。仅移除参考项，并未规定这些选择。

**在线 DPO 能取代 PPO 或 GRPO 吗？**

这些方法使用不同的反馈与更新机制。可验证奖励、昂贵的比较、多轮环境和采样预算都会影响选择。这些方程不能推出普遍的替代关系。

**SFT 与偏好优化能否结合？**

可以。Llama 3 明确在 DPO 中加入选中回答的 NLL。[9] 第 14.7 节说明了这一项为何能够补充单个相对间隔所缺少的信息。应报告组合目标、掩码与损失归约方式，避免将效果完全归因于未经修改的 DPO。

<a id="chapter-14--1411-习题与解题要点"></a>

## 14.11 习题与解题要点

<a id="chapter-14--习题-141配分函数的抵消"></a>

### 习题 14.1：配分函数的抵消

令 $`R(y_A)=2`$、$`R(y_B)=1`$、$`\beta=1`$。使用第 12 章的最优策略，计算

```math
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
```

**解题要点。** 两项分别为 $`2-\log Z`$ 和 $`1-\log Z`$，因此差为 1，比较概率为 $`\sigma(1)`$。计算这一差值不需要枚举其他回答，也不需要求 $`Z`$。

<a id="chapter-14--习题-142偏好顺序与完整分布"></a>

### 习题 14.2：偏好顺序与完整分布

参考概率为 $`(0.5,0.25,0.25)`$。为什么 $`(0.6,0.25,0.15)`$ 与 $`(0.4,0.5,0.1)`$ 在单个样本 $`y_A\succ y_C`$ 上具有相同的 DPO 损失？

**解题要点。** 两个策略都满足 $`\pi(y_A)/\pi(y_C)=4`$，参考比率为 2，因此二者均有 $`h=\log2`$。一个相对比率无法确定整个三回答分布。

<a id="chapter-14--习题-143有限间隔选做"></a>

### 习题 14.3：有限间隔（选做）

两个回答的参考概率均为 $`1/2`$。令 $`\tau_{\mathrm{IPO}}=1`$，考虑一个确定的偏好方向。求使样本平方损失最小的偏好回答概率。

**解题要点。** 最优间隔为 $`h=1/2`$，因此 $`\pi_w/\pi_l=e^{1/2}`$，$`\pi_w=\sigma(1/2)\approx0.6225`$。

<a id="chapter-14--习题-144掩码分数与回答概率"></a>

### 习题 14.4：掩码分数与回答概率

假设生成的 EOS 为完整回答对数概率贡献一项 $`\log\pi_\theta(\mathrm{EOS}\mid s)`$。如果从 DPO 分数中去掉这一项，剩余分数能否原样代入概率恒等式 (14.2)？

**解题要点。** 不能。剩余的和遗漏了一个生成动作的概率。它可以定义一种有用的训练分数，但通常不再是原完整回答事件的对数概率。任何等价性结论都必须分析修改后的目标。

<a id="chapter-14--习题-145完整概率与几何平均"></a>

### 习题 14.5：完整概率与几何平均

两个回答的长度分别为 2 和 4，每个 token 的条件概率都为 $`0.5`$。求完整回答概率与几何平均值。几何平均值相等，是否能证明生成这两个回答的概率相等？

**解题要点。** 完整概率分别为 $`0.25`$ 和 $`0.0625`$，几何平均值均为 $`0.5`$。归一化分数相等，不意味着完整回答概率相等。

<a id="chapter-14--习题-146在线采样的梯度"></a>

### 习题 14.6：在线采样的梯度

为什么从当前策略采样回答，不能证明仅通过偏好损失反向传播就能得到 $`\nabla F`$？

**解题要点。** 采样分布也依赖参数，其导数产生式 (14.14) 中的得分函数项。对采样停止梯度，会定义另一种需要单独分析的更新规则。

<a id="chapter-14--习题-147选中回答的监督约束"></a>

### 习题 14.7：选中回答的监督约束

使用习题 14.2 中的两个策略，在它们相同的 DPO 损失上加入 $`-\alpha\log\pi_\theta(y_A\mid x)`$。对任意 $`\alpha>0`$，哪个策略更优？这是否对下一次神经网络梯度更新提供保证？

**解题要点。** 将 $`y_A`$ 的概率设为 $`0.6`$ 的策略，监督约束损失小于将其设为 $`0.4`$ 的策略。这是在两个固定分布之间进行的比较。共享参数、其他回答对及有限优化步长，使它无法转化为对每条回答更新的保证。

<a id="chapter-14--参考文献"></a>

## 参考文献

1. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023；核对版本：arXiv v3，2024 年 7 月 29 日。第 3–5 节与附录 A.1–A.3；式 (4)–(7) 给出奖励参数化与损失，式 (7) 后的无编号展示公式给出本章使用的梯度。该版本的附录 A.4 存在符号不一致，包括其 PDF 印刷页码第 17 页；本章直接对所述损失求导，结果与第 4 节的梯度一致。[论文](https://arxiv.org/html/2305.18290v3) · [同版本 PDF](https://arxiv.org/pdf/2305.18290v3)。
2. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. 首次发表于 2023 年；AISTATS 2024；核对版本：arXiv v2，2023 年 11 月 22 日。第 4–5 节、定理 2、命题 3 与式 (8)–(17)：IPO 的目标、支持集假设与采样平方损失。[论文](https://arxiv.org/html/2310.12036v2)。
3. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024；核对版本：arXiv v3，2024 年 9 月 3 日。第 4.1 节、式 (8) 与“KL Estimate”：不成对反馈、停止梯度的参考点及其有偏批次近似。[论文](https://arxiv.org/html/2402.01306v3)。
4. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024。关于组合似然目标与偏好目标的选读比较。[会议论文](https://aclanthology.org/2024.emnlp-main.626/) · [核对的 arXiv v2 版本](https://arxiv.org/html/2403.07691v2)。
5. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024。关于长度归一化评分与目标间隔的选读比较。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) · [核对的 arXiv v2 版本](https://arxiv.org/html/2405.14734v2)。
6. Guo et al. *Direct Language Model Alignment from Online AI Feedback*. 2024；核对版本：arXiv v2，2024 年 2 月 29 日。第 3 节与算法 1 明确规定对采样与标注停止梯度。[论文](https://arxiv.org/html/2402.04792v2)。
7. Yuan et al. *Self-Rewarding Language Models*. 首次发表于 2024 年；核对版本：arXiv v3，2025 年 3 月 28 日。第 2.2–2.4 节：反馈构造与迭代训练。[论文](https://arxiv.org/html/2401.10020v3)。
8. Tang et al. *Understanding the performance gap between online and offline alignment algorithms*. 2024；核对版本：arXiv v1。第 5–7 节分析分类、生成与采样分布。本章据此说明这些量需要分别评估，不据此声称存在普遍的实证排名。[论文](https://arxiv.org/html/2405.08448v1)。

9. Grattafiori et al. *The Llama 3 Herd of Models*. 2024；核对版本：arXiv v3。第 4.1.2–4.1.6 节记录了按奖励排序的 SFT、使用格式 token 掩码与选中回答 NLL 的 DPO，以及迭代式数据收集。[官方报告](https://arxiv.org/html/2407.21783v3)。
10. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025。“Post-training our new models”部分给出 SFT → 在线 RL → DPO 的阶段顺序。[官方文章](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)。

有限候选计算、共同计算模板以及完整在线采样导数的讲解都是教学构造。各具名方法的精确目标均归于其原始论文。本章明确列出的掩码和记号是教学约定，未经核验为每个实现的默认设置。

---

[上一章：PPO 与 RLHF](#chapter-13) · [目录](#contents) · [下一章：REINFORCE、RLOO 与 GRPO](#chapter-15)

---

<a id="chapter-15"></a>

<a id="chapter-15--第-15-章-从-reinforce-到-rloo-与-grpo"></a>

# 第 15 章 从 REINFORCE 到 RLOO 与 GRPO

> 本章接续原书第 9、10 章及本补充教材第 13 章。我们将用同一个策略梯度恒等式理解无需训练价值网络的方法，重点讨论如何构造基线、留一法估计与减去组均值有何区别，以及归一化和裁剪如何改变更新。

<a id="chapter-15--151-动机每个-token-都需要价值估计吗"></a>

## 15.1 动机：每个 token 都需要价值估计吗？

第 13 章用价值函数 $`V_\phi(s_t)`$ 估计从回答前缀出发可获得的回报，再用 GAE 把这些估计转换成每个 token 的优势。训练价值函数需要内存、计算和数据。如果任务只在整个回答生成完毕后才提供奖励，一个自然的问题是：能否直接利用完整回答及其最终奖励更新策略？

原书第 9 章介绍的 REINFORCE 给出了答案。回答的对数概率等于各 token 对数概率之和，因此，回答层面的奖励可以为每个生成动作提供策略梯度估计。价值网络是估计未来回报和降低方差的一种方法，策略梯度恒等式本身并不要求使用价值网络。REINFORCE 的原始论文奠定了这一方法的基础 [6]。

去掉价值网络后，还需要回答两个问题。第一，同一提示下的回答获得差异很大的奖励时，如何降低更新的方差？第二，所有采样回答的奖励都相同时，相对比较如何提供学习信号？我们先用留一法基线说明估计原理，再讨论重要模型训练流程采用的组相对更新 [1, 2]。

GRPO 是本章的核心示例，因为 DeepSeek-R1、Qwen2.5 和初版 Qwen3 报告都明确将它列为训练方法 [3, 9, 10]。这些模型的数据、奖励组合和训练阶段各不相同，共用一个优化器名称并不能说明完整的训练方案。RLOO 也有与已部署模型训练相关的记录：Command A 报告同时使用离线 CoPG 和在线同策略 CoPG，并指出同策略情形等价于 RLOO [12]。本章保留基线推导，既说明这一联系，也帮助理解组内均值为何会改变有限样本估计。其他基线和批次归一化变体作为选读示例。

前面的推导统一假设：奖励函数 $`R(x,y)`$ 在采样和更新期间固定，$`\gamma=1`$，暂不包含 KL 项。需要时，我们会明确加入 KL 正则。回答遵循第 11 章的有限生成预算与终止约定，因此样本空间既包括正常终止的回答，也包括明确标记的截断结果。

<a id="chapter-15--152-整段回答的策略梯度"></a>

## 15.2 整段回答的策略梯度

给定提示 $`x`$，策略生成回答

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

长度 $`T`$ 计入所有实际采样的动作，包括已生成的 EOS。先固定 $`x`$，考虑

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

假设求导与求和可以交换，且得分函数在采样所用的支持集上有定义。对于本章的有限样本空间示例，严格为正的 softmax 概率满足这些条件。利用 $`\nabla p=p\nabla\log p`$，得到

```math
\begin{aligned}
\nabla_\theta J_x
&=\sum_y \pi_\theta(y\mid x)R(x,y)
      \nabla_\theta\log\pi_\theta(y\mid x)\\
&=\mathbb E_{y\sim\pi_\theta}
  \left[R(x,y)\sum_{t=1}^{T}
  \nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(15.3)}
```

再对 $`x\sim\mathcal D`$ 取期望，就得到训练分布上的梯度。式 (15.3) 也说明了离散生成如何用于基于梯度的学习：先采样 token、计算奖励，再对这些 token 的对数概率求导。求导不经过离散采样操作或验证器。

<a id="chapter-15--1521-为什么同一个奖励可以用于所有-token"></a>

### 15.2.1 为什么同一个奖励可以用于所有 token？

假设导航回答为 **R D STOP**，最终成功奖励为 $`1`$。它在式 (15.3) 中的贡献为

```math
\nabla\log\pi_\theta(R\mid x)
+\nabla\log\pi_\theta(D\mid x,R)
+\nabla\log\pi_\theta(STOP\mid x,R,D).
```

三项的系数相同，但动作和作为条件的前缀各不相同。提高成功回答的概率会涉及这三个条件分布。

该估计器在期望意义上成立。不过，单个成功回答无法说明哪个动作对成功贡献最大。这就是终局奖励带来的信用分配难题。

如果中间步骤也有奖励，因果关系允许我们使用从当前动作开始的回报：

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

原因如下：给定 $`a_t`$ 之前的历史，过去的奖励已经确定，而 $`\nabla\log\pi_\theta(a_t\mid s_t)`$ 的条件期望为零，因此过去奖励对期望梯度的贡献为零。只有终局任务奖励时，每个 $`G_t`$ 都等于 $`R`$。存在 token 级 KL 惩罚时，各位置之后累积的剩余惩罚通常不同。

<a id="chapter-15--1522-一个可以精确计算的梯度"></a>

### 15.2.2 一个可以精确计算的梯度

继续使用贯穿本补充教材的三个导航回答：

| 回答 | token 序列 | 概率 | 奖励 |
|---|---|---:|---:|
| $`y_A`$ | **R D STOP** | $`0.50`$ | $`1`$ |
| $`y_B`$ | **D R STOP** | $`0.25`$ | $`1`$ |
| $`y_C`$ | **R STOP** | $`0.25`$ | $`0`$ |

在这次计算中，用 logits 为 $`z_A,z_B,z_C`$ 的 softmax 策略表示三个完整回答：

```math
p_j=\frac{e^{z_j}}{\sum_ke^{z_k}}.
```

期望奖励为 $`J=0.5+0.25=0.75`$。由

```math
\frac{\partial\log p_i}{\partial z_j}
=\mathbf1\{i=j\}-p_j,
```

可得

```math
\frac{\partial J}{\partial z_j}=p_j(R_j-J),
\qquad
\nabla_zJ=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(15.5)}
```

两个成功回答的 logit 都应增大，失败回答的 logit 应减小。这个精确向量为考察随机估计器提供了参照。

单次随机采样算出的梯度不必等于式 (15.5)。仅凭这种差异无法判断估计器有偏。偏差考察的是在同一参数值处重复采样时的期望。

<a id="chapter-15--153-基线改变了什么"></a>

## 15.3 基线改变了什么

设给定 $`x`$ 后，$`b(x)`$ 与当前随机回答 $`y`$ 独立。于是

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0.
```

因此

```math
\mathbb E_y[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)]
=\nabla J_x.
\qquad\text{(15.6)}
```

这是原书第 10 章基线不变性在回答层面的形式。减去基线把奖励表示成相对于某个参照值的差，同时保持期望梯度不变。

基线可以来自移动平均、同一提示下的其他回答、贪心解码回答或价值网络，也可以依赖当前参数。只要基线不依赖当前采样回答，式 (15.6) 在每个固定参数值处仍然成立。不过，在策略梯度更新中，应把基线视为系数并停止其梯度。若对 $`(R-b_\theta)\log\pi_\theta`$ 的所有因子求导，就会额外引入 $`-\nabla b_\theta\log\pi_\theta`$。

因此，一种常见的损失实现为

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

其中 $`\mathrm{sg}`$ 保留表达式的数值并停止其梯度。最小化这个损失会沿估计的奖励梯度方向上升。

既然基线不改变均值，为什么要引入它？再看三个回答的示例。将单样本的 logit 梯度写成 $`g_b=(R-b)(e_y-p)`$，其中 $`e_y`$ 是采样回答对应的独热向量。直接枚举得到

```math
\mathrm{tr}\,\mathrm{Cov}(g_b)
=\mathbb E\|g_b\|^2-\|\mathbb E g_b\|^2
=0.3515625-0.8125b+0.625b^2.
```

| 基线 $`b`$ | 梯度均值 | 总方差 |
|---|---|---:|
| $`0`$ | $`(0.125,0.0625,-0.1875)`$ | $`0.3515625`$ |
| 平均奖励 $`0.75`$ | 相同 | $`0.09375`$ |
| $`0.65`$ | 相同 | $`0.0875`$ |
| $`2`$ | 相同 | $`1.2265625`$ |

例如，采到 $`y_A`$ 时，梯度的平方范数为

```math
(1-b)^2\|(0.5,-0.25,-0.25)\|^2=0.375(1-b)^2.
```

另两个结果按相同方法处理，再按各自概率加权。合适的基线能减小有限样本估计的离散程度，选择不当的基线则可能增大方差。基线不变性确定了均值，基线是否有用还需要单独计算方差。

---

**进一步讨论：平均奖励是方差最小的基线吗？**

固定 $`x`$，记 $`u(y)=\nabla\log\pi_\theta(y\mid x)`$。由于基线不改变梯度均值，最小化梯度协方差矩阵的迹等价于最小化

```math
F(b)=\mathbb E[(R-b)^2\|u\|^2].
```

对标量 $`b`$ 求导得

```math
F'(b)=2b\mathbb E\|u\|^2-2\mathbb E[R\|u\|^2].
```

若 $`\mathbb E\Vert u\Vert ^2>0`$，则 $`F''(b)=2\mathbb E\Vert u\Vert ^2>0`$，唯一的最小值点为

```math
b^*(x)=\frac{\mathbb E[R\|u\|^2]}{\mathbb E[\|u\|^2]}.
\qquad\text{(15.8)}
```

因此，最优标量基线按得分梯度的平方范数对奖励加权。当 $`\mathrm{Cov}(R,\Vert u\Vert ^2)=0`$ 时，它等于普通平均奖励；得分梯度范数为常数是一个充分条件。

在本例中，$`\mathbb E[R\Vert u\Vert ^2]=0.40625`$，$`\mathbb E\Vert u\Vert ^2=0.625`$，因此 $`b^*=0.65`$。若分母为零，得分梯度几乎处处为零，所有基线都给出零梯度。

本章针对回答层面的估计器推导了式 (15.8)。Greensmith、Bartlett 和 Baxter [8] 系统讨论了基线降低方差的理论，其中包括平均奖励不一定最优这一结论。他们研究的是持续过程，将其结论用于具体的有限回答公式之前，需要核对假设。

---

<a id="chapter-15--1531-选读示例贪心回答基线"></a>

### 15.3.1 选读示例：贪心回答基线

ReMax [5] 使用另行解码的贪心回答：

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

固定参数并确定性地处理并列选择时，这个基线与计算得分梯度所用的随机回答独立，因此在停止其梯度后满足式 (15.6)。若贪心回答成功，采样到的失败回答会得到负系数；若贪心回答失败，采样到的成功回答仍得到正系数。额外生成需要计算成本，也不保证降低方差。贪心回答不属于额外的同策略随机样本。

<a id="chapter-15--154-rloo用其他回答构造基线"></a>

## 15.4 RLOO：用其他回答构造基线

对一个提示 $`x`$，独立采样 $`K\ge2`$ 个回答 $`y_1,\ldots,y_K`$，得到奖励 $`R_1,\ldots,R_K`$。构造当前回答的基线时，将它自身排除：

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

由此得到估计器

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

LOO 是 *leave one out*（留一法）的缩写。排除回答 $`i`$ 后，给定提示时，它的基线与该回答独立。为验证这一点，令 $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$。对于 $`j\ne i`$，

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

因此，每个求和项都保留正确的期望梯度，对这些项求平均也同样成立。

这一结论要求独立的同策略采样、固定奖励，且不使用裁剪或额外的随机归一化。多样本基线早于它在 LLM 对齐中的应用：Kool、van Hoof 和 Welling 在结构化预测中讨论过这一估计器 [7]，Ahmadian 等人则研究了它在 LLM 中的应用 [1]。

<a id="chapter-15--1541-减去组均值为什么不同"></a>

### 15.4.1 减去组均值为什么不同

令 $`\bar R=K^{-1}\sum_iR_i`$。简单变形可得

```math
R_i-b_{-i}=\frac{K}{K-1}(R_i-\bar R).
\qquad\text{(15.12)}
```

因此，减去包含当前回答的组均值而不乘修正系数，得到

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

当 $`K`$ 固定时，这个差异是统一的乘法因子，通常可以吸收到学习率中。不过，所得数值梯度对 $`\nabla J_x`$ 的估计仍然有偏。若各提示的组大小不同，这个因子还会改变提示之间的相对权重。再除以随机的组标准差会引入额外变化，上述证明不涵盖这种情况。

<a id="chapter-15--1542-一组完整计算"></a>

### 15.4.2 一组完整计算

假设四次独立采样得到 $`y_A,y_B,y_C,y_C`$，奖励为 $`(1,1,0,0)`$。独立采样允许回答重复出现。

| 样本 | $`R_i`$ | $`b_{-i}`$ | RLOO 系数 | 组中心化系数 |
|---|---:|---:|---:|---:|
| $`y_A`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| $`y_B`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| 第一个 $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |
| 第二个 $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |

四个 RLOO 系数之和为零。由 $`\nabla_z\log p_i=e_i-p`$，共同的 $`-p`$ 项抵消，得到

```math
\widehat g_{\mathrm{LOO}}=(1/6,1/6,-1/3),
\qquad
\widehat g_{\mathrm{centered}}=(1/8,1/8,-1/4).
\qquad\text{(15.14)}
```

两者相差因子 $`4/3`$，与式 (15.12) 一致。两个样本向量都不等于式 (15.5) 的精确梯度。对所有可能的采样组按概率求 RLOO 估计器的平均值，才能恢复该梯度。

<a id="chapter-15--算法-151基本同策略-rloo"></a>

### 算法 15.1：基本同策略 RLOO

~~~text
输入：策略 πθ，提示分布 D，固定奖励 R，组大小 K ≥ 2

重复：
    采样一批提示 x。
    对每个 x，从 πθ 独立生成 K 个完整回答。
    计算 Ri，并令 bi = (sum_j Rj - Ri) / (K - 1)。
    令 Ai = stop_gradient(Ri - bi)。
    构造 L = -对提示和回答取平均
             [Ai × sum_t log πθ(ai,t | si,t)]。
    对 L 执行一步梯度下降。
    重新生成数据。
~~~

对同一批生成数据进行多次更新时，第一次更新之后使用的就是旧策略数据。这种复用需要明确指定代理目标、重要性比率或其他修正。RLOO 基线可以与 PPO 裁剪组合使用，但应把其性质作为组合方法的性质来分析。

<a id="chapter-15--155-grpo组相对系数与裁剪目标"></a>

## 15.5 GRPO：组相对系数与裁剪目标

原始 GRPO 对每个提示采样多个回答，用组内中心化和标准化替代价值网络 [2]。后续方案可以修改这些组成部分：DeepSeek-V3.2 明确使用中心化奖励，并去掉组标准差因子 [11]。本章先分析原始公式，以便理解同一名称下的这些变化。为使计算明确，我们采用总体标准差：

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

若实现在方差的分母中使用 $`K-1`$，就会得到不同的系数，因此必须说明约定。

在终局奖励版本中，回答 $`i`$ 内每个生成 token 都使用相同的 $`\widehat A_i`$。DeepSeekMath 还描述了过程奖励版本。因此，“GRPO 在整个回答中始终使用恒定优势”这一说法，只适用于本章讨论的终局奖励设定。

冻结用于采样的旧策略快照 $`\pi_{\mathrm{old}}`$，定义

```math
\rho_{i,t}(\theta)=
\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
     {\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})},
\quad
\ell_\epsilon(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}.
\qquad\text{(15.16)}
```

原始 GRPO 代理目标的一种形式为

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

这个表达式包含四项不同的选择：组相对系数、token 级概率比、回答内部平均，以及向参考策略施加的正则化。第 16 章将逐项改变这些选择。

<a id="chapter-15--1551-标准化改变了什么"></a>

### 15.5.1 标准化改变了什么？

对于奖励 $`(1,1,0,0)`$，组均值与总体标准差都为 $`0.5`$。忽略数值稳定项，标准化系数为 $`(1,1,-1,-1)`$。若暂时省略裁剪、KL 和 $`1/T_i`$，相应的样本 logit 梯度为 $`(1/4,1/4,-1/2)`$，是中心化估计的两倍。

对于成功比例为 $`\hat p\in(0,1)`$ 的二元奖励组，

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},
\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

一个成功回答在成功样本较少的组中会得到更大的正系数。这可能有助于从较难的提示中学习，但也改变了提示和样本的权重。仅凭这一点，无法说明方差更低，也无法说明它更接近原始期望奖励的梯度。

罕见成功回答的系数较大，也不意味着其对应提示的期望贡献较大。成功罕见时，大部分组可能没有任何成功回答。既要考察系数，也要考察观察到相应采样组的概率。

**即使只有一个提示，标准化也能改变方向吗？** 保持三个回答的概率 $`p=(1/2,1/4,1/4)`$，使用第 12 章的路线偏好奖励 $`R=(2,1,0)`$。独立采样 $`K=2`$ 个回答，在采样策略处计算梯度，省略长度平均、裁剪和 KL。取数值稳定项趋于零的极限，并将同奖励组的系数定义为零。

对于两个不同回答，无论奖励差多大，标准化系数都是 $`+1,-1`$。因此，平均后的 logit 梯度为 $`(e_{\mathrm{higher}}-e_{\mathrm{lower}})/2`$。把每对回答的两种采样顺序合并，得到：

| 无序采样对 | 包含两种顺序的概率 | 标准化样本梯度 |
|---|---:|---|
| $`A,B`$ | $`1/4`$ | $`(1/2,-1/2,0)`$ |
| $`A,C`$ | $`1/4`$ | $`(1/2,0,-1/2)`$ |
| $`B,C`$ | $`1/8`$ | $`(0,1/2,-1/2)`$ |
| 两个回答相同 | $`3/8`$ | $`(0,0,0)`$ |

于是

```math
\mathbb E[\widehat g_{\mathrm{standardized}}]
=(1/4,-1/16,-3/16),\qquad
\nabla_zJ=(3/8,-1/16,-5/16).
```

第二个向量由 $`J=5/4`$ 和 $`\partial J/\partial z_j=p_j(R_j-J)`$ 得到。两个向量不平行，因此无法通过统一调整学习率使它们相等。当 $`K=2`$ 时，标准化消除了奖励差为一和为二的区别。这个具体例子展示了有限组带来的影响；前面的 RLOO 无偏性证明无法延伸到含随机标准差分母的情形。

<a id="chapter-15--1552-样本-kl-项及其条件"></a>

### 15.5.2 样本 KL 项及其条件

DeepSeekMath 使用下面的非负样本表达式：

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

不等式 $`u-1\ge\log u`$ 保证了非负性。在固定状态下，假设当前策略与参考策略具有相同的有限支持集，并在该支持集上严格为正。若 $`a\sim\pi_\theta(\cdot\mid s)`$，则

```math
\mathbb E_{a\sim\pi_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)).
\qquad\text{(15.20)}
```

这是因为 $`\mathbb E_{\pi_\theta}u=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1`$。共同支持集这一条件很重要：若参考策略在当前策略支持集之外分配了概率，关于 $`\mathbb E u`$ 的这个等式就不再成立。

GRPO 通常会复用来自 $`\pi_{\mathrm{old}}`$ 的样本。策略改变后，式 (15.20) 的采样条件就不再严格成立。此外，KL 数值的无偏估计与 KL 梯度的无偏估计是两个不同问题。对冻结的样本求导，不会包含采样分布的导数。

---

**进一步讨论：为什么直接求导会得到不同的 KL 梯度？**

固定状态，记 $`p_\theta(a)=\pi_\theta(a\mid s)`$、$`q(a)=\pi_{\mathrm{ref}}(a\mid s)`$，并假设二者具有共同的有限支持集且在其上严格为正。对于已经采样的动作，

```math
\nabla_\theta(u-\log u-1)
=(1-u)\nabla_\theta\log p_\theta(a).
```

即使该动作来自当前 $`p_\theta`$，直接求导后的期望也是

```math
\begin{aligned}
\mathbb E_{p_\theta}[\nabla_\theta\widehat k]
&=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]
-\mathbb E_q[\nabla_\theta\log p_\theta]\\
&=-\mathbb E_q[\nabla_\theta\log p_\theta]
=\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta).
\end{aligned}
```

它一般不同于 $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$。式 (15.20) 中期望的总导数还包含一个得分函数项：

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

这里推导这些恒等式，是为了区分所估计的数值与实现得到的梯度。它们并未断言原始 GRPO 代理目标给出了当前策略前向 KL 的精确梯度。使用旧策略样本时，即使是直接导数与反向 KL 之间的恒等式，也必须根据实际采样分布重新检验。

---

对于小词表，教学实现可以精确计算条件 KL。复现论文时，则必须核对论文实际使用的样本表达式、权重和停止梯度方式。在旧前缀处精确计算条件 KL，也不会自动修正前缀分布。

DeepSeek-V3.2 针对这个具体的实现问题，在求导之前，将样本 KL 表达式乘以当前策略相对于行为策略的 token 概率比 [11]。这个概率比必须参与求导。为说明原因，固定前缀 $`s`$，记 $`p_\theta=\pi_\theta(\cdot\mid s)`$、$`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$。令 $`\mu`$ 为冻结的行为分布，并假设它与二者具有相同的有限支持集且在其上严格为正。定义 $`w=p_\theta/\mu`$，则

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

第二行可以先将乘积写成 $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$，再求导得到。在冻结的 $`\mu`$ 下对该导数取平均，就得到前向 KL 的梯度。将 $`w`$ 换成 $`\mathrm{sg}(w)`$ 会保留前向计算的数值，但会失去这个梯度性质：剩下的是上面分析的直接导数，经过重加权后对应于 $`p_\theta`$。

例如，令 $`p_\theta=(0.8,0.2)`$、$`q=(0.5,0.5)`$、$`\mu=(0.6,0.4)`$，并采用参数化 $`p_\theta(1)=\sigma(z)`$。正确的前向 KL 导数为 $`0.8(0.2)\log4\approx0.2218`$；停止概率比的梯度则得到 $`0.8-0.5=0.3`$。仅凭 KL 的数值无法区分这两种更新。

这项修正针对固定记录前缀处的条件动作分布，其本身不会修正该前缀的采样方式。第 19 章将进一步讨论这一区别。

最后，$`\pi_{\mathrm{old}}`$ 与 $`\pi_{\mathrm{ref}}`$ 承担不同职责。前者表示采样时的旧策略快照，后者规定正则化所参照的策略。第 12、19 章将更详细地讨论这些目标与分布修正。

<a id="chapter-15--算法-152终局奖励-grpo-的基本循环"></a>

### 算法 15.2：终局奖励 GRPO 的基本循环

~~~text
输入：策略 πθ，参考策略 πref，提示分布 D，组大小 K

重复：
    冻结 πold ← πθ。
    对每个采样提示，从 πold 独立生成 K 个回答。
    保存每个生成 token 的旧对数概率。
    计算各 Ri；计算组均值、标准差和 Ai。
    冻结 Ai、旧对数概率、采样 token 和掩码。

    使用这一批数据，执行指定次数的参数更新：
        计算当前 token 的对数概率。
        计算 ρ = exp(current_logp - old_logp)。
        构造基于最小值的裁剪项，保留 Ai 的符号。
        加入明确选定的 KL 项。
        对生成 token 求和，将每条回答除以各自的 Ti，
        再对回答取平均。
        最大化式 (15.17)。

    丢弃旧数据，或使用明确的离策略方案处理旧数据。
~~~

提示词 token 和填充 token 不属于生成动作。实际生成的 STOP/EOS token 属于动作，应计入 $`T_i`$。受生成预算限制而截断的回答没有采样出 EOS，不能额外添加。赋给截断回答的奖励也是目标的一部分。

<a id="chapter-15--156-同奖励组与探索"></a>

## 15.6 同奖励组与探索

如果组内每个回答的奖励都相同，则所有中心化奖励都为零。稳定项 $`\varepsilon_{\mathrm{num}}`$ 可以防止除以零，但无法产生任务学习信号。KL 或熵项仍可能具有非零梯度。因此，准确的结论是组相对任务奖励项为零。

对于各次独立回答成功概率为 $`p`$ 的提示，二元奖励组同时包含成功与失败回答的概率为

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.21)}
```

当 $`p=0.1`$、$`K=4`$ 时，该概率为 $`0.3438`$。将 $`K`$ 增大到 $`8`$，概率约为 $`0.5695`$，同时生成回答的数量也翻倍。若 $`p=0`$，任何有限组大小都无法产生成功回答。此时可能需要改进初始策略、任务课程、采样分布或反馈。

全成功组仍可能包含有意义的长度或工具成本差异。只有所选奖励将这些差异映射成同一数值时，这些差异才会消失。引入新的奖励组成部分应对应明确的任务要求。

<a id="chapter-15--157-选读比较批次层面的归一化"></a>

## 15.7 选读比较：批次层面的归一化

---

**选读：用 REINFORCE++ 说明归一化范围的选择**

REINFORCE++ 的一个基本版本 [4] 构造回报，并在全局批次的有效 token 上进行标准化：

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.22)}
```

它使用 PPO 式裁剪代理目标，无需 critic。其 baseline 变体还会在提示内部对奖励进行中心化。批次统计量会让不同提示相互耦合；按 token 统计时，较长回答提供的统计项更多。这两种做法都不能保证得到无偏估计。这里的一般原则是明确归一化所用的总体和采样预算。该命名变体属于研究选读，本章采用的来源未能确认代表性模型对它的使用。

---

<a id="chapter-15--158-问题与回答"></a>

## 15.8 问题与回答

**问题 1：去掉 critic 后，还在估计优势吗？**

更新仍然使用相对于基线的回报。RLOO 通过其他样本估计提示层面的期望回答奖励，并不分别估计每个中间前缀处的 $`V^\pi(s_t)`$。同样，在没有额外假设时，标准化后的 GRPO 系数也不能直接等同于真实的 token 优势。

**问题 2：去掉 critic 总能降低总计算量吗？**

它免除了价值模型的训练与推理成本，但可能需要为每个提示生成多个回答。总成本还取决于回答长度、组大小、生成速度、奖励计算速度，以及达到目标性能所需的迭代次数。

**问题 3：系数之和为零，为什么梯度仍然非零？**

各系数乘的是不同的得分梯度。$`\sum_iA_i=0`$ 不意味着 $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$。式 (15.14) 就是一个直接的例子。

**问题 4：从基础模型开始 RL，意味着预训练不重要吗？**

初始策略决定了在给定采样预算内能够获得哪些有用回答。DeepSeek-R1-Zero 没有前置 SFT 阶段，指的是从已经完成预训练的基础模型开始 RL [3]。第 20 章将结合完整训练流程讨论这一选择。

<a id="chapter-15--159-习题与解答"></a>

## 15.9 习题与解答

<a id="chapter-15--习题-151随机基线"></a>

### 习题 15.1：随机基线

一种实现用当前回答自身的奖励作为基线，即 $`b_i=R_i`$。另一种实现用同一提示下独立生成的第二个回答的奖励作为基线。哪一种满足式 (15.6) 所依据的条件？

**解答：**第一种实现的更新恒为零，通常不同于真实梯度，因为它的基线依赖当前采样回答。第二种基线与当前回答条件独立，因此交叉项的期望为零。它能否降低方差，还需要单独计算。

<a id="chapter-15--习题-152有限组的缩放"></a>

### 习题 15.2：有限组的缩放

令 $`K=2`$，两个奖励分别为 $`1`$ 和 $`0`$。忽略数值稳定项，计算 RLOO、中心化和标准化系数。

**解答：**三者分别为 $`(1,-1)`$、$`(1/2,-1/2)`$ 和 $`(1,-1)`$。总体标准差为 $`1/2`$。这次数值重合不能证明 RLOO 与 GRPO 一般等价，二者还存在长度平均和裁剪方面的差别。

<a id="chapter-15--习题-153有效组的概率"></a>

### 习题 15.3：有效组的概率

某提示的成功概率为 $`0.5`$。计算 $`K=2`$ 和 $`K=4`$ 时，二元奖励组具有非零方差的概率。

**解答：**概率分别为 $`1-2(1/2)^2=0.5`$ 和 $`1-2(1/2)^4=0.875`$。需要同时考虑概率的提高与生成成本。

<a id="chapter-15--习题-154对-token-对数概率取平均"></a>

### 习题 15.4：对 token 对数概率取平均

某实现用 $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$ 替代式 (15.7) 中的 $`\log\pi_\theta(y\mid x)`$。这只是数值缩放吗？

**解答：**所有采样回答长度相同时，它是统一的常数缩放。长度可变时，各回答得到不同的权重，可能改变它们的相对贡献和更新方向。第 16 章将讨论这一区别。

<a id="chapter-15--习题-155依赖参数的奖励"></a>

### 习题 15.5：依赖参数的奖励

令 $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$。式 (15.3) 能否原样使用？

**解答：**先求总导数：

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

第二项为 $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$。因此，在同策略采样以及所述支持集和可微性条件下，得分函数项仍然正确。这种抵消对任意依赖参数的奖励并不成立。旧策略样本和其他 KL 表达式都需要单独分析。

<a id="chapter-15--参考文献"></a>

## 参考文献

1. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024，第 2.2—2.3 节。回答层面 REINFORCE 和 RLOO 在 LLM 中的应用。[已发表论文](https://aclanthology.org/2024.acl-long.662/)。
2. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300v3，2024 年 4 月 27 日，第 4.1 节，尤其是式 (3)—(4)。GRPO 及其结果奖励、过程奖励版本的来源。[指定版本论文](https://arxiv.org/html/2402.03300v3)。
3. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature，2025。“DeepSeek-R1”与 Methods 中的“GRPO”部分介绍了 R1-Zero 和多阶段训练流程。[已发表论文](https://www.nature.com/articles/s41586-025-09422-z)。
4. Hu, Liu, and Wei. *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. arXiv:2501.03262v2，2025 年 4 月 3 日，第 3 节及附录 A。该版本区分基本变体与 baseline 变体，标题和内容均与 v1 不同。[指定版本论文](https://arxiv.org/html/2501.03262v2)。
5. Li et al. *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. arXiv:2310.10505v4，2024 年 5 月 16 日，第 4.2 节。贪心回答基线的来源。[指定版本论文](https://arxiv.org/html/2310.10505v4)。
6. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning **8**，229–256，1992。原始 REINFORCE 算法。[出版方页面与 DOI](https://doi.org/10.1007/BF00992696)。
7. Kool, W., van Hoof, H., and Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop on Deep Reinforcement Learning Meets Structured Prediction，2019 年 5 月。较早的多样本基线研究，应与 2024 年的 LLM 应用区分。[作者论文页面](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/)。
8. Greensmith, E., Bartlett, P. L., and Baxter, J. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*. Journal of Machine Learning Research **5**，1471–1530，2004。关于基线与方差降低的基础分析。[期刊论文](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf)。

9. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115v1，2024，第 4.1—4.3 节。明确说明 SFT、离线 DPO 和在线 GRPO 流程。[官方技术报告](https://arxiv.org/html/2412.15115v1)。
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1，2025，第 4.2 节。初始推理阶段明确使用 GRPO。[官方技术报告](https://arxiv.org/html/2505.09388v1)。
11. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1，2025，第 3.1 节。分别说明组中心化与重要性修正后的 KL 估计器。[官方技术报告](https://arxiv.org/html/2512.02556v1)。
12. Cohere. *Command A: An Enterprise-Ready Large Language Model*. arXiv:2504.00698，2025，第 3.2.2.2 节。报告了离线 CoPG、在线同策略 CoPG，以及同策略情形与 RLOO 的等价关系。[官方技术报告](https://arxiv.org/pdf/2504.00698)。

本章中的有限回答计算、四格示例、习题和显式 KL 求导均为教学推导，并未复现大模型性能实验。来源身份与所引版本已于 2026 年 12 月 14 日核对（澳大利亚悉尼时区）。

---

[上一章：直接偏好优化](#chapter-14) · [目录](#contents) · [下一章：长回答的目标与稳定性](#chapter-16)

---

<a id="chapter-16"></a>

<a id="chapter-16--第-16-章-长回答的目标与稳定性"></a>

# 第 16 章 长回答的目标与稳定性

> 第 13、15 章介绍了裁剪策略更新与组相对系数。本章考察回答长度、归一化、重要性比率和裁剪如何影响这些更新，重点理解三个实际选择：如何为回答分配权重、保留哪些生成数据，以及当前策略偏离采样策略时如何限制更新。我们用有文献记录的训练方案具体说明这些选择。

<a id="chapter-16--161-动机为什么要研究一个分母"></a>

## 16.1 动机：为什么要研究一个分母？

假设一个 GRPO 实现正在运行，训练奖励不断上升，同时回答越来越长，失败回答尤其如此。这可能有多种原因：任务需要更多计算，初始策略正在改变行为，奖励偏好长回答，或优化权重更有利于某些 token。仅凭长度曲线无法区分这些原因。

回顾第 15 章，GRPO 目标先在每个回答内对 token 项取平均，再跨回答取平均。这会让长回答中的每个 token 得到更小的系数。组标准化、裁剪阈值和样本过滤还引入了关于提示权重、更新幅度和采样数据的其他选择。

我们先分析权重，再讨论采样与长度控制，最后考察更新的几何性质。本章各示例的作用有所不同。DeepSeek 和 Qwen 系列均使用过 GRPO；后续 Qwen3 模型采用 GSPO，MiniMax 模型采用 CISPO，SAPO 论文则明确报告了 Qwen3-VL 的训练 [3–8]。这些都是有记录的训练方案，但不能据此认定某个公式具有普适性。

DAPO 提出了一组有影响的工程选择：MiniMax-M1 明确引入了其中的动态采样和长度惩罚 [2, 4]。本章研究这些机制，同时保留 MiniMax 完整方案与 DAPO 之间的区别。Dr. GRPO 对归一化偏差提供了有用的分析 [1]，无需将这个名称另列为一个必学的模型家族。厂商组合或修改这些组成部分时，需要回答的数学问题仍然相同。

除非另有说明，优势均已计算并停止梯度，数据来自冻结的 $`\pi_{\mathrm{old}}`$。为使推导集中，主要公式省略了参考策略 KL。若添加 KL 项，需要另行说明它的系数、采样约定和聚合规则。

<a id="chapter-16--162-三种平均方式及其样本权重"></a>

## 16.2 三种平均方式及其样本权重

对于同一提示下的 $`K`$ 个回答，令 $`T_i`$ 为回答 $`i`$ 中有效生成 token 的数量，$`\ell_{i,t}(\theta)`$ 为相应 token 的贡献。考虑三种平均方式：

```math
J_{\mathrm{response}}=
\frac1K\sum_{i=1}^{K}\frac1{T_i}\sum_t\ell_{i,t},
\qquad\text{(16.1)}
```

```math
J_{\mathrm{constant}}=
\frac1{KC}\sum_{i=1}^{K}\sum_t\ell_{i,t},
\quad C>0\text{ fixed in advance},
\qquad\text{(16.2)}
```

```math
J_{\mathrm{token}}=
\frac1{\sum_iT_i}\sum_{i=1}^{K}\sum_t\ell_{i,t}.
\qquad\text{(16.3)}
```

式 (16.1) 中，每个回答在平均中所占的总权重相同，每个 token 的权重为 $`1/(KT_i)`$。式 (16.2) 中，每个 token 都得到相同的固定权重。式 (16.3) 中，当前组内所有有效 token 的权重也相同，但分母取决于实际生成的回答长度。

对于一个固定批次，式 (16.2) 与式 (16.3) 的梯度方向相同，只相差标量 $`KC/\sum_iT_i`$。对随机批次考察时，该标量依赖数据，不能视为固定的学习率调整。式 (16.1) 即使在单个批次内，也会改变回答之间的相对权重。

token 权重相同指的是外部乘数相同。各 token 对数概率梯度的方向和范数可能不同，因此权重相同并不意味着参数变化相同。

<a id="chapter-16--1621-四格导航中的长度示例"></a>

### 16.2.1 四格导航中的长度示例

本例将回答空间扩展到三个基本候选之外。越界命令使位置保持不变，STOP 计入长度。

| 回答 | 结果 | $`T_i`$ | 指定系数 $`A_i`$ |
|---|---|---:|---:|
| **R D STOP** | 到达目标 | $`3`$ | $`+1`$ |
| **R U D D STOP** | 到达目标 | $`5`$ | $`+1`$ |
| **R STOP** | 未到达目标 | $`2`$ | $`-1`$ |
| **R U U STOP** | 未到达目标 | $`4`$ | $`-1`$ |

在 $`\theta=\theta_{\mathrm{old}}`$ 处，裁剪尚未生效时，

```math
\nabla\rho_{i,t}
=\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

因此，乘在每个 token 得分梯度上的系数如下。

| 回答 | 按回答平均 | 按常数平均，$`C=5`$ | 当前组内按 token 平均 |
|---|---:|---:|---:|
| 成功，长度 $`3`$ | $`+1/12`$ | $`+1/20`$ | $`+1/14`$ |
| 成功，长度 $`5`$ | $`+1/20`$ | $`+1/20`$ | $`+1/14`$ |
| 失败，长度 $`2`$ | $`-1/8`$ | $`-1/20`$ | $`-1/14`$ |
| 失败，长度 $`4`$ | $`-1/16`$ | $`-1/20`$ | $`-1/14`$ |

按回答平均时，较长失败回答中每个 token 的负系数只有较短失败回答的一半。较长成功回答中每个 token 的正系数也更小。

这个表格说明了长度影响学习的一种机制，但无法确定长度最终如何变化。共享参数、奖励设计和采样也会影响这一变化过程。

<a id="chapter-16--1622-必须明确平均的范围"></a>

### 16.2.2 必须明确平均的范围

假设一个大批次被拆成 token 数量不同的微批次。先在各微批次内部取平均，再平均它们的梯度，通常不同于在整个大批次上统一按 token 取平均。

例如，两个微批次分别包含 $`10`$ 和 $`90`$ 个有效 token。让两个局部平均值占相同权重，会使第一个微批次中每个 token 的权重成为第二个的九倍。要复现全局 token 平均，需要累积未归一化的分子并使用全局有效 token 数，或采用数学上等价的权重。

第 16.4 节介绍的 DAPO 目标采用式 (16.3) 的 token 平均，在单个提示组内使用分母 $`\sum_iT_i`$。框架也可能改为使用一个训练批次内的全部 token。各组总长度不同时，这些约定会产生不同结果。下文比较采用单组形式，第 19 章将讨论分布式聚合。

<a id="chapter-16--1623-随机分母如何改变平均方向"></a>

### 16.2.3 随机分母如何改变平均方向？

考虑两类批次，它们各以概率 $`1/2`$ 出现，每批包含 $`K=2`$ 个回答。批次 A 有两个有效 token，每个 token 的梯度为 $`(1,0)`$。批次 B 有六个有效 token，每个 token 的梯度为 $`(0,1)`$。这里直接指定 token 梯度，以便单独考察聚合方式，排除奖励和裁剪的影响。

固定 $`C=3`$，按常数平均得到的两个批次梯度分别为 $`(1/3,0)`$ 和 $`(0,1)`$，因此

```math
\mathbb E[g_{\mathrm{constant}}]=(1/6,1/2).
```

按 token 平均则得到 $`(1,0)`$ 和 $`(0,1)`$，于是

```math
\mathbb E[g_{\mathrm{token}}]=(1/2,1/2).
```

两个期望向量不平行。虽然对每个已生成批次，两种规则都给出相同方向，但随机分母改变了不同批次的相对贡献。关于无偏性的判断，需要对整个采样过程取期望。

<a id="chapter-16--163-区分奖励中心化与归一化"></a>

## 16.3 区分奖励中心化与归一化

奖励中心化与按样本标准差缩放是两个独立选择。DeepSeek-V3.2 明确使用中心化奖励，不除以组标准差，同时保留按回答平均的目标 [8]。Dr. GRPO 的分析同时去掉组标准差分母和针对每条回答的长度平均 [1]。为分别考察这两项选择，考虑下面使用固定缩放的代理目标：

```math
\widehat A_i^{\mathrm{center}}=R_i-\bar R,\qquad
J_{\mathrm{center}}=
\mathbb E\left[
\frac1{KC}\sum_i\sum_t
\ell_\epsilon(\rho_{i,t},\widehat A_i^{\mathrm{center}})
\right].
\qquad\text{(16.4)}
```

其中 $`\ell_\epsilon`$ 是第 15 章基于最小值的裁剪函数。$`C`$ 可以取固定的生成预算。如果预算在课程训练过程中发生变化，就应记录它对更新尺度的影响。

去掉标准差后，不同提示中相同的奖励差使用相同尺度。对于奖励 $`(1,1,0,0)`$，中心化系数为 $`(0.5,0.5,-0.5,-0.5)`$，标准化系数为 $`(1,1,-1,-1)`$。前面的长度示例为单独考察聚合方式，将系数固定为 $`\pm1`$。因此，将中心化系数代入该表的常数平均列，还会引入一个 $`0.5`$ 的因子。

<a id="chapter-16--无偏需要哪些条件"></a>

### “无偏”需要哪些条件？

去掉两项归一化后，权重更容易检查，但有限组效应仍然存在，基于旧策略的裁剪更新也不会因此成为精确梯度。在独立同策略采样、奖励固定、组大小 $`K>1`$ 且 $`C`$ 固定的条件下，式 (15.12) 表明，式 (16.4) 未裁剪时的梯度与期望回报梯度成正比，比例因子为 $`(K-1)/(KC)`$。

---

**推导剩余的有限组因子**

令

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
```

假设奖励固定，$`K>1`$ 与 $`C`$ 固定，每个提示组内均采用独立同策略采样，并在 $`\theta=\theta_{\mathrm{old}}`$ 处计算，此时裁剪未生效。式 (16.4) 的样本梯度满足

```math
\begin{aligned}
\mathbb E[\widehat g_{\mathrm{center}}]
&=\frac1C\mathbb E\left[
\frac1K\sum_i(R_i-\bar R)
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]\\
&=\frac{K-1}{KC}\nabla_\theta J.
\end{aligned}
```

使用 RLOO 基线或乘以 $`K/(K-1)`$，可以去掉组均值引入的因子。所得结果在数值上是 $`\nabla(J/C)`$ 的无偏估计。若要在没有这一常数缩放的情况下估计 $`\nabla J`$ 本身，还必须乘以 $`C`$，或从平均的分母中去掉它。

固定的共同因子可以吸收到学习率中。不过，方向与梯度成正比，以及在数值上无偏地估计该梯度，是两个不同的结论。

裁剪、旧前缀分布、额外的奖励归一化和支持集变化还可能引入其他差异。去掉两项归一化因子，不能证明所有实现中的每次更新都无偏。简化目标的价值在于权重更容易检查。

---

<a id="chapter-16--164-采样有效组与控制长度dapo-方案"></a>

## 16.4 采样有效组与控制长度：DAPO 方案

DAPO 保留组标准化系数，采用 token 聚合，分别设置上下裁剪范围，并引入动态采样和超长处理 [2]。定义

```math
\ell_{l,h}(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon_l,1+\epsilon_h)A\}.
\qquad\text{(16.5)}
```

对于保留的组，主要代理目标可以写为

```math
J_{\mathrm{DAPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\ell_{l,h}(\rho_{i,t},\widehat A_i)
\;\middle|\;0\lt\sum_i c_i\lt K\right],
\qquad\text{(16.6)}
```

其中 $`c_i\in\lbrace 0,1\rbrace`$ 表示最终答案是否正确，$`\widehat A_i`$ 由实际训练奖励标准化得到。采样与保留决定使用冻结的旧策略。更新期间，保留的回答、掩码、长度和优势均固定，求导只作用于代理目标期望内部的表达式。如果把这个条件期望中的采样策略换成不断变化的 $`\pi_\theta`$，就定义了另一个目标，还会包含采样概率和保留概率的导数。

原论文对正确回答赋予 $`+1`$，对错误回答赋予 $`-1`$。只含这两种奖励且忽略数值稳定项时，改为 $`1/0`$ 不会改变标准化系数。加入长度惩罚后，除非所有奖励组成部分都进行一致变换，否则这种简单的等价关系就会失效。数值稳定项也可能破坏严格的尺度不变性。

<a id="chapter-16--1641-clip-higher"></a>

### 16.4.1 Clip-Higher

对于 $`A>0`$，当 $`\rho>1+\epsilon_h`$ 时，样本项变为平坦；对于 $`A\lt0`$，当 $`\rho\lt1-\epsilon_l`$ 时变为平坦。增大 $`\epsilon_h`$，可以让正优势项在概率增幅更大后仍继续贡献梯度。

假设某个采样 token 的旧概率为 $`0.01`$，正优势为 $`1`$。取 $`\epsilon_h=0.2`$ 时，新概率超过 $`0.012`$ 后，该 token 自身的项就停止直接推动概率增加；取 $`\epsilon_h=0.4`$ 时，相应数值为 $`0.014`$。

这些结论针对该项的局部导数。其他样本会更新共享参数，仍可能将这个 token 的概率推到上述数值之外。裁剪不构成硬性概率边界，也不构成精确的 KL 约束。

<a id="chapter-16--1642-动态采样及其分布"></a>

### 16.4.2 动态采样及其分布

动态采样丢弃全部正确或全部错误的组，并继续采样，直到收集到足够多的有效组。如果提示 $`x`$ 的各个独立回答以概率 $`p(x)`$ 成功，那么保留概率为

```math
h(x)=1-p(x)^K-(1-p(x))^K.
\qquad\text{(16.7)}
```

保留后的提示边缘分布与 $`\mathcal D(x)h(x)`$ 成正比。保留规则提高了更新批次中非零任务信号的比例，但被丢弃回答的生成成本已经发生。

输入边缘分布改变，本身并不能证明期望梯度方向会改变。如果每个被丢弃组的任务梯度都恰好为零，且过滤前后采用相同的聚合规则，那么以保留事件为条件，只会产生一个共同的标量因子。

为验证这一点，令 $`E`$ 表示保留一个完整采样组，$`g`$ 为其过滤前的梯度。若 $`g=0`$ 在 $`E^c`$ 上成立，且 $`P(E)>0`$，则

```math
\mathbb E[g]=P(E)\mathbb E[g\mid E],
\qquad
\mathbb E[g\mid E]=\frac{\mathbb E[g]}{P(E)}.
```

这里的概率同时包含提示采样和回答生成的随机性。如果改成对每个提示分别重采样直到通过过滤，就会引入依赖提示的因子 $`1/h(x)`$。

加入长度奖励、KL、可变组大小、新的归一化或其他项后，零梯度条件可能不再成立。因此，应结合完整目标记录过滤规则。

有限预算也需要精确定义。假设最多允许 $`M`$ 个独立同分布的候选采样组，每组的接受概率为 $`p_E=P(E)`$。只限制候选组数量，会保留每个被接受组的条件分布。它会改变保留数量，并以概率 $`(1-p_E)^M`$ 留下空缓冲区。按实际保留的组数，对这些组的梯度取平均，并将因空缓冲区而跳过的迭代计为零梯度后，提交给优化器的期望梯度为

```math
\bigl[1-(1-p_E)^M\bigr]\mathbb E[g\mid E].
```

这种特定的数量上限在期望梯度中引入了一个共同因子。按 token 数或实际耗时限制预算，可能会依赖回答长度；采集过程中策略发生变化，则违反候选组分布固定的假设。这些情况需要单独分析选择机制。报告保留率、空缓冲区频率和丢弃样本的成本，可以让这些差异在观测中体现出来。

<a id="chapter-16--1643-长度惩罚会改变奖励"></a>

### 16.4.3 长度惩罚会改变奖励

令 $`L_{\max}`$ 为长度上限，$`L_{\mathrm{buf}}`$ 为惩罚缓冲区宽度。软超长惩罚可以写为

```math
R_{\mathrm{len}}(T)=
\begin{cases}
0,&T\le L_{\max}-L_{\mathrm{buf}},\\
\dfrac{L_{\max}-L_{\mathrm{buf}}-T}{L_{\mathrm{buf}}},
&L_{\max}-L_{\mathrm{buf}}\lt T\le L_{\max},\\
-1,&T>L_{\max}.
\end{cases}
\qquad\text{(16.8)}
```

当 $`L_{\max}=10`$、$`L_{\mathrm{buf}}=4`$ 时，长度 $`6,8,10`$ 对应的惩罚为 $`0,-0.5,-1`$。将这个量加入正确性奖励，就会优化同时涉及正确性和长度的联合目标，原先只奖励正确性的目标不再保持不变。

回答达到硬性上限时，可能还没有给出最终答案。把它标为普通错误、完全屏蔽它，或添加软长度惩罚，都会产生不同影响。DAPO 论文分别研究了超长过滤与软惩罚。

<a id="chapter-16--算法-161dapo-的教学循环"></a>

### 算法 16.1：DAPO 的教学循环

~~~text
输入：策略 πθ，组大小 K，目标保留组数 B，生成预算

每次迭代：
    冻结 πold。
    初始化一个空缓冲区，用于存放保留的组。
    在重采样预算内：
        采样提示，并为每个提示生成 K 个回答。
        计算正确性奖励和长度奖励。
        按照声明的正确性规则，保留同时包含正确与错误
        回答的完整组。

    收集到 B 组或采样预算耗尽后：
        应用声明的动作掩码和超长掩码。
        记录保留率、预算耗尽情况以及所有生成 token，
        包括被丢弃组中的 token。
        如果缓冲区为空，或没有剩余的有效动作 token：
            跳过优化器更新。
        否则：
            计算组标准化系数，并停止其梯度。
            应用不对称裁剪。
            在声明的范围内，按实际有效 token 数聚合；
            除法前排除空的聚合范围。缓冲区未满时使用
            实际数量，不使用目标值 B。
            更新 πθ。
            记录长度和裁剪比例。
~~~

有限重采样预算与空缓冲区分支是为教学明确添加的内容。跳过更新后，应按照明确规则继续、停止或改变任务选择；算法不会暗中改变提示分布。忠实实现还必须固定超长掩码、奖励尺度和整个批次的聚合方式。

<a id="chapter-16--165-在回答层面更新gspo"></a>

## 16.5 在回答层面更新：GSPO

Qwen 记录了后续 Qwen3 Instruct、Coder 和 Thinking 模型对 GSPO 的使用 [6]。初版 Qwen3 报告使用的名称则是 GRPO，因此需要区分具体发布版本。

GRPO 为每个 token 使用独立的比率 $`\rho_{i,t}`$。这些比率差异较大时，同一回答的 token 即使共享一个终局奖励，也可能得到不同的裁剪决定。GSPO 对整个回答使用一个经过长度归一化的比率 [3]。

首先需要区分两个量。精确的回答重要性比率为

```math
w_i(\theta)=
\frac{\pi_\theta(y_i\mid x)}{\pi_{\mathrm{old}}(y_i\mid x)}
=\prod_{t=1}^{T_i}\rho_{i,t}(\theta).
\qquad\text{(16.9)}
```

GSPO 使用它的几何平均：

```math
q_i(\theta)=w_i(\theta)^{1/T_i}
=\exp\left[\frac1{T_i}\sum_t\log\rho_{i,t}(\theta)\right].
\qquad\text{(16.10)}
```

其代理目标为

```math
J_{\mathrm{GSPO}}=
\mathbb E\left[\frac1K\sum_i
\ell_\epsilon(q_i,\widehat A_i)\right].
\qquad\text{(16.11)}
```

论文的基本公式使用对称裁剪，实验配置可以使用不对称边界。由于比率尺度发生了变化，token 比率的裁剪超参数不能直接沿用。

<a id="chapter-16--1651-推导梯度"></a>

### 16.5.1 推导梯度

不使用裁剪时，由链式法则可得

```math
\nabla q_i=q_i\nabla\log q_i
=\frac{q_i}{T_i}\sum_t
\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

因此

```math
\nabla J_{\mathrm{GSPO}}
=\mathbb E\left[
\frac1K\sum_i\frac{q_i\widehat A_i}{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t})
\right].
\qquad\text{(16.12)}
```

同一回答中的全部 token 共享 $`q_i`$。恢复裁剪后，它们共享同一个裁剪决定，这个决定仍取决于优势的符号。因子 $`1/T_i`$ 依然存在，因此 GSPO 不会自动获得 Dr. GRPO 的固定长度权重。

<a id="chapter-16--1652-三个-token-比率"></a>

### 16.5.2 三个 token 比率

使用回答 **R D STOP**，但本例允许额外的命令序列，不沿用第 11 章中固定三个候选回答的前缀概率。在三个采样前缀处，设旧策略对所选 token 的概率为 $`(0.4,0.6,0.5)`$，新策略对应的概率为 $`(0.6,0.3,0.5)`$。每个前缀处的其他可选 token 分配剩余概率。

因此，比率为 $`(1.5,0.5,1)`$。令优势为 $`+1`$，使用示意性的裁剪区间 $`[0.8,1.2]`$。

GRPO 的三个局部目标项为 $`1.2,0.5,1`$。第一项在概率进一步增加的方向上已经平坦，后两项仍保留局部梯度。GSPO 得到

```math
w=1.5\times0.5\times1=0.75,
\qquad q=0.75^{1/3}\approx0.90856.
\qquad\text{(16.13)}
```

这个回答比率仍低于正优势的上阈值。三个 token 都保留梯度，跨回答平均之前，每个 token 的系数为 $`q/3`$。

如果三个 token 比率都等于 $`1.3`$，则 $`q=1.3`$。正优势会使整个回答项变为平坦；负优势则不会，因为 $`1.3`$ 不在负优势裁剪停止更新的方向上。比率超出区间，并不总会使样本失去贡献。

<a id="chapter-16--1653-几何归一化不等于精确重要性采样"></a>

### 16.5.3 几何归一化不等于精确重要性采样

当行为分布覆盖目标支持集，且相关期望存在时，精确重要性采样给出

```math
\mathbb E_{y\sim\pi_\theta}f(y)
=\mathbb E_{y\sim\pi_{\mathrm{old}}}[w(y)f(y)]
\qquad\text{(16.14)}
```

将 $`w`$ 替换为 $`w^{1/T}`$，通常会破坏这一恒等式。GSPO 的归一化比率是一种代理目标设计，用于控制数值尺度和更新行为。

token 比率具有成立范围更窄的解释：在固定状态下，它修正条件动作分布。即使只有一个样本，也可以得到无偏的重要性采样估计，只是方差可能很大。token 比率通常无法修正的是先前前缀的分布。条件动作修正、前缀分布修正和裁剪代理目标是不同的数学对象。

GSPO 论文的一部分动机来自对单样本 token 比率的顾虑。上面的恒等式明确了这种解释的适用范围；单样本重要性采样本身并不必然有偏。

<a id="chapter-16--算法-162gspo-的核心更新"></a>

### 算法 16.2：GSPO 的核心更新

~~~text
给定从冻结的 πold 采样得到的分组回答：

    计算各组相对系数 Ai，并停止其梯度。
    对每个回答 i：
        Δi = 对有效生成 token 求和
             (current_logp - old_logp) / Ti
        qi = exp(Δi)
        Ji = min(qi × Ai, clip(qi, 1-εl, 1+εh) × Ai)

    最大化回答项 Ji 的平均值。
~~~

GSPO-token 通过停止梯度的构造，在前向计算中保留回答层面的比率，同时允许各 token 使用不同系数。它与基本 GSPO 等价需要满足一定条件，例如同一回答内的优势相同。对 token 单独提供反馈或采用多轮反馈时，需要给出明确公式，不能预先假定等价。

<a id="chapter-16--166-在硬裁剪边界之外保留有用梯度"></a>

## 16.6 在硬裁剪边界之外保留有用梯度

<a id="chapter-16--1661-cispo裁剪权重并停止其梯度"></a>

### 16.6.1 CISPO：裁剪权重并停止其梯度

MiniMax-M1 提出了 CISPO，MiniMax 后续的 Forge V2 工程文章也在 M4 专家 RL 中保留了它 [4, 7]。它关注的实际问题是：如何限制离策略权重，同时继续从该 token 学习。CISPO 裁剪 token 比率，并将裁剪值作为停止梯度的权重：

```math
\widehat\rho_{i,t}=
\mathrm{clip}(\rho_{i,t},1-\epsilon_l^{\mathrm{IS}},1+\epsilon_h^{\mathrm{IS}}),
```

```math
J_{\mathrm{CISPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\mathrm{sg}(\widehat\rho_{i,t})\,
\mathrm{sg}(\widehat A_i)\,
\log\pi_\theta(a_{i,t}\mid s_{i,t})\right].
\qquad\text{(16.15)}
```

得分梯度的系数为 $`\widehat\rho_{i,t}\widehat A_i`$。若 $`A=1`$、$`\rho=1.3`$，上界为 $`1.2`$，PPO 式的项已经平坦，而 CISPO 仍提供系数为 $`1.2`$ 的梯度。两个公式都含裁剪操作，并不意味着它们的导数相同。

原始实验没有设置实际生效的下界，调节上界，并同时使用动态采样与长度惩罚。应将这套方案与上面的一般双边表达式区分。

权重裁剪会改变估计，token 比率也不能完整修正前缀分布。停止梯度规定了一种更新规则，并不会消除所有偏差来源。

<a id="chapter-16--1662-sapo平滑控制更新"></a>

### 16.6.2 SAPO：平滑控制更新

这里的 SAPO 指 Qwen 的 **Soft Adaptive Policy Optimization** [5]，文献明确说明它被用于训练 Qwen3-VL 系列。本章将它作为平滑门控设计的代表性示例。该来源并未证明后续所有 Qwen 文本模型都使用它。定义

```math
f_\tau(\rho)=\frac4\tau\sigma(\tau(\rho-1)),
\qquad \sigma(z)=\frac1{1+e^{-z}},\quad\tau>0.
\qquad\text{(16.16)}
```

采用按回答平均时，目标为

```math
J_{\mathrm{SAPO}}=
\mathbb E\left[\frac1K\sum_i\frac1{T_i}\sum_t
f_{\tau_i}(\rho_{i,t})\,\mathrm{sg}(\widehat A_i)\right].
\qquad\text{(16.17)}
```

正系数和负系数分别使用 $`\tau_{\mathrm{pos}}`$ 和 $`\tau_{\mathrm{neg}}`$。令 $`v=\sigma(\tau(\rho-1))`$，直接求导可得

```math
f_\tau'(\rho)=4v(1-v),
\qquad
\nabla[f_\tau(\rho)A]
=4v(1-v)\rho A\nabla\log\pi_\theta(a\mid s).
\qquad\text{(16.18)}
```

在 $`\rho=1`$ 处，门控因子 $`4v(1-v)`$ 等于 $`1`$，因此局部梯度与未裁剪项一致。随着 $`\lvert\rho-1\rvert`$ 增大，这个门控因子平滑减小；增大 $`\tau`$ 会使衰减更快。

完整梯度系数还包含 $`\rho A`$。特别地，门控本身不决定更新方向，完整系数也未必在整个定义域内单调递减。

当 $`A=1`$、$`\rho=1.3`$、$`\tau=4`$ 时，$`v=\sigma(1.2)\approx0.7685`$，并且

```math
4v(1-v)\rho\approx0.9251.
```

该系数在硬裁剪阈值之外仍然非零，也不会像 CISPO 那样固定在裁剪上界。

式 (16.18) 直接由目标求导得到，并保留了优势因子，这与修正后的 v2 来源一致 [5]。

SAPO 仍采用组标准化和按回答长度平均。平滑性不能证明它对原始期望奖励无偏。论文中与序列层面、类似 GSPO 形式之间的近似联系，还假设比率接近 $`1`$，且同一回答内部的对数比率离散程度较低，不能将其推广到任意长回答。

**代表性方案：拟合带 KL 正则的改进步骤。**

Kimi k1.5 的在线镜像下降变体及 K2 沿用的目标，直接联系到第 12 章带 KL 正则的最优解 [9, 10]。每一轮将当前策略 $`\mu`$ 冻结，同时作为采样策略和局部参考策略；优化期间固定采样回答与奖励，下一轮再更新参考策略。这里的参考策略与长期固定的 SFT 参考策略承担不同职责。

固定提示，在回答分布上最大化 $`\mathbb E_\pi R-\beta D_{\mathrm{KL}}(\pi\Vert \mu)`$，可得

```math
\beta\log\frac{\pi^*(y\mid x)}{\mu(y\mid x)}
=R(x,y)-\beta\log Z(x),\qquad
Z(x)=\mathbb E_{y\sim\mu}\exp(R(x,y)/\beta).
```

实际更新则在 $`K`$ 个采样回答上，用平方误差损失拟合这个关系：

```math
L(\theta)=\frac1K\sum_i
\left[\beta\log\frac{\pi_\theta(y_i\mid x)}{\mu(y_i\mid x)}
-(R_i-\bar R)\right]^2,
\qquad \bar R=\frac1K\sum_i R_i.
```

比率使用整个回答的概率，包括推理 token。分母和中心化奖励都不参与求导。K1.5 讨论了用样本的 log-mean-exp 估计 $`\beta\log Z`$，以及在实践中用 $`\bar R`$ 替代它；K2 明确采用后者 [9, 10]。均值中心化近似了归一化项：在适当的矩条件下，当 $`\beta\to\infty`$ 时，$`\beta\log Z`$ 趋近于 $`\mathbb E_\mu R`$。有限 $`\beta`$ 下，二者通常不同。例如，两个等概率回答的奖励为 $`(1,0)`$，且 $`\beta=1`$ 时，$`\log Z\approx0.620`$，而均值为 $`0.5`$。

在 $`\pi_\theta=\mu`$ 处，下降方向与 $`\sum_i(R_i-\bar R)\nabla\log\pi_\theta(y_i\mid x)`$ 成正比。后续步骤取决于回归残差和平方对数比率项。这个局部代理目标与 PPO/GRPO 裁剪不同，拟合近似目标也无法精确求解原始 KL 问题。奖励误差、有限组中心化和陈旧样本仍然会产生影响。该方法无需学习价值基线，但此处只能在回答层面分配信用。Kimi K3 明确沿用 K2.5 后来的优化方法，因此不应将上述公式原样归于 K3 [11]。

<a id="chapter-16--167-从各项选择理解训练方案"></a>

## 16.7 从各项选择理解训练方案

在完整方案明确各项选择如何相互作用之前，下列选择可以分别考察。

| 选择 | 数学上改变了什么 | 本章中的具体示例 |
|---|---|---|
| 对奖励做中心化或标准化 | 有限组内的依赖关系和提示间的相对尺度 | 原始 GRPO 与中心化奖励目标 |
| 按回答、固定预算或 token 数平均 | token/回答的相对权重，有时也改变期望更新方向 | 式 (16.1)—(16.4) |
| 只保留有效组 | 条件采样、生成成本，以及可能变化的更新权重 | DAPO；MiniMax-M1 采用的动态采样组成部分 |
| 惩罚过长回答 | 所优化的奖励 | DAPO 与 MiniMax-M1 的长度控制方案 |
| 限制 token 或回答层面的更新 | 哪些采样贡献继续生效 | token 裁剪与 Qwen GSPO |
| 裁剪系数或平滑代理目标 | 导数，即使前向数值看起来相近 | MiniMax CISPO 与 Qwen SAPO |
| 拟合带正则的改进目标 | 奖励与回答对数比率之间的残差 | Kimi k1.5 与 K2 的镜像下降代理目标 |

原始 GRPO 包含参考 KL；DAPO 和 MiniMax-M1 CISPO 在所报告的方案中省略了它 [2, 4]。这并不意味着所有推理任务都应在没有 KL 的条件下训练。奖励可靠性、行为保持要求和完整的数据组合共同决定了为什么需要约束。同样，DeepSeek-V3.2 使用中心化奖励，也不意味着它采用了完整的 Dr. GRPO 方案 [8]。

理解新方案的基准测试结果之前，应先写清奖励、基线、采样分布、比率粒度、停止梯度的量和平均范围。即使优化器没有变化，数据课程、教师模型或验证器的不同也可能解释性能提升。第 17—20 章将讨论这些其他进步来源。

<a id="chapter-16--168-问题与回答"></a>

## 16.8 问题与回答

**问题 1：哪个算法在数学上最好？**

这些方法在偏差、方差、样本复用、生成成本和行为约束之间作出不同取舍。精确梯度可能具有很高方差，有偏代理目标也可能在有限预算内发挥作用。比较需要明确目标并开展受控实验。

**问题 2：回答变长能说明推理能力提高吗？**

相关证据包括任务正确性、相同预算下的表现、失败回答长度、冗余模式和泛化能力。长度是一项行为统计，也可能因优化权重而改变。

**问题 3：裁剪比例越大，总意味着训练越差吗？**

裁剪比例取决于粒度、优势符号和平均方式。一个被裁剪的回答对应多个 token，不能与一个被裁剪的 token 直接比较。还需要检查奖励、梯度行为和生成成本。

**问题 4：应该把所有提出的改动组合起来吗？**

组合可能有帮助，也可能改变或抵消原来的机制。去掉组标准化、改为全局 token 平均并引入序列比率，会同时改变多个权重。应从明确的基线出发，通过消融实验分别考察改动。

<a id="chapter-16--169-习题与解答"></a>

## 16.9 习题与解答

<a id="chapter-16--习题-161局部平均与全局平均"></a>

### 习题 16.1：局部平均与全局平均

两个回答分别包含 $`2`$ 和 $`6`$ 个 token。第一个回答中每个 token 的标量梯度为 $`1`$，第二个回答中每个 token 的梯度为 $`3`$。计算按回答平均和全局 token 平均。

**解答：**按回答平均得到 $`(1+3)/2=2`$；按 token 平均得到 $`(2\times1+6\times3)/8=2.5`$。两种平均规则分配了不同权重。

<a id="chapter-16--习题-162负优势裁剪的方向"></a>

### 习题 16.2：负优势裁剪的方向

令 $`A=-2`$，裁剪区间为 $`[0.8,1.2]`$。分别计算 $`\rho=0.6`$ 和 $`\rho=1.4`$ 时的裁剪目标，并判断局部导数是否为零。

**解答：**对于 $`0.6`$，目标为 $`\min(-1.2,-1.6)=-1.6`$，局部平坦；对于 $`1.4`$，目标为 $`\min(-2.8,-2.4)=-2.8`$，导数非零。负优势裁剪只有在概率已经充分降低时，才停止该项的直接推动。

<a id="chapter-16--习题-163几何平均与精确比率"></a>

### 习题 16.3：几何平均与精确比率

一个回答的长度为 $`T=100`$，每个 token 比率都是 $`1.01`$。计算 $`w`$ 和 $`q`$。

**解答：**$`w=1.01^{100}\approx2.7048`$，而 $`q=1.01`$。两者尺度不同，说明几何归一化为什么不能替代式 (16.14) 中的精确似然比。

<a id="chapter-16--习题-164去掉-cispo-中的停止梯度"></a>

### 习题 16.4：去掉 CISPO 中的停止梯度

如果去掉式 (16.15) 中比率权重上的停止梯度操作，会额外出现哪一项？

**解答：**在未裁剪区域内，

```math
\nabla(\rho A\log\pi)
=A\rho\nabla\log\pi+A\log\pi\nabla\rho.
```

第二项是额外项。前向数值相同，并不意味着更新规则相同。

<a id="chapter-16--习题-165动态采样的极端情况"></a>

### 习题 16.5：动态采样的极端情况

假设所有提示当前的成功概率都是 $`1`$。若式 (16.6) 对应的采样循环没有预算上限，会发生什么？数值稳定项能解决问题吗？

**解答：**没有任何组能通过正确与错误混合的过滤条件，缓冲区因此永远无法填满。稳定项可以防止除以零，但无法产生符合条件的组。需要设置有限采样预算；随后由训练目标决定停止、改变任务分布，还是引入有意义的质量维度。

<a id="chapter-16--参考文献"></a>

## 参考文献

1. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025，第 3.1—3.2 节及附录 A。归一化诊断分析的来源，不作为模型采用情况的依据。[已发表论文](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html)。
2. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS 2025，第 3 节。不对称裁剪、动态采样、token 聚合与超长处理。[已发表论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html)；[指定版本技术文本](https://arxiv.org/html/2503.14476v2)。
3. Zheng et al. *Group Sequence Policy Optimization*. arXiv:2507.18071v2，2025，第 4 节，式 (6)—(18)。GSPO 与 GSPO-token。[指定版本论文](https://arxiv.org/html/2507.18071v2)。
4. MiniMax. *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. arXiv:2506.13585v1，2025，第 3.1 节，式 (4)—(7)。CISPO 的停止梯度权重及所报告的训练方案。[指定版本论文](https://arxiv.org/html/2506.13585v1)。
5. Gao et al. *Soft Adaptive Policy Optimization*. arXiv:2511.20347v2，2025，第 3—4 节及第 5.2 节。目标、梯度及明确的 Qwen3-VL 训练证据。[指定版本论文](https://arxiv.org/html/2511.20347v2)。
6. Qwen Team. *GSPO: Towards Scalable Reinforcement Learning for Language Models*. 2025 年 7 月 27 日。明确说明后续发布的 Qwen3 Instruct、Coder 和 Thinking 采用 GSPO。[官方工程文章](https://qwenlm.github.io/blog/gspo/)。
7. MiniMax. *Forge V2*. 2026 年 12 月 4 日，“RL and MOPD”/“Expert RL”部分。记录 M4 专家训练对 CISPO 的使用；这是采用情况的来源，不能证明其在不同厂商间普遍使用。[官方工程文章](https://www.minimax.io/blog/forge-v2)。
8. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1，2025，第 3.1 节。中心化奖励与单独说明的稳定性修正。[官方技术报告](https://arxiv.org/html/2512.02556v1)。
9. Kimi Team. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. arXiv:2501.12599v1，2025，第 2.3.2 节，式 (2)—(3)。参考策略随轮次改变的镜像下降、对数比率回归和对数归一化项近似。[官方技术报告](https://arxiv.org/html/2501.12599v1)。
10. Kimi Team. *Kimi K2: Open Agentic Intelligence*. arXiv:2507.20534v1，2025，第 3.2.3 节。明确使用从 K1.5 沿用的奖励中心化平方误差目标。[官方技术报告](https://arxiv.org/html/2507.20534v1)。
11. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2，2026，第 4.1.2 节。将其策略优化归于 K2.5，并对陈旧的部分 rollout 使用逐 token 正则化。[官方技术报告](https://arxiv.org/html/2607.24653v2)。

本章的网格示例、随机分母反例、有限组缩放计算和过滤恒等式均为独立的教学分析。来源论文中的实证结论仍受其模型、数据和计算配置限制。所引版本已于 2026 年 12 月 14 日核对（澳大利亚悉尼时区）。

---

[上一章：REINFORCE、RLOO 与 GRPO](#chapter-15) · [目录](#contents) · [下一章：可验证奖励、过程监督与探索](#chapter-17)

---

<a id="chapter-17"></a>

<a id="chapter-17--第-17-章-可验证奖励过程监督与探索"></a>

# 第 17 章 可验证奖励、过程监督与探索

> 第 15、16 章说明了如何利用一组回答更新策略。本章进一步考察奖励从哪里来、它能说明什么，以及成功回答稀少时如何获得有用的学习信号。我们将区分任务验证器、结果奖励模型和过程奖励模型，推导蒙特卡洛过程标签与基于势函数的奖励塑形，并说明采样、搜索和参数训练之间的关系。

<a id="chapter-17--171-从如何更新到优化什么"></a>

## 17.1 从如何更新到优化什么

在四格导航任务中，模型生成命令序列，验证器执行这些命令。如果智能体停在目标位置，奖励为 $`1`$，否则为 $`0`$。这不需要人工为每个回答排序，也不需要先训练奖励网络。可执行的任务规则提供了反馈。

使用这类反馈进行训练，通常称为**基于可验证奖励的强化学习**，即 **RLVR**（reinforcement learning with verifiable rewards）。这个名称说明奖励的来源，并未指定唯一的优化器：同一个验证器可以与 REINFORCE、PPO、RLOO 或 GRPO 配合。DeepSeek-R1 报告描述了基于规则的推理奖励，并区分准确性奖励与格式奖励 [1]。格式奖励只能说明输出符合接口要求，不能证明答案本身正确。

设任务规范定义所期望的成功指示量

```math
R_\star(x,y)\in\{0,1\}.
```

训练程序返回

```math
R(x,y)=C(x,y),\qquad
J_C(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta}[C(x,y)].
\qquad\text{(17.1)}
```

如果 $`C=R_\star`$，提高 $`J_C`$ 就会提高该规范下的成功率。如果二者不同，策略梯度算法可能准确优化 $`J_C`$，却未能提高 $`\mathbb E[R_\star]`$。优化正确与奖励规范正确是两个独立要求。

验证总是相对于明确的判定标准，因此应说明其适用范围。

| 反馈来源 | 直接检查什么 | 结论的边界 |
|---|---|---|
| 数值或符号答案比较 | 解析后的答案是否匹配参考答案，或满足指定关系 | 必须定义解析方式、等价形式和容差 |
| 程序单元测试 | 程序是否通过所提供的输入与断言 | 通过有限测试不能证明所有输入上的正确性 |
| 形式证明检查器 | 证明项是否被所选形式系统接受 | 形式化命题及其假设必须对应原始问题 |
| 模拟器或规则执行器 | 执行指令后是否满足环境目标 | 状态转移规则和目标共同定义成功的含义 |
| 学习得到的奖励模型 | 对标签或偏好分数的预测 | 预测误差仍然存在，分数通常不能作为证明 |

重要模型的训练方案会按任务组合这些来源。DeepSeek-R1 采用可检查的推理奖励，后续再使用广泛的对齐反馈 [1]；QwQ-32B 也从数学与代码验证转向通用 RL 阶段 [9]。Qwen3 的通用 RL 将规则检查与基于模型的反馈结合起来，后者既可使用参考答案，也可不使用参考答案 [10]。为开放式回答评分的学习型评判器仍是预测系统，即使训练代码将其输出称为奖励。

因此，本章重点讨论奖励的有效性、成功样本稀疏的问题，以及可供学习的任务来源。过程奖励和搜索帮助说明重要的替代方案与失效方式；本章介绍它们，并不意味着旗舰推理模型在训练中普遍使用 PRM 或 MCTS。我们先研究完全可执行的网格任务，在其中精确计算奖励与任务不一致的后果，再讨论需要统计预测的情形。

<a id="chapter-17--172-验证器错误可以反转梯度"></a>

## 17.2 验证器错误可以反转梯度

考虑两个完整回答，二者都包含 STOP：

```math
y_{\mathrm{good}}=\texttt{D R STOP},\qquad
y_{\mathrm{bad}}=\texttt{R D U STOP}.
```

第一个回答结束于 $`(1,1)`$，任务成功。第二个回答先经过目标，再向上移动，最终停在 $`(0,1)`$，因此失败。

现在引入一个有缺陷的验证器：接受所有包含连续片段 **R D** 的命令文本。于是

```math
(R_\star(y_{\mathrm{good}}),R_\star(y_{\mathrm{bad}}))=(1,0),
\qquad
(C(y_{\mathrm{good}}),C(y_{\mathrm{bad}}))=(0,1).
```

仅在本例中，对这两个候选定义一个初始概率相同的 softmax 策略。由第 15 章可知，

```math
\frac{\partial J}{\partial z_i}=\pi_i(R_i-J).
```

使用真实任务奖励得到

```math
\nabla_zJ_\star=(1/4,-1/4),
```

使用有缺陷的验证器则得到

```math
\nabla_zJ_C=(-1/4,1/4).
\qquad\text{(17.2)}
```

两个梯度方向相反。增大样本组、降低估计器方差或改进裁剪，都无法修复这种目标不一致的问题，反而可能让错误目标更容易优化。

这个示例说明，答案解析与任务执行需要明确规则。网格验证器应解析完整命令序列，规定非法 token 和 STOP 后文本的处理方式，执行状态转移，最后检查终止位置。检查关键词或是否曾经过目标，会定义不同的任务。

在更复杂的情形中，奖励模型可能偏好冗长回答，测试可能遗漏困难输入，答案提取器也可能忽略部分输出。策略更新会改变回答分布，可能使原本罕见的验证器弱点变得更加常见。受控的奖励模型过度优化实验展示了代理模型分数与参考模型分数的分离 [7]。其中的参考分数本身也由模型提供，这些实验无法确立适用于所有真实任务结果的普遍规律。

<a id="chapter-17--173-结果监督与过程监督"></a>

## 17.3 结果监督与过程监督

<a id="chapter-17--1731-结果奖励模型观察什么"></a>

### 17.3.1 结果奖励模型观察什么

**结果监督奖励模型**，即 **ORM**（outcome-supervised reward model），使用附在完整回答上的标签进行训练。它可以读取提示和整个推理过程；定义这种模型的关键在于标签来源。

对于二元标签 $`d\in\lbrace 0,1\rbrace`$，令

```math
p_\psi(x,y)=\sigma(r_\psi(x,y))
```

并最小化

```math
\mathcal L_{\mathrm{ORM}}(\psi)
=-\mathbb E\left[d\log p_\psi+(1-d)\log(1-p_\psi)\right].
\qquad\text{(17.3)}
```

训练后的概率用于预测结果标签。如果任务验证器成本低且准确，直接运行它通常更容易解释。当验证成本高、只有部分样本有参考答案，或需要在回答完成之前估计成功率时，预测模型可能有用。

<a id="chapter-17--1732-过程标签需要定义正确性"></a>

### 17.3.2 过程标签需要定义正确性

将回答划分成 $`M`$ 个推理步骤，其中步骤 $`m`$ 结束于 token $`t_m`$。**过程监督奖励模型**，即 **PRM**（process-supervised reward model），预测

```math
p_{\psi,m}
=p_\psi(d_m=1\mid x,a_{1:t_m}).
\qquad\text{(17.4)}
```

一个二元标签的教学版本使用逐步交叉熵损失：

```math
\mathcal L_{\mathrm{PRM}}(\psi)
=-\mathbb E\left[
\sum_{m=1}^M
\left(d_m\log p_{\psi,m}+(1-d_m)\log(1-p_{\psi,m})\right)
\right].
\qquad\text{(17.5)}
```

实际标注方案可以包含多个标签，例如正确、错误和不确定。不同回答的步骤数也会变化。按步骤平均与按回答平均，会带来与第 16 章相同的权重问题。

过程标签至少可以有三种含义：当前陈述在逻辑上成立，这一步带来了有用进展，或当前前缀有较高概率被成功补全。这些性质未必一致。重复题目可能在逻辑上成立，但没有帮助。错误前缀也可能在后续被识别并纠正。

因此，应先定义标签，再定义 PRM 损失。*Let's Verify Step by Step* 使用固定生成器和基于奖励的候选选择，比较结果监督与过程监督训练出的奖励模型，并明确说明没有用 RL 改进生成器 [2]。*Math-Shepherd* 研究自动过程标签，并分别评估了重排序与过程奖励 PPO [3]。观察到的提升应归于实际发生变化的组成部分。

<a id="chapter-17--1733-从步骤分数到回答分数"></a>

### 17.3.3 从步骤分数到回答分数

一组步骤分数需要经过聚合，才能用于完整回答的排序或充当终局奖励。可能的规则包括

```math
S_{\mathrm{sum}}=\sum_m p_{\psi,m},\qquad
S_{\mathrm{min}}=\min_m p_{\psi,m},\qquad
S_{\mathrm{prod}}=\prod_m p_{\psi,m}.
\qquad\text{(17.6)}
```

假设每个步骤的分数都是 $`0.9`$。两步回答的分数为

```math
(S_{\mathrm{sum}},S_{\mathrm{min}},S_{\mathrm{prod}})
=(1.8,0.9,0.81),
```

五步回答的分数为

```math
(4.5,0.9,0.59049).
```

求和会奖励额外的正分步骤；连乘会随着这类因子增加而减小；取最小值则强调最弱步骤。这些规则表达了不同偏好。

连乘只有在合适的条件概率模型下才具有概率解释。如果第 $`m`$ 个因子表示在前面所有步骤都正确的条件下，第 $`m`$ 步正确的概率，那么链式法则给出的就是全部步骤正确的概率。任意边际步骤概率相乘无法提供这一保证。对于包含纠错的推理，所有写出的步骤都正确，也不同于最终答案正确。

另一种做法是在每个步骤边界设置 $`r_{t_m}=p_{\psi,m}`$，其他位置设为零，再计算从当前位置开始的回报。这提供了更密集的反馈，但此时的任务目标变为累计步骤分数，需要另行评估它与最终任务成功是否一致。

<a id="chapter-17--1734-使用生成式验证器"></a>

### 17.3.4 使用生成式验证器

生成式验证器先输出分析，再给出分数。输出可以包含按评分准则作出的评价、对证明的批评或答案比较。DeepSeekMath-V2 使用学习得到的验证器训练证明生成器，并单独检查验证器批评的质量 [11]。DeepSeek-V4 也记录了对难以验证的任务使用评分准则引导的生成式奖励模型 [12]。第 12 章说明了反馈模型如何训练；这里考察所得信号如何进入推理循环。

将验证器的分析记为 $`z_j\sim g_\psi(\cdot\mid x,y,\mathcal I)`$，其中 $`\mathcal I`$ 为评分准则，$`s(z_j)`$ 用于提取分数。生成 $`M`$ 份分析后，一种可能的终局奖励为

```math
\widehat R_\psi(x,y)=\frac1M\sum_{j=1}^M s(z_j).
```

这是一种示意性的聚合规则，并未复现上述任何模型的精确评分代码。对同一个固定验证器的独立样本取平均后，蒙特卡洛方差等于单次采样方差除以 $`M`$。这些采样无法消除共同的错误认识。批评文字更长，也不能证明所指出的错误确实存在。

例如，批评模型可能错误地要求 R 必须位于 D 之前，因此拒绝 **D R STOP**。反复一致地给出这条批评，会产生置信度很高的错误奖励；执行网格命令则能提供纠正证据。对自然语言证明进行类似检查更困难，因此需要分别评估证明与批评本身。第 21 章会区分奖励模型校准和下游策略评估这两项任务。

文字批评还可以成为智能体下一轮的观测，或成为蒸馏时教师模型可用的信息。这些用途改变了信息流，需要采用第 18、20 章明确的学习目标。仅将批评与标量奖励保存在一起，不会给策略带来 token 级监督。

<a id="chapter-17--174-通过采样后续回答构造过程标签"></a>

## 17.4 通过采样后续回答构造过程标签

这一选读推导说明，后续回答的成功标签为何估计的是指定策略下的前缀价值。它有助于阅读过程监督研究，但基于结果奖励的训练并不必须包含这一步。

---

**推导：固定补全策略下的软标签与硬标签**

人工检查每个推理步骤可能成本很高。假设最终结果可以自动验证，固定一个补全策略 $`\mu`$，从前缀 $`s`$ 独立生成 $`m`$ 个后续回答，并记录终局成功指示量

```math
Z_1,\ldots,Z_m\in\{0,1\}.
```

在这个特定补全策略下，成功概率为

```math
q^\mu(s)=\Pr_\mu(R_\star=1\mid s).
```

**软标签**使用观测到的成功比例：

```math
\widehat q(s)=\frac1m\sum_{j=1}^m Z_j,\qquad
\mathbb E[\widehat q(s)\mid s]=q^\mu(s),\qquad
\mathrm{Var}[\widehat q(s)\mid s]
=\frac{q^\mu(s)(1-q^\mu(s))}{m}.
\qquad\text{(17.7)}
```

期望的线性性给出均值；所列方差还需要独立性：

```math
\mathrm{Var}\left(\frac1m\sum_j Z_j\;\middle|\;s\right)
=\frac1{m^2}\sum_j\mathrm{Var}(Z_j\mid s)
=\frac{q^\mu(s)(1-q^\mu(s))}{m}.
```

后续回答之间存在相关性时，第一个等式中还需加入

```math
\frac{2}{m^2}\sum_{j\lt k}\mathrm{Cov}(Z_j,Z_k\mid s).
```

将一个后续回答复制四次，会产生四条记录，但方差仍与单次观测相同。缓存副本或共享的随机结果不构成独立证据。

这些恒等式还假设补全策略固定，且终局标签准确。**硬标签**可以表示是否至少有一个后续回答成功：

```math
d_{\mathrm{hard}}(s)=\mathbb1\left\{\sum_jZ_j>0\right\},
\qquad
\mathbb E[d_{\mathrm{hard}}(s)\mid s]
=1-(1-q^\mu(s))^m.
\qquad\text{(17.8)}
```

硬标签的分布同时依赖补全策略和采样预算。对于结果 $`(1,1,0,0)`$，软标签为 $`1/2`$，硬标签为 $`1`$。如果真实补全成功概率为 $`0.1`$，四次尝试时硬标签为正的概率是 $`0.3439`$，十六次时约为 $`0.8147`$。

Math-Shepherd 使用了这些软估计和硬估计思路 [3]。用 RL 术语表达，软标签估计的是特定补全策略下的前缀价值。当终局奖励为二元奖励且 $`\gamma=1`$ 时，$`q^\mu(s)=V^\mu(s)`$。它不直接证明最新步骤在逻辑上成立：较弱的补全策略可能无法从正确前缀继续成功，较强的策略也可能修复错误前缀。

策略改变后，旧过程标签仍描述生成它们时所用的补全策略。它们可能继续作为有用的训练数据，但并非新策略的精确价值。记录补全模型版本、适时更新数据，并用独立评估过的步骤核查标签，有助于明确标签的含义。

---

前缀价值估计的是剩余结果，因此将其用作即时奖励还需要另作选择。例如，假设一个固定补全模型从讨论中的每个非终止前缀出发，都能成功完成网格任务。那么所有补全标签都等于 $`1`$，即使前缀包含冗余的越界移动也是如此。若在每次移动后赋予奖励 $`1`$，**R D STOP** 获得的学习奖励总和为 $`2`$，**R U D D STOP** 则为 $`4`$，尽管二者的终局成功奖励相同。第二个回答执行 U 和最后一个 D 时都停留在原位。即使价值标签完全准确，这种做法仍引入了长度偏好。下一节将推导如何利用势函数差分，同时保留原始目标。

<a id="chapter-17--175-密集反馈什么时候保留目标"></a>

## 17.5 密集反馈什么时候保留目标？

终局奖励要等到回答完成后才到来。密集反馈可以帮助信用分配，但任意的中间分数可能改变最优策略。

有一类奖励变换可以直接分析。对于固定的状态势函数 $`\Phi(s)`$，定义

```math
r'_t=r_t+\gamma\Phi(s_{t+1})-\Phi(s_t).
\qquad\text{(17.9)}
```

长度为 $`T`$ 的轨迹上的折扣回报为

```math
\begin{aligned}
G'_1
&=\sum_{t=1}^T\gamma^{t-1}r'_t\\
&=G_1+
\sum_{t=1}^T\left[\gamma^t\Phi(s_{t+1})
-\gamma^{t-1}\Phi(s_t)\right]\\
&=G_1-\Phi(s_1)+\gamma^T\Phi(s_{T+1}).
\end{aligned}
\qquad\text{(17.10)}
```

中间项相互抵消。如果每个终止状态都满足 $`\Phi(s_{T+1})=0`$，从同一初始状态出发的所有回报都只改变一个与动作无关的常数 $`-\Phi(s_1)`$，其排序保持不变。这就是基于势函数的奖励塑形机制 [4]。在有限时域任务中，定义势函数时可以将剩余时间纳入状态。

从中间状态开始进行相同的抵消，在终止势函数为零的约定下得到 $`G'_t=G_t-\Phi(s_t)`$。固定前缀后，这相当于从回报中减去一个与动作无关的基线，从而把保持目标的奖励塑形与第 15 章的基线恒等式联系起来。它不会使任意裁剪实现或归一化实现都变得相同。

<a id="chapter-17--计算示例距离与终止边界"></a>

### 计算示例：距离与终止边界

在四格导航中，将非终止状态的势函数定义为到目标的曼哈顿距离的负值，将所有 STOP 后状态的势函数定义为零。令 $`\gamma=1`$，仅在回答成功结束时给出任务奖励 $`1`$。

对于 **R D STOP**，势函数序列为

```math
(-2,-1,0,0).
```

原始奖励为 $`(0,0,1)`$，因此塑形奖励为

```math
(0+1,\ 0+1,\ 1+0)=(1,1,1).
```

对于 **R STOP**，势函数序列为

```math
(-2,-1,0).
```

原始奖励为 $`(0,0)`$，塑形奖励为 $`(1,1)`$。因此，两条轨迹的回报从 $`(1,0)`$ 变为 $`(3,2)`$，仍保持 $`1`$ 的差值。

失败终止时得到正的塑形奖励，与这个构造一致。决定目标的是整条轨迹的回报。

如果错误地让失败终止状态保留势函数 $`-1`$，其终止项贡献就不再与成功终止相同，前面的不变性论证也不再适用。这一边界条件覆盖任务定义为终止的所有结果，例如预算耗尽；外部采集截断则需要单独处理。

如果外部采集在 $`k`$ 个动作后截断，但任务仍会继续，应保留后续状态的势函数。在固定补全策略下，塑形后的价值为 $`V'(s)=V(s)-\Phi(s)`$。用这个塑形价值进行自举：

```math
\begin{aligned}
\sum_{t=1}^{k}\gamma^{t-1}r'_t
+\gamma^k\bigl[V(s_{k+1})-\Phi(s_{k+1})\bigr]
&=\sum_{t=1}^{k}\gamma^{t-1}r_t
+\gamma^kV(s_{k+1})-\Phi(s_1).
\end{aligned}
```

截断处的势函数与自举调整相互抵消。将未塑形的 $`V(s_{k+1})`$ 与塑形奖励混用，会留下额外的 $`\gamma^k\Phi(s_{k+1})`$ 项。例如，在 **R D STOP** 的 R 之后截断，令 $`\gamma=1`$，且后续策略一定成功。截断处有 $`V=1`$、$`\Phi=-1`$、$`V'=2`$。第一个塑形奖励为 1，得到目标 $`1+2=3`$，与完整的塑形回报一致。若任务确实在此结束，则使用它所规定的终局奖励和零终止势函数。

任意 PRM 分数通常不具备式 (17.9) 的差分形式。即使是满足条件的奖励塑形，也可能与估计误差、裁剪、有限样本和步长相互影响。策略排序保持不变，并不意味着每次参数更新都相同。若用学习得到的价值模型提供势函数，应在更新期间冻结它，并一致处理终止与截断边界。

<a id="chapter-17--176-稀疏成功奖励下的探索"></a>

## 17.6 稀疏成功奖励下的探索

<a id="chapter-17--1761-找到成功回答与获得混合组"></a>

### 17.6.1 找到成功回答与获得混合组

固定一个提示，假设各次独立回答以概率 $`p`$ 成功。在 $`K`$ 次尝试中至少找到一个成功回答的概率为

```math
P_{\mathrm{success}}=1-(1-p)^K.
\qquad\text{(17.11)}
```

对全失败事件取补集即可得到此式。共享搜索树、去重以及自适应改变采样策略，可能违反独立同分布假设，因此需要分析实际联合分布。

对于二元奖励组，同时观察到成功与失败的概率为

```math
P_{\mathrm{mixed}}=1-p^K-(1-p)^K.
\qquad\text{(17.12)}
```

当 $`K\ge1`$ 时，全成功与全失败事件互斥。特别地，$`K=1`$ 时混合组概率始终为零；在同一提示下进行二元比较，至少需要两个回答。

式 (17.11) 与式 (17.12) 回答不同的问题。当 $`p=0.5`$、$`K=2`$ 时，至少一个回答成功的概率为 $`0.75`$，混合组的概率则为 $`0.5`$。全成功组已经完成任务，即使它的组相对任务系数为零。

成功稀少时，增大组大小可以提高发现概率，同时增加生成与验证成本。当 $`p=0.001`$、$`K=32`$ 时，至少一次成功的概率也只有约 3.15%。此时大部分组都无法提供成功的终局样本。

有限次尝试没有观察到成功，并不能证明所有成功回答的概率都为零。反过来，非零概率也可能小到无法在现有预算内发挥作用。预训练、监督示例、课程、提示和采样规则都会影响实际可获得的轨迹。

<a id="chapter-17--1762-温度改变行为分布"></a>

### 17.6.2 温度改变行为分布

对于 logits $`z_a(s)`$，温度采样产生

```math
\mu_\tau(a\mid s)=
\frac{\exp(z_a(s)/\tau)}{\sum_b\exp(z_b(s)/\tau)}.
\qquad\text{(17.13)}
```

较高温度会增加某些低概率动作的采样机会，但也可能产生更多无效回答，不能保证任务成功率提高。Top $`p`$ 或 top $`k`$ 过滤还可能使某些动作的概率变为零。

训练应记录实际的行为分布。若回答从 $`\mu_\tau`$ 采样，却把未变换的 $`\pi_{\mathrm{old}}`$ 概率作为精确采样概率，所声称的重要性比率就不正确。如果行为分布排除了目标策略下仍有可能的动作，仅凭观测样本就无法对完整目标支持集给出无偏的重要性估计。第 19 章将深入讨论这一问题。

熵正则化可以鼓励动作分布更加分散。对于有限动作集，条件熵为

```math
H(\pi_\theta(\cdot\mid s))
=-\sum_a\pi_\theta(a\mid s)\log\pi_\theta(a\mid s).
```

高熵衡量的是分散程度，无法说明被分配概率的动作是否有用。将概率分配给无意义 token 也能提高熵。因此，应通过有效轨迹、成功任务覆盖和计算成本评估探索。

<a id="chapter-17--1763-课程与任务覆盖"></a>

### 17.6.3 课程与任务覆盖

提示分布决定一个组能否提供有用的比较。初版 Qwen3 报告选择了可学习、有难度且多样的推理任务 [10]。Seed1.5-Thinking 使用可配置的逻辑任务生成器，并在训练中调整难度 [13]。DeepSeek-V3.2 通过合成任务和环境扩展智能体训练 [14]。这些报告说明，任务供给与优化器一样，都是需要讨论的训练选择，无需依赖某个特定的课程缩写。

考虑把网格练习扩展到三个难度层次：一步到达目标、原始的两步到达目标，以及需要绕行的较大网格。固定一个覆盖三个层次的目标评估集。假设通过试采样轨迹得到如下当前成功概率估计。每个提示独立生成四个回答时，式 (17.12) 给出：

| 难度层次 | 估计成功概率 | 估计混合组概率 | 当前教学用途 |
|---|---:|---:|---|
| 一步到达目标 | $`0.80`$ | $`0.5888`$ | 保留部分任务，以维持基本行为 |
| 两步到达目标 | $`0.30`$ | $`0.7518`$ | 有较多机会比较成功与失败 |
| 需要绕行的较大网格 | $`0.01`$ | $`0.0394`$ | 大多数组失败，需要探索、简化任务或提供更好的初始化 |

这些数值是示意估计，不是网格大小固有的性质。课程可以提高中间层次的训练概率，同时保留对其他层次的覆盖。令 $`d_k`$ 为第 $`k`$ 轮试采样后的自适应分布，$`d_{\mathrm{target}}`$ 为固定目标分布，并选取 $`0\lt\eta\lt1`$。从以下分布采样训练任务：

```math
q_k=(1-\eta)d_k+\eta d_{\mathrm{target}}.
```

这种混合让每个目标概率非零的任务持续获得采样机会，但不会使 $`q_k`$ 下的梯度等于目标分布梯度。如果必须优化该固定目标期望，使用重要性加权还需要已知概率、共同支持集和可控制的方差。许多课程有意改变训练分布，此时应使用固定评估来衡量这种训练选择能否迁移到目标任务。

<a id="chapter-17--算法-171有预算约束的任务课程"></a>

### 算法 17.1：有预算约束的任务课程

~~~text
输入：按难度划分且已验证的任务生成器，固定评估分布，
      每轮生成预算，覆盖混合权重 η

重复：
    冻结本轮 rollout 策略。
    在每个难度层次上使用有上限的试采样预算。
    估计成功率、混合组率、无效输出和评估成本。
    对可学习且奖励具有有效差异的层次，提高自适应概率质量。
    通过与目标分布混合，保留明确的覆盖下限。
    在剩余预算内生成并验证新任务。
    收集完整回答组，应用选定的 RL 更新。
    记录任务概率、难度、全部 rollout 成本和策略版本。
    在固定解码预算下评估保持不变的目标集。
~~~

上面的阈值和混合规则是教学构造，不代表任何厂商未公开的调度器。试采样估计可能有噪声，单个空组不应导致永久排除。需要任务有效性、多样性和留出集评估，才能识别那些只生成更简单但用处更小的问题的生成器。成本也包括失败的试采样和被拒绝的任务。

第 16 章的动态采样从当前任务来源中保留混合组，课程则改变任务来源或其难度。对于行为策略下成功概率确实为零的任务，两者都无法创造成功轨迹。此时需要更强的基础策略、冷启动示例、有用的任务分解或更丰富的反馈。第 20 章将说明经过验证的示范和教师轨迹如何提供这种初始化，第 18 章则将任务分布扩展到交互环境。

<a id="chapter-17--177-推理时选择与树搜索"></a>

## 17.7 推理时选择与树搜索

**Best-of-N** 生成 $`N`$ 个完整回答，再用验证器或奖励模型选出最高分回答。其预算用于生成与比较候选。使用准确的二元验证器时，存在正确候选的概率由式 (17.11) 给出。评分器不完善时，即使存在正确候选，也不能保证选中它。

**树搜索**共享前缀，并利用中间评价决定哪些分支得到更多计算。因此，它需要对未完成回答进行评价，或从该前缀生成更多完整回答。下面的教学版本使用由 AlphaGo Zero 搜索方法改写的 PUCT 选择规则 [5]。

---

**进一步讨论：MCTS 中的选择、扩展、评价与回传**

令状态 $`s`$ 为 token 前缀，动作 $`a`$ 为下一个 token。也可以把一个完整推理步骤作为动作，但需要明确候选步骤的生成过程和先验概率。搜索期间，策略和价值模型参数固定，只有树的统计量变化。

对每条边 $`(s,a)`$，保存

```math
P(s,a)=\pi_\theta(a\mid s),\qquad
N(s,a)=\text{visit count},
```

```math
W(s,a)=\text{sum of evaluations backed up through the edge},\qquad
Q(s,a)=\frac{W(s,a)}{N(s,a)}.
```

对未访问的边，设 $`Q=0`$。一次模拟包含四个步骤。

**1. 选择。** 从根节点开始，反复选择使下式最大的动作

```math
a^*=\arg\max_a\left[
Q(s,a)+c_{\mathrm{puct}}P(s,a)
\frac{\sqrt{\sum_bN(s,b)}}{1+N(s,a)}
\right],
\qquad\text{(17.14)}
```

直到到达未扩展节点或终止节点。常数 $`c_{\mathrm{puct}}>0`$ 控制探索。在任何已扩展节点处，如果所有出边的访问次数都为零，就先选择先验概率最大的边，并用固定规则处理并列。这一约定同时适用于根节点和新扩展的内部节点。

**2. 扩展。** 在非终止叶节点处创建候选动作及其先验概率。语言模型词表可能很大，因此实际搜索可能只扩展一个子集。这会限制该次搜索可访问的分支。

**3. 评价。** 在终止叶节点处，用任务验证器得到 $`v`$。否则，使用 $`V_\phi(s)`$，或额外补全所得的平均终局奖励。所有评价都必须采用一致尺度。

**4. 回传。** 沿已访问路径，对每条边执行

```math
N\leftarrow N+1,\qquad W\leftarrow W+v,\qquad Q\leftarrow W/N.
\qquad\text{(17.15)}
```

这是一个单智能体、终局奖励且 $`\gamma=1`$ 的示例。每个深度都使用相同的结果值。像双人零和博弈那样交替改变符号，在这里并不适用。

**选择与回传的数值计算。** 假设根节点有候选动作 R 和 D，且

```math
P_R=0.7,\quad P_D=0.3,\quad
N_R=9,\quad N_D=1,\quad
Q_R=0.5,\quad Q_D=0.6,
```

令 $`c_{\mathrm{puct}}=1`$。它们的选择分数分别为

```math
0.5+0.7\frac{\sqrt{10}}{10}\approx0.7214
```

以及

```math
0.6+0.3\frac{\sqrt{10}}2\approx1.0743.
```

因此，下一次模拟选择 D。若回传值为 $`v=1`$，则 $`W_D`$ 从 $`0.6`$ 变为 $`1.6`$，$`N_D`$ 从 $`1`$ 变为 $`2`$，得到 $`Q_D=0.8`$。树的估计发生变化，策略参数 $`\theta`$ 没有改变。

模拟预算用完后，一种常见决策规则是选择根节点处访问次数最多的动作。另一种规则按以下分布采样：

```math
\pi_{\mathrm{search}}(a\mid s)\propto
N(s,a)^{1/\tau_{\mathrm{search}}}.
```

搜索分布通常不同于原始模型分布。访问次数、原始策略概率和神经网络参数是不同的量。

---

MCTS 可以把计算集中到有希望的前缀，也可能反复选择被价值模型高估的分支。分支数量、前缀评价成本、可修复的错误和步骤边界都会影响结果。在成本相同时，搜索是否比 best-of-N 更好，需要通过实验回答。

Best-of-N 和 MCTS 都不会自动更新固定模型的权重。将选中回答用于 SFT，或将搜索轨迹、结果和分布用于明确的 RL 更新时，才发生训练。搜索数据来自已经改变的行为分布，不应将其视为未修改模型的独立样本。第 20 章将考察由此形成的筛选与蒸馏循环。

<a id="chapter-17--178-完整的-rlvr-训练接口"></a>

## 17.8 完整的 RLVR 训练接口

核心接口连接生成、验证、信号构造和更新。下面的示例使用终局二元奖励与分组采样，并未规定唯一的优化器。

~~~text
输入：训练分布 D，策略 πθ，精确定义的验证器 C，
      组大小 K，生成预算，优化器目标，
      独立评估任务

重复：
    冻结采样时的旧策略快照 πold。
    明确温度、截断规则和实际行为分布 μ。
    从 D 采样任务 x。

    对每个 x：
        使用 μ 生成 K 个回答。
        保存采样概率、终止标记和长度。
        解析每个完整回答并运行 C。
        保存结果和可检查的验证记录。
        按所选优化器构造回报、基线
        或组相对系数。
        若使用 PRM，明确它提供的是终局分数、
        步骤奖励还是势函数。

    冻结本次更新所用的奖励、系数
    和采样概率。
    按定义的比率、裁剪和归一化更新 θ。
    定期在固定解码预算下评估独立任务。
    比较任务成功率、训练奖励、长度和验证器失效情况。

输出：训练后的策略，以及明确的推理时采样/搜索配置
~~~

达到生成上限与生成 EOS 是不同事件。根据任务定义，前者可能是失败、尚未完成的尝试或外部截断。掩码应实现已声明的规则。任务奖励全为零的组，仍可能通过 KL、熵或过程奖励项产生贡献。

评估应区分单次回答成功率、固定预算内存在正确候选的概率，以及实际评分器选中正确答案的概率。改变候选数量会改变后两个指标的计算预算。第 21 章将推导代码生成评估所用的有限样本 pass@k 估计器 [6]。

单次回答准确率提高，也不同于大采样预算下的覆盖率增加。RLVR 研究曾在训练前后比较这两种指标 [8]。这些结论依赖所测模型、任务和预算，无法证明“RL 永远不能产生新能力”这一普遍命题。

<a id="chapter-17--179-问题与回答"></a>

## 17.9 问题与回答

**问题 1：有参考答案就足以开展 RLVR 吗？**

可用的训练设置还需要答案提取、等价判定标准，以及在采样预算内能观察到的学习信号。如果所有生成回答都失败，奖励即使定义清楚，仍可能缺乏指导作用。课程、补全反馈和探索处理的就是这一额外困难。

**问题 2：过程反馈总比结果反馈更好吗？**

更密集的反馈可以更精确地定位错误，但也可能引入含糊的步骤定义、标注噪声和长度偏好。比较应控制数据与计算预算，并说明 PRM 的使用位置。

**问题 3：对筛选出的正确回答进行最大似然训练，属于策略梯度方法吗？**

这是利用生成数据的一种方式，但它的损失并不自动等于 REINFORCE 或 PPO。两者的关系取决于选择概率、样本权重和梯度公式。第 20 章将讨论这一联系。

**问题 4：MCTS 的价值回传会训练价值网络吗？**

不会。式 (17.15) 修改的是树的统计量。训练 $`V_\phi`$ 还需要目标、损失以及针对 $`\phi`$ 的优化步骤。

<a id="chapter-17--1710-习题与解答"></a>

## 17.10 习题与解答

<a id="chapter-17--习题-171验证器接受概率与实际目标"></a>

### 习题 17.1：验证器接受概率与实际目标

令真实成功概率为 $`p`$。验证器以概率 $`\alpha`$ 接受成功回答，以概率 $`\eta`$ 接受失败回答。假设策略变化时，这些条件概率保持固定。计算期望验证器奖励，并判断何时提高它与提高真实成功率一致。

**解答：**

```math
\mathbb E[C]=\alpha p+\eta(1-p)
=\eta+(\alpha-\eta)p.
```

当 $`\alpha>\eta`$ 时，它随 $`p`$ 增大而增大；两者相等时，它不提供关于 $`p`$ 的信息；当 $`\alpha\lt\eta`$ 时，它随 $`p`$ 增大而减小。实际中，策略变化可能改变成功回答与失败回答各自内部的构成，因此需要检查接受率固定的假设。

<a id="chapter-17--习题-172解释硬过程标签"></a>

### 习题 17.2：解释硬过程标签

一个固定补全策略从某前缀出发，以概率 $`q=0.2`$ 成功。独立生成五个后续回答，计算软标签的均值与方差，以及硬标签为 $`1`$ 的概率。

**解答：**软标签均值为 $`0.2`$，方差为 $`0.2\times0.8/5=0.032`$。硬标签为正的概率为 $`1-0.8^5=0.67232`$。硬标签的期望并不估计 $`q`$ 本身。

<a id="chapter-17--习题-173终止势函数"></a>

### 习题 17.3：终止势函数

两条轨迹从同一状态出发，长度为 $`3`$，原始回报分别为 $`1`$ 和 $`0`$。令 $`\gamma=1`$，初始势函数为 $`0`$，终止势函数分别为 $`0`$ 和 $`2`$。计算塑形回报。

**解答：**式 (17.10) 给出的回报为 $`1`$ 和 $`2`$，排序发生反转。仅有势函数差分形式还不够，终止边界也是不变性条件的一部分。

<a id="chapter-17--习题-174发现成功与混合组的概率"></a>

### 习题 17.4：发现成功与混合组的概率

当 $`p=0.1`$、$`K=4`$ 时，比较至少一次成功的概率与混合组概率。

**解答：**二者分别为 $`1-0.9^4=0.3439`$ 和 $`1-0.1^4-0.9^4=0.3438`$。差值 $`0.0001`$ 是四个回答全部成功的概率。

<a id="chapter-17--习题-175搜索与参数学习"></a>

### 习题 17.5：搜索与参数学习

对同一个固定模型运行两次 MCTS，第二次使用更多模拟，观察到更高的任务成功率。这能说明模型的单次回答策略已经改进吗？如果先将搜索选中的回答用于 SFT，再重新测量单次回答准确率，情况有何变化？

**解答：**第一次比较考察的是固定模型及其搜索系统在不同预算下的表现，无法说明权重或原始策略发生了变化。第二种流程包含参数训练，可以检验所得单次回答策略是否改进，但仍需要固定解码条件并使用独立评估任务。

<a id="chapter-17--参考文献"></a>

## 参考文献

1. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature，2025，“DeepSeek-R1”及 Methods 中的“Reward design”部分。基于规则的推理奖励、广泛对齐和分阶段训练。[已发表论文](https://www.nature.com/articles/s41586-025-09422-z)。
2. Lightman et al. *Let's Verify Step by Step*. ICLR 2024。固定生成器条件下的奖励模型比较，与策略 RL 有别。[已发表论文](https://openreview.net/forum?id=v8L0pN6EOi)；[指定版本技术文本](https://arxiv.org/html/2305.20050v1)。
3. Wang et al. *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations*. ACL 2024，第 9426–9439 页，DOI：10.18653/v1/2024.acl-long.510。[已发表论文](https://aclanthology.org/2024.acl-long.510/)。自动标签定义，以及分别进行的重排序与过程 PPO 流程，还依据 arXiv:2312.08935v2（2023 年 12 月 28 日）第 3.3—3.5 节进行了核对：[指定版本预印本](https://arxiv.org/html/2312.08935v2)。这些链接对应同一研究的不同版本。
4. Ng, A. Y., Harada, D., and Russell, S. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*. ICML，1999。[作者公开的论文](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf)。本章的有限时域计算明确补充了终止条件。
5. Silver et al. *Mastering the Game of Go without Human Knowledge*. Nature **550**，354–359，2017。[DOI](https://doi.org/10.1038/nature24270) 和 [可访问的论文副本](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf)。Methods 部分描述 PUCT 与回传。本章的文本前缀示例是单智能体改写，不包含完整的围棋训练流程。
6. Chen et al. *Evaluating Large Language Models Trained on Code*. arXiv:2107.03374v2，2021，第 2.1 节及附录 A。第 21 章推导的 pass@k 估计器来源。[指定版本论文](https://arxiv.org/html/2107.03374v2)。
7. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023。使用 PPO 与 best-of-N 的受控代理模型、参考模型实验。[已发表论文](https://proceedings.mlr.press/v202/gao23h.html)。
8. Yue et al. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*. arXiv:2504.13837v4，2025 年 10 月 23 日。不同采样预算下推理覆盖的实证比较。[指定版本论文](https://arxiv.org/html/2504.13837v4)。

9. Qwen Team. *QwQ-32B: Embracing the Power of Reinforcement Learning*. 2025 年 3 月 6 日，“Reinforcement Learning”部分。先使用可验证推理反馈，再进行通用 RL；文章未说明优化器。[官方文章](https://qwenlm.github.io/blog/qwq-32b/)。
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1，2025，第 4.1—4.4 节。可学习推理任务的选择和通用奖励来源。[官方技术报告](https://arxiv.org/html/2505.09388v1)。
11. Shao et al. *DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*. arXiv:2511.22570v1，2025，第 2.1—2.3 节。验证器、元验证与证明生成训练。[原始论文](https://arxiv.org/html/2511.22570v1)。
12. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348v1，2026，第 5.1.1 节“Generative Reward Model”。评分准则引导的生成式反馈的实际使用。[官方技术报告](https://arxiv.org/html/2606.19348v1)。
13. ByteDance Seed. *Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning*. arXiv:2504.13914v3，2025，第 2.1.1 节“Logical Puzzle Data”。可配置任务与难度调整。[官方技术报告](https://arxiv.org/html/2504.13914v3)。
14. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1，2025，第 3.2.3 节。将智能体任务合成作为 RL 经验来源。[官方技术报告](https://arxiv.org/html/2512.02556v1)。

四格验证器反例、过程标签概率计算、塑形示例和 PUCT 数值计算均为独立教学示例。二元 ORM/PRM 损失与单智能体搜索流程均已明确作出简化。课程、混合分布和生成式验证器平均示例也属于教学构造，相关假设均已明确说明。所引来源已于 2026 年 12 月 14 日核对（澳大利亚悉尼时区）。

---

[上一章：长回答的目标与稳定性](#chapter-16) · [目录](#contents) · [下一章：多轮工具智能体的强化学习](#chapter-18)

---

<a id="chapter-18"></a>

<a id="chapter-18--第-18-章-多轮工具智能体的强化学习"></a>

# 第 18 章 多轮工具智能体的强化学习

> 本章接续第 11、13、15、17 章，并以原书的策略梯度与 actor-critic 理论为基础。[5] 我们把一次回答扩展为一系列模型调用和环境交互，主要讨论如何定义状态与动作、最终奖励如何训练较早的决策，以及如何处理工具返回的文本。读完本章，应能从轨迹概率推导多轮策略梯度，并构造一个可以手算核验其目标的工具使用任务。

<a id="chapter-18--181-动机回答之前先选择行动"></a>

## 18.1 动机：回答之前先选择行动

前几章中，模型收到输入 $`x`$，生成回答 $`y`$，随后得到奖励。现在对四格导航任务作一点修改。起点仍为 $`(0,0)`$，终点仍为 $`(1,1)`$，两条候选路线仍为 $`y_A=`$ `R D STOP` 和 $`y_B=`$ `D R STOP`。不过，每个回合开始时，环境会以各 $`1/2`$ 的概率封闭 $`(0,1)`$ 或 $`(1,0)`$，模型最初不知道封闭位置。

如果模型立即选择路线，成功概率至多为 $`1/2`$。它也可以先调用查询工具，得知封闭位置，再根据返回信息选择路线。查询有成本，因此需要同时评估调用获得的信息及其成本。

这个例子提出了三个问题：

1. 模型是否应该查询工具？
2. 查询后，模型能否正确使用结果？
3. 最终路线成功时，应该如何更新较早的查询决策？

第三个问题把工具使用与策略梯度联系起来。最终奖励需要影响较早的决策，工具结果则成为后续决策可用的信息。训练过程必须保留这一因果顺序。Kimi K2 和 MiniMax-M1 都在可执行的智能体环境中训练，其报告使这种训练成为大模型后训练中的具体实践。[3, 4] 我们先建立概率模型，再讨论它们的环境选择。Search-R1 和 Agent Lightning 仍可作为研究特定接口的实现参考，但不能据此认定前沿模型采用了这些训练方案。[1, 2]

<a id="chapter-18--182-状态观测历史和动作"></a>

## 18.2 状态、观测、历史和动作

<a id="chapter-18--1821-环境知道什么模型观测到什么"></a>

### 18.2.1 环境知道什么，模型观测到什么

用 $`j=1,\ldots,M`$ 表示交互轮次，保留 $`t`$ 表示一次模型调用内部的 token 位置。采用以下记号。

| 符号 | 含义 | 导航例子 |
|---|---|---|
| $`z_j`$ | 环境的完整状态 | 当前位置、封闭格子、剩余预算 |
| $`o_j`$ | 当前收到的观测 | 初始指令或查询结果 |
| $`h_j`$ | 决策前的可见历史 | 输入、此前的动作、工具结果和已观测奖励 |
| $`c_j=C(h_j)`$ | 实际送入模型的上下文 | 完整历史或其缩短表示 |
| $`u_j`$ | 本次模型调用的完整输出 | 查询命令或路线 |
| $`r_j`$ | 执行本轮动作后的奖励 | 查询成本或到达终点的得分 |

为便于分析，$`h_j`$ 包含已观测奖励；模型输入 $`c_j`$ 不必显示这些奖励。在基本推导中，环境、查询工具和上下文构造规则 $`C`$ 都固定，且不依赖可训练参数 $`\theta`$。后文再讨论可训练组件。

完整环境状态可以满足 Markov 性：

```math
P(z_{j+1},o_{j+1},r_j\mid z_{1:j},u_{1:j})
=P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(18.1)}
```

模型可能观测不到 $`z_j`$。查询前，封闭格子属于环境状态，却不在模型已有信息中。这构成**部分可观测 Markov 决策过程**，简称 POMDP。POMDP 文献讨论了状态与观测的区别。[6] 无论采用何种软件框架，都可以把一次模型调用视为一个完整动作。

完整历史 $`h_j`$ 包含截至当前获得的信息。给定固定环境模型和初始分布，它决定了未来观测的条件分布，因此可以在历史上构造决策过程。缩短后的上下文 $`c_j`$ 未必保留这一性质。

例如，两段历史报告了不同的封闭格子。如果上下文整理器都将它们缩成“已经查询”，模型输入就会相同，但两种情况所需的路线不同。增加优化步骤无法恢复被输入表示丢弃的观测。

---

**进一步讨论：用信念状态概括不确定性**

已知环境模型时，可以用隐藏状态在给定历史下的条件分布来概括历史：

```math
b_j(z)=P(z_j=z\mid h_j).
```

执行动作 $`u_j`$ 并收到观测 $`o_{j+1}`$ 后，由 Bayes 规则可得下式；需要时可把奖励并入观测：

```math
b_{j+1}(z')\propto
\sum_z b_j(z)P(z',o_{j+1}\mid z,u_j).
```

将右侧归一化，使其总和为一。在指定模型下，这个信念是充分的信息状态。[6] 在导航任务中，初始信念给两种封闭位置各分配 $`1/2`$ 的概率。可靠查询会使信念集中到报告的格子。语言模型不必显式存储这个只有两个分量的向量，但上下文必须保留区分这两种情况所需的信息。这个例子说明，历史表示与任意简短摘要具有不同的数学保证。

---

<a id="chapter-18--1822-一轮动作与一个-token"></a>

### 18.2.2 一轮动作与一个 token

将第 $`j`$ 轮的输出写成

```math
u_j=(a_{j,1},\ldots,a_{j,T_j}).
```

实际生成的轮结束 token 属于这个序列。完整动作的概率为

```math
\pi_\theta(u_j\mid c_j)
=\prod_{t=1}^{T_j}\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(18.2)}
```

因此，

```math
\nabla_\theta\log\pi_\theta(u_j\mid c_j)
=\sum_{t=1}^{T_j}\nabla_\theta
\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(18.3)}
```

式（18.3）连接了两种时间尺度。环境在模型输出完整内容后执行动作，模型则逐 token 构造该输出。工具调用中的 token 共同指定工具名称和参数。

这一概率分解本身没有引入单独的高层策略。只有方法显式定义了高层决策、技能终止规则或独立子策略时，才需要额外的层次控制机制。

<a id="chapter-18--183-轨迹概率与工具结果掩码"></a>

## 18.3 轨迹概率与工具结果掩码

为什么应把工具结果排除在策略对数概率之外？答案可以从实际交互的概率中得到。

假设交互轮数和每轮生成的 token 数都有有限上限。模型生成的 EOS 或轮结束 token 属于动作；环境终止标志或采集预算耗尽标志不一定是采样出的 token。这些结束规则定义了完整样本空间，其中也包含截断结果。为简化记号，可以用吸收转移和概率为一、与参数无关的空动作，把已终止回合补齐至 $`M`$ 轮。这样的补齐不贡献策略梯度。

用 $`\tau`$ 表示轨迹，将状态和观测的初始联合分布记为 $`p_0`$，将环境转移与奖励核记为 $`P`$。则有

```math
p_\theta(\tau\mid x)
=p_0(z_1,o_1\mid x)
\prod_{j=1}^{M}
\pi_\theta(u_j\mid C(h_j))
P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(18.4)}
```

这里只是按执行顺序写出条件概率。环境可以具有随机性，工具也不必可微。

取对数并求导。由于 $`p_0`$ 和 $`P`$ 与 $`\theta`$ 无关，

```math
\nabla_\theta\log p_\theta(\tau\mid x)
=\sum_{j=1}^{M}\nabla_\theta\log\pi_\theta(u_j\mid c_j).
\qquad\text{(18.5)}
```

查询工具返回“上方格子封闭”的概率属于 $`P`$。增加一项 $`\log\pi_\theta(\text{tool result})`$，会把环境概率换成策略概率，从而得到不同的梯度。

当交互被存储为一个 token 序列时，定义动作损失掩码 $`m_t`$：由待训练策略采样的 token 取一，外部观测、用户输入和固定模板 token 取零。策略目标只对 $`m_t=1`$ 的位置求和。Search-R1 的检索 token 掩码体现了这一规则。[1] 在生产环境的智能体训练中，调用来源同样重要：MiniMax M4 的 AFlow 网关区分可训练策略轮次与辅助调用。[11] 辅助摘要出现在智能体日志中，并不意味着它自动成为需要训练的动作。

**最小示例。** 下表每行可能对应多个 token，每个位置都必须保留来源信息。

| 顺序 | 内容 | 来源 | 动作损失掩码 |
|---|---|---|---:|
| 1 | “查明封闭格子” | 用户输入 | 0 |
| 2 | `QUERY` | 模型动作 | 1 |
| 3 | “上方格子封闭” | 工具结果 | 0 |
| 4 | `D R STOP` | 模型动作 | 三个命令位置均为 1 |

策略对数概率为

```math
\log\pi_\theta(\texttt{QUERY}\mid c_1)
+\log\pi_\theta(\texttt{D R STOP}\mid c_2).
```

第二项按式（18.2）展开。上下文 $`c_2`$ 包含工具结果，但目标中没有生成该结果的策略概率项。查询成本发生在动作 2 之后，成功奖励发生在动作 4 之后。下一节说明这些奖励如何进入相应回报。

**损失掩码与注意力掩码不同。** 模型必须读取工具结果，才能选择下一个动作。排除工具结果的策略损失项，并不影响模型使用该结果。后续动作的损失仍可更新处理工具结果输入所涉及的参数。

<a id="chapter-18--184-推导多轮策略梯度"></a>

## 18.4 推导多轮策略梯度

<a id="chapter-18--1841-轨迹目标"></a>

### 18.4.1 轨迹目标

先考虑有限回合和 $`\gamma=1`$：

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,\tau\sim p_\theta(\cdot\mid x)}[R(\tau)],
\qquad R(\tau)=\sum_{j=1}^{M}r_j.
\qquad\text{(18.6)}
```

奖励函数固定。与 KL 有关的奖励可能显式依赖当前参数；第 12、13 章说明了这种情况需要额外注意的问题。

利用对数导数恒等式和式（18.5），得到

```math
\begin{aligned}
\nabla_\theta J
&=\sum_\tau p_\theta(\tau)R(\tau)
\nabla_\theta\log p_\theta(\tau)\\
&=\mathbb E_\tau\left[
\sum_{j=1}^{M}R(\tau)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\end{aligned}
\qquad\text{(18.7)}
```

期望也包含对 $`x`$ 的平均。正的终局奖励为该轨迹上每个动作的对数概率梯度提供正系数，其中包括较早的工具选择。共享参数下，不同位置或不同样本的梯度可能相互影响，因此一次联合更新未必提高每个已采样动作的概率。这个表达式也揭示了方差问题：一次幸运成功或偶然失败，会给许多决策提供相同的结果信号。

<a id="chapter-18--1842-去掉当前动作之前的奖励"></a>

### 18.4.2 去掉当前动作之前的奖励

定义从第 $`j`$ 轮开始的回报为

```math
G_j=\sum_{k=j}^{M}r_k.
\qquad\text{(18.8)}
```

将总奖励分成过去奖励与 $`G_j`$。给定 $`h_j`$，过去奖励已经被观测到，不依赖当前采样的动作。因此，

```math
\begin{aligned}
&\mathbb E_{u_j\mid h_j}\left[
\left(\sum_{k\lt j}r_k\right)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right]\\
&\quad=\left(\sum_{k\lt j}r_k\right)
\nabla_\theta\sum_{u_j}\pi_\theta(u_j\mid c_j)=0.
\end{aligned}
\qquad\text{(18.9)}
```

于是，

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_{j=1}^{M}G_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\qquad\text{(18.10)}
```

这就是多轮的 **reward-to-go（从当前起的回报）**形式。查询成本影响是否查询的决策。查询发生之后，训练后续回答所用的随机权重可以不再包含这项过去成本。

还可以减去一个只依赖当前决策前可用信息的基线：

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_j\bigl(G_j-b(h_j)\bigr)
\sum_t\nabla_\theta\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t})\right].
\qquad\text{(18.11)}
```

例如，$`b`$ 可以是在策略更新期间保持固定的价值预测 $`V_\phi(h_j)`$。如果只能使用 $`c_j`$，$`b(c_j)`$ 仍然保持上述期望，因为它在采样 $`u_j`$ 前已经确定。将 $`V_\phi(c_j)`$ 用于 TD 自举则要求更多：上下文必须包含相关 Bellman 关系所需的充分信息。有效的动作无关基线，与价值学习所需的充分状态，是两项不同要求。

基线使用哪些训练数据也很重要。为了使抵消论证严格成立，可以在采集回合前冻结基线参数，或使用独立数据拟合基线。若用同一个采样回报拟合基线，即使其输入只有 $`h_j`$，基线值也可能在统计上依赖该动作。在单步状态下，若恰好拟合唯一观测到的回报，就会得到 $`b(h_1)=R`$，每次运行的样本优势都为零，而真实奖励梯度可能非零。对拟合值施加停止梯度，并不能消除这种统计依赖。一种有效顺序是先冻结基线，再采样并更新策略，最后拟合供后续数据使用的基线。

---

**进一步讨论：折扣与动作持续时间**

如果目标改为 $`J=\mathbb E[\sum_j\gamma^{j-1}r_j]`$，其梯度为

```math
\nabla_\theta J=\mathbb E\left[
\sum_j\gamma^{j-1}G_j^\gamma
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right],
\qquad G_j^\gamma=\sum_{k=j}^{M}\gamma^{k-j}r_k.
```

外侧的 $`\gamma^{j-1}`$ 属于这个从初始状态定义的折扣目标，不能无说明地省略。

每次模型调用折扣一次、每个 token 折扣一次、每单位实际耗时折扣一次，会定义三个不同的目标。如果宏动作持续 $`n_j`$ 个底层时间步，半 Markov 表述对下一次决策使用 $`\gamma^{n_j}`$ 的折扣。动作期间累积的奖励必须采用相同时间尺度。[7] 例如，底层奖励 $`r_{j,0},\ldots,r_{j,n_j-1}`$ 在加上后续价值之前，贡献 $`\sum_{\ell=0}^{n_j-1}\gamma^\ell r_{j,\ell}`$。将损失除以 token 数是一种单独的加权规则，并不会自动实现这种时间折扣。

---

<a id="chapter-18--185-完整算例查询何时值得进行"></a>

## 18.5 完整算例：查询何时值得进行？

回到存在一个隐藏封闭格子的导航任务，用两个可训练概率表示模型：

- 第一次调用时，以概率 $`p=\sigma(\alpha)`$ 选择查询。
- 查询后，以概率 $`q=\sigma(\xi)`$ 正确使用工具结果。

不查询时，模型以相同概率选择 $`y_A`$ 或 $`y_B`$；本例固定这一条件选择。设查询成本 $`c=0.1`$。成功路线获得奖励一，失败路线获得奖励零。选择查询后的期望净奖励为 $`q-c`$，立即回答的期望奖励为 $`1/2`$。

<a id="chapter-18--1851-直接计算目标及其导数"></a>

### 18.5.1 直接计算目标及其导数

目标为

```math
J(p,q)=p(q-c)+(1-p)\frac12.
\qquad\text{(18.12)}
```

当 $`p=0.4`$、$`q=0.8`$ 时，

```math
J=0.4(0.8-0.1)+0.6(0.5)=0.58.
```

由于 $`\partial p/\partial\alpha=p(1-p)`$，

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(q-c-\frac12\right)
=0.4(0.6)(0.2)=0.048.
\qquad\text{(18.13)}
```

同理，

```math
\frac{\partial J}{\partial\xi}=p\,q(1-q)
=0.4(0.8)(0.2)=0.064.
\qquad\text{(18.14)}
```

第一个导数训练查询决策，第二个导数训练对返回信息的使用。提高 $`q`$ 会使查询更有价值，因此这两项能力应联合学习。如果 $`q\lt0.6`$，查询当前的净价值低于立即回答，对 $`\alpha`$ 的导数便成为负数。

<a id="chapter-18--1852-从轨迹梯度得到相同结果"></a>

### 18.5.2 从轨迹梯度得到相同结果

对封闭位置和直接猜测的结果进行归并后，可得到四类轨迹。

| 轨迹类型 | 概率 | 查询成本 | 终局奖励 | 总奖励 |
|---|---:|---:|---:|---:|
| 查询后回答正确 | $`pq=0.32`$ | $`-0.1`$ | 1 | 0.9 |
| 查询后回答错误 | $`p(1-q)=0.08`$ | $`-0.1`$ | 0 | $`-0.1`$ |
| 立即回答且正确 | $`(1-p)/2=0.30`$ | 0 | 1 | 1 |
| 立即回答且错误 | $`(1-p)/2=0.30`$ | 0 | 0 | 0 |

对 $`\alpha`$，查询的对数概率导数为 $`1-p=0.6`$，立即回答的对数概率导数为 $`-p=-0.4`$。由式（18.7）得到

```math
\begin{aligned}
\frac{\partial J}{\partial\alpha}
&=0.32(0.9)(0.6)+0.08(-0.1)(0.6)+0.30(1)(-0.4)\\
&=0.1728-0.0048-0.12=0.048.
\end{aligned}
```

这与直接求导一致。

对 $`\xi`$，查询后正确回答的得分函数为 $`1-q=0.2`$，错误回答的得分函数为 $`-q=-0.8`$。第二轮回报仅包含终局奖励，因此

```math
\frac{\partial J}{\partial\xi}
=0.32(1)(0.2)+0.08(0)(-0.8)=0.064.
```

使用总奖励会得到相同的期望：

```math
0.32(0.9)(0.2)+0.08(-0.1)(-0.8)=0.064.
```

这一相等关系来自式（18.9）。查询成本在第二轮动作之前已经确定，其得分函数贡献的期望为零。不过，将它纳入估计仍可能改变有限样本估计的方差。

<a id="chapter-18--1853-价值函数如何区分各阶段"></a>

### 18.5.3 价值函数如何区分各阶段

第一次决策前，$`V(h_1)=0.58`$。查询动作的价值为 $`Q(h_1,\text{query})=0.7`$，立即回答的价值为 $`Q(h_1,\text{direct})=0.5`$。它们的优势为

```math
A(h_1,\text{query})=0.12,\qquad
A(h_1,\text{direct})=-0.08.
```

收到结果后，$`V(h_2)=0.8`$。正确和错误回答动作的优势分别为 $`0.2`$ 和 $`-0.8`$。两个阶段需要不同的基线，因为剩余不确定性和可获得的未来奖励都已改变。

给每个生成 token 附上同一个总分，仍可构造轨迹 REINFORCE 估计器，但会放弃利用这些条件信息降低方差的机会。

<a id="chapter-18--186-从轨迹回报到轮级优势"></a>

## 18.6 从轨迹回报到轮级优势

式（18.11）的最简单实现，为一轮内所有输出 token 分配相同的轮级优势。这正确表达了完整轮次动作的得分函数梯度。还可以引入价值函数，使用轮级 TD 或 GAE，获得结构更细致的估计。

第 $`j`$ 轮真正终止回合时，令 $`d_j=1`$。以下递推每轮折扣一次。若目标按底层时间定义，则使用第 18.4 节说明的持续时间折扣 $`\gamma^{n_j}`$，以及轮内累积的折扣奖励。轮级 TD 残差为

```math
\delta_j=r_j+\gamma(1-d_j)V_\phi(h_{j+1})-V_\phi(h_j).
\qquad\text{(18.15)}
```

GAE 从后向前计算：

```math
\widehat A_j=\delta_j+\gamma\lambda(1-d_j)\widehat A_{j+1}.
\qquad\text{(18.16)}
```

参数 $`\lambda`$ 控制较长回报相对于较短自举估计的使用程度。基于充分历史表示的准确价值预测可以降低方差。价值误差和信息丢失会引入相应的估计误差；第 13 章讨论的条件仍然适用。

将这些优势传给 PPO 时，必须明确动作粒度。完整轮次的比率为

```math
\rho_j^{\mathrm{turn}}
=\frac{\pi_\theta(u_j\mid c_j)}{\pi_{\mathrm{old}}(u_j\mid c_j)}
=\prod_t\rho_{j,t}.
\qquad\text{(18.17)}
```

分别裁剪每个 $`\rho_{j,t}`$ 与裁剪式（18.17），会得到不同的代理目标。共用轮级优势不会使两者相等。token 级裁剪通常便于处理长输出。完整轮次比率对应宏动作的概率，但含有可能波动较大的长乘积。所选粒度属于算法定义的一部分。

<a id="chapter-18--187-算法多轮-reinforce-基线"></a>

## 18.7 算法：多轮 REINFORCE 基线

我们先给出一个容易核验梯度的算法。它使用新鲜的同策略（on-policy）样本、有限回合和固定奖励。理解这个基线之后，可以再加入 PPO 裁剪、KL 正则化和异步采样。

~~~text
算法 18.1：带轮级 reward-to-go 的多轮 REINFORCE

输入：策略 πθ；可选基线 bφ；任务分布 D；任务轮数预算 M。
目标：最大化期望任务奖励减去指定的工具成本。
约定：耗尽 M 轮即终止这项有限预算任务；
      环境给出其预先规定的预算耗尽奖励。

1. 冻结采样快照 πold ← πθ，以及由此前数据得到的基线参数。
2. 对每个采样任务 x：
   a. 重置环境，记录版本和随机种子。
   b. 构造初始历史 h1。
   c. 对 j = 1, ..., M：
      - 记录实际上下文 cj，包括工具描述和模板。
      - 从 πold 采样完整动作 uj，保存动作 token 的对数概率。
      - 执行 uj，记录观测 oj+1、奖励 rj、工具状态和结束原因。
      - 将动作、观测和已观测奖励追加到历史。
      - 如果回合按任务定义终止，则停止。
   d. 从后向前计算 Gj = rj + Gj+1，终止后的未来奖励为零。
   e. 保持基线固定，令 Aj = stop_gradient(Gj - bφ(hj))。
3. 在 θ 仍等于采样快照时，计算
      g = 对回合取平均 [Σj Aj Σt ∇θ log πθ(aj,t | cj, aj,<t)]。
4. 执行一次梯度上升：θ ← θ + ηg。
5. 如果使用基线，以停止梯度的回报目标 Gj 更新 φ。
6. 使用更新后的策略采集新回合，重复以上步骤。
~~~

第 2d 步中的零后续回报来自上述任务结束约定。如果 $`M`$ 只是采集窗口，而任务仍可继续，就应先恢复轨迹以取得完整回报，或明确改用第 18.6 节的自举估计器。在这个边界直接补零，会训练不同的目标。

第 4 步之后，旧轨迹对当前参数而言已不再严格同策略。重复使用它们执行多次优化，需要显式定义代理目标或修正方法，例如 PPO。精确同策略梯度的结论适用于采样快照处。

算法在回合之间取平均，在回合内部求和。将每个回合除以其 token 数，会改变长短回合的贡献。第 16、19 章分别讨论长度加权与分布偏移。

<a id="chapter-18--188-会改变学习问题的实现选择"></a>

## 18.8 会改变学习问题的实现选择

<a id="chapter-18--1881-成功调用与任务成功对应不同奖励"></a>

### 18.8.1 成功调用与任务成功对应不同奖励

HTTP 成功状态、有效 JSON 或可执行代码，可以作为观测或辅助指标，但单独一项都不能保证任务完成。奖励每次有效调用，可能鼓励重复调用。导航例子通过信息价值与成本共同评估查询。

一种可能的目标为

```math
R(\tau)=R_{\mathrm{task}}(\tau)
-\kappa_{\mathrm{call}}N_{\mathrm{call}}
-\kappa_{\mathrm{time}}C_{\mathrm{time}}.
```

这些系数会改变最优策略，应反映实际任务要求。增加成本惩罚，是对目标的实质选择。

<a id="chapter-18--1882-终止超时与采集边界"></a>

### 18.8.2 终止、超时与采集边界

真正终止的状态具有零后续价值。轨迹片段可能在环境仍可继续时结束；此时需要适当自举或接续片段。如果最大工具调用次数属于任务规则，它可以定义预算耗尽终止。采样器暂时中断不必意味着任务失败。

同样，服务暂时不可用与模型选择无效参数是不同情况。记录原始错误和结束类别，有助于区分模型决策与外部服务可用性。

<a id="chapter-18--1883-上下文管理可能属于策略"></a>

### 18.8.3 上下文管理可能属于策略

如果 $`C(h_j)`$ 是固定截断规则，本章将其视为接口的一部分。冻结模型生成的摘要可以纳入固定随机环境。

如果同一组可训练参数 $`\theta`$ 同时生成摘要和动作，摘要概率也依赖 $`\theta`$。省略摘要的得分函数项，就只优化了决策序列的一部分。这可以是一种有意设计的模块训练方案，但不等于完整的联合策略梯度。

这一选择出现在实际采用的训练方案中：MiniMax M2.5 将上下文管理纳入 RL 交互循环。[9] 在导航任务中，学得的 `SUMMARIZE` 动作应保留哪个格子封闭。它最终获得的奖励可能取决于保留的信息能否支持正确路线。如果摘要器冻结，其输出则是固定接口产生的观测；动作掩码必须反映这一训练问题的变化。

<a id="chapter-18--1884-多个角色与共享参数"></a>

### 18.8.4 多个角色与共享参数

一个模型承担规划者、执行者和检查者时，可以在上下文中加入角色标识，其全部可训练决策都贡献得分函数项。如果只优化执行者，其他角色应保持固定，或显式建模它们在采集与更新之间的变化。

多个模型同时训练时，各模型面对的其他策略都可能变化。把这些策略视为不变环境，会遗漏这种非平稳性。具体方法需要联合目标和更新安排。Kimi K2.5 的 PARL 采用更限定的设置：冻结子智能体，只训练编排器。[8] 第 18.9 节说明这一选择为什么会改变梯度。

<details>
<summary>进一步讨论：基线的分组单位应该是什么？</summary>

如果针对同一初始任务独立采样 $`K`$ 条完整轨迹，可以用其他轨迹的回报构造留一法基线。给定该任务和冻结策略，这些回报与当前轨迹采样的动作独立，因此适用第 15 章的 RLOO 分析。

一条轨迹内的不同轮次通常相互依赖。后续奖励可能是先前动作的结果。直接将这些奖励用作较早动作的基线，可能使基线依赖该动作，从而使零期望论证失效。

相同的任务名称也不意味着相同的决策状态。成功检索后的回答阶段，比查询阶段具有更少的不确定性。可以使用任务级基线，但它会丢弃条件信息。不能自动将组内归一化解释为精确的状态价值估计。

</details>

<a id="chapter-18--189-从可解环境到可训练智能体"></a>

## 18.9 从可解环境到可训练智能体

<a id="chapter-18--1891-构造任务反馈和课程"></a>

### 18.9.1 构造任务、反馈和课程

式（18.6）的目标预设我们能够采样任务、重置环境、执行动作并获取奖励。这些要求通常决定智能体 RL 是否可行。Kimi K2 同时描述了合成工具轨迹与真实执行环境；MiniMax M2.1 描述了可执行的软件任务，以及由评分准则指导的应用开发验证。[3, 10] 这些方法以不同方式提供训练经验，但模拟器或评判器仍可能出错。

对于导航环境，可以把任务定义为

```math
x=(\text{grid},\text{obstacle distribution},\text{tool reliability},\text{budget}).
```

假设训练初期 $`q=0.4`$，查询成本为 $`0.1`$。此时式（18.13）倾向于立即回答：当前策略尚不能有效利用观测，无法抵偿查询成本。成功的查询轨迹仍可通过式（18.14）提高 $`q`$，但联动更新可能同时降低查询概率 $`p`$。课程可以先提供可靠的工具观测和简单地图，或给出将观测与适当动作关联起来的 SFT 示范。随着这种条件决策能力提高，同样的奖励就能使查询变得有利。只包含失败的批次，无法为按组中心化的估计器提供成功与失败之间的对比。

用 $`D_k`$ 表示第 $`k`$ 个训练阶段的任务分布，此时学习目标为

```math
J_k(\theta)=\mathbb E_{x\sim D_k,\,\tau\sim p_\theta(\cdot\mid x)}[R_x(\tau)].
```

改变 $`D_k`$ 就会改变训练目标。判断课程是否有效时，应保留固定的留出任务分布。调整难度前，先诊断失败原因：

| 观测到的失败 | 需要调查的内容 |
|---|---|
| 没有任何轨迹到达终点 | 任务是否可达、探索、有效示范或预算 |
| 观测正确，路线错误 | 条件决策能力或上下文保留情况 |
| 工具参数无效 | 动作表示和可执行约束 |
| 重复调用工具却没有进展 | 奖励漏洞，或给中间动作分配了过多奖励 |
| 工具不可用 | 环境可靠性及基础设施错误的处理方式 |

这些诊断针对概率模型与反馈，无需为每种失败另设一个有名称的优化器。纯粹的内部修订也可以构成多轮任务：即使没有工具，第一次回答仍可成为下一次尝试的上下文。把第二次尝试称为环境交互，并不能证明它收到了新的外部信息，也不能证明它的自我评价可靠。

<a id="chapter-18--1892-代表性方向学习并行委派"></a>

### 18.9.2 代表性方向：学习并行委派

Kimi K2.5 的 PARL 提供了学习委派的实际模型训练实例。它冻结工作智能体、训练编排器，并逐步退去委派和完成子任务的辅助奖励，使任务结果最终居于核心。[8] 这是一个代表性方向，其采用范围比普通单智能体结果奖励 RL 更窄。

为说明数学上的影响，扩展导航任务：作答之前，编排器可以请求两次独立的地图检查。令 $`u_j`$ 为编排动作，$`v_j`$ 为从固定工作智能体策略 $`q`$ 采样的回答：

```math
p_\theta(\tau)
=p_0\prod_j\pi_\theta(u_j\mid h_j)\,
q(v_j\mid h_j,u_j)\,P(o_{j+1}\mid h_j,u_j,v_j).
```

求导只产生来自 $`\pi_\theta`$ 的得分函数项。工作智能体的回答构成后续决策的条件，但不提供工作智能体策略的梯度。如果联合训练工作智能体，它们的概率因子也依赖可训练参数，梯度必须随之改变。

再假设两次检查分别耗时四和六个时间单位，编排耗时一个时间单位。顺序执行耗时 $`1+4+6=11`$；如果资源允许两次检查同时运行，并行执行耗时 $`1+\max(4,6)=7`$。启动十个不必要的工作智能体，可能增加总工作量，却无法改善完成时间或答案。因此，有用的目标应区分成功、实际耗时和总资源使用量：

```math
R=R_{\mathrm{task}}-\lambda_{\mathrm{time}}C_{\mathrm{elapsed}}
-\lambda_{\mathrm{work}}C_{\mathrm{total}}.
```

该式是本章的教学目标，不是对 PARL 完整实现的重构。它说明了关键路径约束与工作量预算的区别。早期辅助奖励可能帮助探索委派，也可能奖励空洞或重复的子任务。在辅助激励降低后，必须用独立的任务成功指标检验其作用。

这些实际案例说明了环境设计、可观测上下文和信用分配的重要性。第 16 章讨论更新目标，第 19 章讨论轨迹采集，第 20 章讨论已训练能力的蒸馏。这些接口都不要求假定所有智能体模型采用同一种算法。

<a id="chapter-18--1810-问答"></a>

## 18.10 问答

**问：最终的成功奖励能训练较早的工具调用吗？**

可以。式（18.7）包含每次模型调用的对数概率梯度。主要困难在于回报方差、发现成功轨迹，以及长时程信用分配。

**问：工具结果文本应参与反向传播吗？**

外部工具结果没有对应的动作生成损失。不过，后续动作会读取这些文本，其损失会训练模型处理这些文本的方式。

**问：将历史拼接成一个长字符串，就能得到正确的 MDP 吗？**

完整历史可以保留所有可用决策信息。截断、摘要和状态重置需要分别检查。表示采用字符串形式，本身不提供 Markov 性保证。

**问：每次模型调用都需要单独的价值模型吗？**

不需要。共享价值模型可以以历史、角色和阶段为条件。关键在于它的输入是否支持预测未来回报。

<a id="chapter-18--1811-习题与解答"></a>

## 18.11 习题与解答

**习题 18.1：查询成本的阈值。** 在第 18.5 节中，令 $`q=0.75`$。查询成本满足什么条件时，提高查询概率能改善目标？

**解答。** 查询的价值为 $`0.75-c`$，立即回答的价值为 $`0.5`$。当 $`c\lt0.25`$ 时，提高查询概率有益；在 $`c=0.25`$ 时两者价值相同。阈值取决于当前使用结果的能力 $`q`$。

**习题 18.2：重新计算梯度。** 令 $`p=0.5`$、$`q=0.9`$、$`c=0.2`$。求 $`J`$、$`\partial J/\partial\alpha`$ 和 $`\partial J/\partial\xi`$。

**解答。** $`J=0.5(0.9-0.2)+0.5(0.5)=0.6`$，$`\partial J/\partial\alpha=0.5(0.5)(0.9-0.2-0.5)=0.05`$，$`\partial J/\partial\xi=0.5(0.9)(0.1)=0.045`$。

**习题 18.3：错误的损失掩码。** 一次查询返回 20 个 token，模型最终回答包含三个 token。如果将返回文本计入策略对数概率，错误源于长度加权还是概率分解？

**解答。** 首要错误是把环境概率项换成了策略概率项。即使没有长度归一化，目标也已经错误。长度加权还可能进一步放大工具结果的贡献。

**习题 18.4：摘要丢失信息。** 两条历史报告相反的封闭位置，却具有相同摘要。只接收该摘要的策略，能对两条历史都选择正确路线吗？

**解答。** 如果没有其他可区分信息，两种情况的条件输入相同，策略无法选择不同的确定性路线。它必须保留封闭位置、再次查询，或使用其他记忆机制。仅更换优化器无法恢复可观测性。

**习题 18.5：为什么可以去掉过去奖励？** 设 $`C_j=\sum_{k\lt j}r_k`$。证明 $`\mathbb E[C_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)]=0`$，并解释为什么 $`C_j`$ 可以是随机变量。

**解答。** 先以决策前历史为条件。给定 $`h_j`$，$`C_j`$ 已确定，因此内层期望为 $`C_j\nabla_\theta\sum_u\pi_\theta(u\mid c_j)=0`$。再取外层期望即可证明。证明要求对动作前信息可测，并不要求每个回合的成本数值相同。

<a id="chapter-18--参考文献"></a>

## 参考文献

导航任务、数值例子、展开推导和习题均为原创教学构造。实际采用的训练案例以官方模型报告为依据，研究实现另行标明。资料及指定版本核查截至 2026-12-14。

1. Bowen Jin 等。**Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** arXiv:2503.09516v4，2025 年 7 月 21 日。第 3.1 节和附录 A 支持多轮建模与检索 token 掩码。[论文](https://arxiv.org/html/2503.09516v4)；[作者实现](https://github.com/PeterGriffinJin/Search-R1)。
2. Xufang Luo 等。**Agent Lightning: Train ANY AI Agents with Reinforcement Learning.** arXiv:2508.03680v1，2025 年 8 月 5 日。第 3.1—3.3 节讨论执行状态、模型观测、完整轮次动作和信用分配。[论文](https://arxiv.org/html/2508.03680v1)；[官方实现](https://github.com/microsoft/agent-lightning)。
3. Kimi Team。**Kimi K2: Open Agentic Intelligence.** arXiv:2507.20534v1，2025 年 7 月 28 日。第 3.1—3.2 节描述智能体数据合成、执行环境和奖励设计。[官方技术报告](https://arxiv.org/html/2507.20534v1)。
4. MiniMax。**MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1，2025 年 6 月 16 日。第 4 节讨论基于执行的软件工程奖励与模型反馈。[官方技术报告](https://arxiv.org/html/2506.13585v1)。
5. Shiyu Zhao。**Mathematical Foundations of Reinforcement Learning.** Springer，2025 年。第 1、9、10 章提供 MDP、策略梯度、基线与 actor-critic 基础。[原书仓库](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)。
6. Leslie Pack Kaelbling、Michael L. Littman、Anthony R. Cassandra。**Planning and Acting in Partially Observable Stochastic Domains.** *Artificial Intelligence* 101(1–2):99–134，1998 年。讨论状态与观测的区别，以及信念状态的构造。[作者托管的已发表论文](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf)。
7. Richard S. Sutton、Doina Precup、Satinder Singh。**Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence* 112(1–2):181–211，1999 年。讨论时间抽象与依赖持续时间的后续折扣。[论文](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf)。
8. Kimi Team。**Kimi K2.5: Visual Agentic Intelligence.** arXiv:2602.02276v1，2026 年 2 月 2 日。第 3 节明确可训练编排器、冻结工作智能体、分阶段奖励和关键步骤预算；第 4.4.2 节描述策略优化。[官方技术报告](https://arxiv.org/html/2602.02276v1)。
9. MiniMax。**Forge: Scalable Agent RL Framework and Algorithm.** 官方工程文章，2026 年 2 月 13 日。第 2.2、4 节讨论 RL 循环中的上下文管理与奖励设计。[文章](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)。
10. MiniMax。**MiniMax M2.1: Post-Training Experience and Insights for Agent Models.** 官方工程文章，2026 年 1 月 22 日。Agentic Data Synthesis 部分描述可执行任务及基于智能体的验证。[文章](https://www.minimax.io/news/post-training-experience-and-insights-for-agent-models)。
11. MiniMax。**Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** 官方工程文章，2026 年 12 月 4 日。AFlow / Inference Gateway Integration 部分区分可训练策略轮次与辅助调用。[文章](https://www.minimax.io/blog/forge-v2)。

---

[上一章：可验证奖励、过程反馈与探索](#chapter-17) · [目录](#contents) · [下一章：行为策略、异步采样与训练系统](#chapter-19)

---

<a id="chapter-19"></a>

<a id="chapter-19--第-19-章-行为策略异步采样与训练系统"></a>

# 第 19 章 行为策略、异步采样与训练系统

> 本章扩展原书第 10.3 节，以及本补充教材第 13、16、18 章。我们从重要性采样出发，研究模型版本、解码规则、长序列和异步执行如何改变训练分布，并将这些问题与 Kimi、MiniMax 使用的部分轨迹及智能体训练系统联系起来。经典的 V-trace 推导作为选读。读者应学会区分精确的概率恒等式与出于稳定性考虑的近似，并识别训练系统必须保留的信息。

<a id="chapter-19--191-动机数据到达之前模型已经改变"></a>

## 19.1 动机：数据到达之前，模型已经改变

假设采样器使用参数版本 100 开始生成一段长回答。在回答完成前，学习器已经更新到版本 104。动作究竟由哪个策略生成？更新比率的分母应使用哪个概率？如果生成还采用温度或 top $`p`$ 采样，版本 100 的原始 softmax 是否就是实际采样分布？

这些问题会影响梯度。并行生成可以提高硬件利用率，同时也可能增加数据等待时间或策略滞后。Kimi K3 描述了通过部分轨迹使交互跨越策略迭代的做法；MiniMax M4 描述了半异步轨迹采样调度。[6, 8] 两者共同面对延迟经验的使用问题，但其公开的更新方法未必相同。IMPALA 和 PipelineRL 分别提供了经典方法与研究系统的有用对照。[1, 2]

先暂时搁置硬件细节。在固定任务和环境下，数学问题是：如何用 $`\mu`$ 生成的样本估计另一个策略 $`\pi_\theta`$ 的目标？

<a id="chapter-19--192-四种作用不同的策略"></a>

## 19.2 四种作用不同的策略

| 符号 | 作用 | 何时变化 |
|---|---|---|
| $`\pi_\theta`$ | 当前待优化策略 | 每次参数更新时 |
| $`\pi_{\mathrm{old}}`$ | 定义一轮代理优化的冻结旧策略快照 | 选择下一个快照时 |
| $`\pi_{\mathrm{ref}}`$ | KL 正则化或偏好建模的参考策略 | 通常固定；任何更新规则都必须明确规定 |
| $`\mu`$ | 实际生成某个记录样本的分布 | 随采样器权重、解码或执行状态变化 |

同步训练中，如果温度为一、没有截断解码，而且推理与训练实现一致，采集可以满足 $`\mu=\pi_{\mathrm{old}}`$。这个等式依赖上述条件。

参考策略定义偏离某个指定模型的正则化成本，通常并不生成当前样本。将它用作重要性采样的分母，会混淆两个不同角色。

<a id="chapter-19--1921-温度改变行为分布"></a>

### 19.2.1 温度改变行为分布

设 $`\pi_{\mathrm{old}}(a\mid s)`$ 为原始模型分布。如果解码只修改温度 $`\tau_{\mathrm{temp}}>0`$，行为分布为

```math
\mu(a\mid s)=
\frac{\pi_{\mathrm{old}}(a\mid s)^{1/\tau_{\mathrm{temp}}}}
{\sum_b\pi_{\mathrm{old}}(b\mid s)^{1/\tau_{\mathrm{temp}}}}.
\qquad\text{(19.1)}
```

采用 $`\tau_{\mathrm{temp}}`$，是为了避免将温度与回答长度 $`T`$ 混淆。

例如，从二动作分布 $`(0.8,0.2)`$ 出发，将温度设为二。开平方并归一化后，得到 $`\mu=(2/3,1/3)`$。如果第二个动作获得奖励一，第一个获得零，采样奖励均值估计的是 $`1/3`$，而原始模型的期望奖励是 $`0.2`$。

因此，即使参数尚未更新且 $`\pi_\theta=\pi_{\mathrm{old}}`$，行为比率也未必等于一。必须先确定目标策略是原始 softmax，还是经过温度变换的分布。

<a id="chapter-19--1922-截断解码还会改变支持集"></a>

### 19.2.2 截断解码还会改变支持集

Top $`k`$ 和核采样（nucleus sampling，也称 top $`p`$）保留候选 token 的一个子集，并在该子集内重新归一化。[3] 将状态 $`s`$ 下的保留集合记为 $`\mathcal A_s`$，则

```math
\mu(a\mid s)=
\frac{\widetilde\pi(a\mid s)\mathbf1\{a\in\mathcal A_s\}}
{\sum_{b\in\mathcal A_s}\widetilde\pi(b\mid s)},
\qquad\text{(19.2)}
```

其中 $`\widetilde\pi`$ 可以已经包含温度变换。被排除动作的概率为零。这些零概率决定了重要性采样恒等式是否仍能使用。

<a id="chapter-19--193-从单动作重要性采样到轨迹"></a>

## 19.3 从单动作重要性采样到轨迹

<a id="chapter-19--1931-恒等式及其支持条件"></a>

### 19.3.1 恒等式及其支持条件

给定固定状态 $`s`$，假设凡是满足 $`\pi(a\mid s)>0`$ 的动作，都有 $`\mu(a\mid s)>0`$，则

```math
\begin{aligned}
\mathbb E_{a\sim\pi}[f(a)]
&=\sum_a\pi(a\mid s)f(a)\\
&=\sum_a\mu(a\mid s)\frac{\pi(a\mid s)}{\mu(a\mid s)}f(a)\\
&=\mathbb E_{a\sim\mu}\left[
\frac{\pi(a\mid s)}{\mu(a\mid s)}f(a)\right].
\end{aligned}
\qquad\text{(19.3)}
```

这个推导对同一个求和式乘除 $`\mu`$，无需对奖励形式作特殊要求，但支持条件必不可少。

温度例子中的比率为 $`(1.2,0.6)`$，因此

```math
\mathbb E_\mu[\text{ratio}\times R]
=\frac23(1.2)(0)+\frac13(0.6)(1)=0.2,
```

恢复了目标期望。

现在考虑目标分布 $`(0.6,0.3,0.1)`$，只有第三个动作获得奖励一。如果行为策略只保留前两个动作，每个采样奖励都为零。目标期望为 $`0.1`$，但这些样本和比率无法恢复被排除动作的贡献。显式评估该动作或引入奖励模型，会增加其他信息来源，无法仅凭原始样本修复式（19.3）。

<a id="chapter-19--1932-环境概率何时抵消"></a>

### 19.3.2 环境概率何时抵消

考虑包含 $`T`$ 次决策的完整轨迹。一次决策可以是一个 token，也可以是第 18 章中的完整轮次，前提是粒度一致。假设目标过程和行为过程具有相同的初始任务分布、环境转移和固定奖励规则，其轨迹概率比为

```math
w(\tau)=\frac{p_\theta(\tau)}{p_\mu(\tau)}
=\prod_{t=1}^{T}
\frac{\pi_\theta(a_t\mid s_t)}{\mu_t(a_t\mid s_t)}.
\qquad\text{(19.4)}
```

行为策略可以随时间变化。这里的 $`\mu_t`$ 表示实际生成该动作的条件分布，包括所有相关历史或采样器状态。因为环境相同，外部工具观测的概率相互抵消。比较还必须使用相同的任务时域和结束约定。改变任务预算，或只保留在采集截止前完成的轨迹，会改变所记录结果的分布；通常无法只用动作比率表示这种变化。

旧工具版本、不同的初始任务分布或不同的选择规则，都可能引入额外差异。如果工具更新改变了查询结果，式（19.4）中省略的环境比率就不再为一。单独使用动作概率比，通常无法修正这种变化。

<a id="chapter-19--1933-精确的目标与梯度"></a>

### 19.3.3 精确的目标与梯度

在奖励固定、时域有限且支持条件成立时，

```math
J(\theta)=\mathbb E_{\tau\sim\mu}[w(\tau)R(\tau)],
\qquad\text{(19.5)}
```

并且

```math
\nabla_\theta J=
\mathbb E_{\tau\sim\mu}\left[
 w(\tau)R(\tau)\sum_{t=1}^{T}
 \nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\qquad\text{(19.6)}
```

本次更新期间，行为分布保持固定。每条旧轨迹都按其在新策略下的概率与采集时概率之比加权。

实现时可以直接对式（19.5）的样本形式求导，也可以构造局部损失

```math
L_{\mathrm{local}}=-\mathrm{sg}[wR]
\sum_t\log\pi_\theta(a_t\mid s_t).
\qquad\text{(19.7)}
```

它的负梯度为

```math
-\nabla_\theta L_{\mathrm{local}}
=wR\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t),
```

即式（19.6）的样本估计器。因此，最小化局部损失会沿估计的奖励目标上升。在这种构造中，必须对 $`wR`$ 停止梯度。如果同时对 $`w`$ 和额外的对数概率因子求导，会产生额外项，得到不同的估计器。

<a id="chapter-19--194-为什么长序列难以使用精确轨迹权重"></a>

## 19.4 为什么长序列难以使用精确轨迹权重

式（19.4）将许多比率相乘。微小偏差可以累积：$`1.02^{100}\approx7.24`$，而 $`0.98^{100}\approx0.133`$。这些固定数值只用于说明。实际比率之间存在相关性，因此这个例子本身不能建立普遍的方差公式。

为保持数值稳定，通常先累加

```math
\log w=\sum_t\left[
\log\pi_\theta(a_t\mid s_t)-\log\mu_t(a_t\mid s_t)\right].
\qquad\text{(19.8)}
```

在对数空间计算有助于避免溢出，但不会消除统计方差。

设行为概率 $`\mu=(0.8,0.2)`$、目标概率 $`\pi=(0.4,0.6)`$、奖励 $`(0,1)`$。未经修正的奖励均值，其期望为 $`0.2`$。精确比率 $`(0.5,3)`$ 恢复了 $`0.6`$，但一个相对罕见的样本获得了权重三。

将权重上限裁剪为一后，期望变成

```math
0.8(0.5)(0)+0.2(1)(1)=0.2.
\qquad\text{(19.9)}
```

裁剪降低了大权重的影响，也破坏了无偏恒等式。本例产生的偏差很大。一般而言，偏差取决于奖励与比率的联合分布。

---

**进一步讨论：自归一化重要性采样**

自归一化估计器为

```math
\widehat J_{\mathrm{SN}}=\frac{\sum_iw_iR_i}{\sum_iw_i}.
```

分母为正时，归一化权重的和为一。由于分子和分母都是随机变量，它在有限样本下通常有偏。在适当的可积性、支持和采样条件下，它对目标期望是一致的。如果先裁剪权重，极限分布通常会变成裁剪后重新归一化的分布。

这也不同于 DPO 等离线偏好损失。离线偏好方法直接在固定数据分布上定义目标，无需声称其训练样本来自当前模型的同策略采样。

---

<a id="chapter-19--195-局部比率ppo-裁剪与轨迹修正"></a>

## 19.5 局部比率、PPO 裁剪与轨迹修正

在固定状态下，式（19.3）精确修正条件动作分布。序贯问题中的状态或文本前缀，本身也由较早的动作产生。

考虑

```math
\mathbb E_{s\sim d_\mu,\,a\sim\mu}\left[
\frac{\pi_\theta(a\mid s)}{\mu(a\mid s)}
A_{\mathrm{old}}(s,a)\right].
\qquad\text{(19.10)}
```

比率将 $`a\mid s`$ 的分布从 $`\mu`$ 改为 $`\pi_\theta`$。外层状态分布仍然是 $`d_\mu`$，没有变成 $`d_{\pi_\theta}`$。PPO 使用冻结快照数据和局部代理目标，并通过裁剪修改更新激励。[4] 在适当的同策略基点，代理目标可以与原目标具有所需的一阶关系。这并不意味着，在任意远离基点的参数处，它仍是完整、无偏的轨迹修正。

**两步例子。** 第一步，行为策略以 $`(0.9,0.1)`$ 的概率选择左、右前缀，目标策略则使用 $`(0.1,0.9)`$。第二步，两种策略都只有一个可能动作。左分支奖励为零，右分支奖励为一。第二步的每个局部比率都是一，因此仅用这个比率加权奖励，期望仍为 $`0.1`$。目标期望为 $`0.9`$。完整权重还包含第一步比率 $`(1/9,9)`$，从而恢复

```math
0.9(1/9)(0)+0.1(9)(1)=0.9.
```

缺失的修正对应到达第二步前缀的概率。

| 操作 | 数学对象 | 主要影响 |
|---|---|---|
| 轨迹重要性采样 | 完整轨迹中各概率比的乘积 | 在支持条件下精确改变分布；可能具有高方差 |
| PPO 裁剪 | 局部代理目标中的动作比率和优势 | 移除部分沿有利方向继续改变的激励；引入近似 |
| V-trace | 由截断比率加权的多步 TD 目标 | 离策略价值估计；不同截断参数对固定点与迹具有不同作用 |

表达式中出现 $`\pi/\mu`$ 和最小值运算，还不足以判断算法。需要知道权重作用于回报、优势、TD 残差，还是优化目标。

<a id="chapter-19--196-经典选读v-trace"></a>

## 19.6 经典选读：V-trace

V-trace 由 IMPALA 提出。[1] 本章用它解释截断如何改变价值固定点，并不据此声称当今旗舰大模型采用了这种优化器。沿实际模型训练路线阅读的读者，可以继续第 19.8 节。本节的选读推导和算例也支持第 21 章的有限策略核验。

---

**推导与算例：截断的多步价值修正**

以下讨论假设状态表示充分。对于部分可观测智能体，充分历史可以承担这一作用。将价值近似记为 $`V_\phi`$。

<a id="chapter-19--1961-从-td-残差开始"></a>

### 19.6.1 从 TD 残差开始

考虑一段以 $`t=1,\ldots,T`$ 为索引的轨迹片段，定义

```math
\gamma_t=\gamma(1-d_t),
```

其中，真实终止时 $`d_t=1`$。有限回合例子可以取 $`\gamma=1`$。经典无限时域收敛结果则要求满足其指定的折扣与覆盖条件。

定义实际行为比率

```math
\varrho_t=\frac{\pi_\theta(a_t\mid s_t)}{\mu_t(a_t\mid s_t)}.
```

采用 $`\varrho_t`$，是为了与 PPO 的快照比率 $`\rho_t=\pi_\theta/\pi_{\mathrm{old}}`$ 区分。选择上限，常用条件为 $`0\lt\bar c\leq1`$ 和 $`\bar c\leq\bar\rho`$，并令

```math
\widetilde\rho_t=\min(\bar\rho,\varrho_t),
\qquad c_t=\min(\bar c,\varrho_t).
\qquad\text{(19.11)}
```

加权 TD 残差为

```math
\delta_t^V=\widetilde\rho_t
\left[r_t+\gamma_tV_\phi(s_{t+1})-V_\phi(s_t)\right].
\qquad\text{(19.12)}
```

因子 $`\widetilde\rho_t`$ 加权当前动作对残差的贡献，迹系数 $`c_t`$ 控制后续残差向较早状态传播的强度。

<a id="chapter-19--1962-多步目标及其递推"></a>

### 19.6.2 多步目标及其递推

对于起始索引 $`s`$，目标为

```math
v_s=V_\phi(s_s)+\sum_{t=s}^{T}
\left(\prod_{i=s}^{t-1}\gamma_ic_i\right)\delta_t^V,
\qquad\text{(19.13)}
```

其中空乘积取一。分离第一个残差，再从剩余项中提出 $`\gamma_sc_s`$：

```math
v_s=V_\phi(s_s)+\delta_s^V
+\gamma_sc_s\left[v_{s+1}-V_\phi(s_{s+1})\right].
\qquad\text{(19.14)}
```

此式从后向前计算。如果片段终点是真实终止，后续价值为零。如果只是采集片段的边界，则用对应的 $`V_\phi`$ 初始化后续价值。这是两种不同的边界条件。

如果行为策略与目标策略一致，且两个上限都至少为一，那么所有比率和迹系数都等于一，表达式退化为普通的多步自举回报。离策略（off-policy）迹通过 $`c_t`$ 传播后续残差，不必给每个目标都乘上一个可能很大的完整轨迹权重。

<a id="chapter-19--1963-哪个策略定义了固定点"></a>

### 19.6.3 哪个策略定义了固定点？

本小节固定目标策略 $`\pi_\theta`$ 与平稳行为策略 $`\mu`$，假设行为支持覆盖目标支持，并采用定理所要求的理想表格与折扣条件。V-trace 的价值固定点对应

```math
\pi_{\bar\rho}(a\mid s)=
\frac{\min\{\bar\rho\mu(a\mid s),\pi_\theta(a\mid s)\}}
{\sum_b\min\{\bar\rho\mu(b\mid s),\pi_\theta(b\mid s)\}}.
\qquad\text{(19.15)}
```

如果不截断 $`\widetilde\rho`$，即令 $`\bar\rho\to\infty`$，这个策略就成为 $`\pi_\theta`$。有限的 $`\bar\rho`$ 通常会改变固定点。在上述理论条件下，系数 $`c_t`$ 会影响传播、收敛行为和方差，但不会进一步改变式（19.15）中的策略。[1]

前面允许每一步使用不同的 $`\mu_t`$。记录的概率仍然支持逐步修正，但不能把一系列变化的行为分布，未经说明地代入针对单一平稳行为策略的定理。式（19.15）描述的是一个固定的数学问题。

该结果也不能证明任意神经网络训练的收敛性。函数逼近、不断变化的目标策略、有限样本，以及不充分的状态信息，都需要额外分析。

<a id="chapter-19--1964-固定点为什么不同于裁剪奖励均值"></a>

### 19.6.4 固定点为什么不同于裁剪奖励均值

再次取 $`\mu=(0.8,0.2)`$、$`\pi=(0.4,0.6)`$、奖励 $`(0,1)`$ 和 $`\bar\rho=1`$。式（19.15）得到未归一化质量 $`(0.4,0.2)`$，因此

```math
\pi_{\bar\rho}=(2/3,1/3).
```

这个单步终止问题的价值固定点因而为 $`1/3`$。

也可以直接求解期望 TD 更新：

```math
0=\mathbb E_\mu[\widetilde\rho(R-V)]=0.2-0.6V.
```

于是 $`V=1/3`$。相比之下，第 19.4 节的裁剪奖励均值为 $`\mathbb E_\mu[\widetilde\rho R]=0.2`$。V-trace 还对减去的价值加权，并求解期望更新的零点。这两个数学对象未必产生相同数值。

<a id="chapter-19--197-v-trace-算例与-actor-更新"></a>

## 19.7 V-trace 算例与 actor 更新

考虑两步轨迹片段，第二步之后真实终止。设 $`\gamma=1`$，并取

```math
V_\phi(s_1)=0.4,\quad V_\phi(s_2)=0.5,\quad V_\phi(s_3)=0,
```

```math
r_1=0,\quad r_2=1,\quad
\varrho_1=2,\quad\varrho_2=0.5,\quad
\bar\rho=\bar c=1.
```

截断比率分别为一和 $`0.5`$。从末尾开始，

```math
\delta_2^V=0.5(1-0.5)=0.25,
\qquad v_2=0.5+0.25=0.75.
```

在第一步，

```math
\delta_1^V=1(0+0.5-0.4)=0.1,
```

```math
v_1=0.4+0.1+1(0.75-0.5)=0.75.
```

这些数值是价值训练目标。相应的 actor 系数为

```math
\widehat A_t^{\mathrm{VT}}=
\widetilde\rho_t^{\mathrm{pg}}
\left[r_t+\gamma_tv_{t+1}-V_\phi(s_t)\right],
\qquad\text{(19.16)}
```

其中策略梯度比率 $`\widetilde\rho_t^{\mathrm{pg}}`$ 可以另设上限。本例将其设为与 $`\widetilde\rho_t`$ 相等，得到

```math
\widehat A_1^{\mathrm{VT}}=0.35,\qquad
\widehat A_2^{\mathrm{VT}}=0.25.
```

actor 使用**下一状态**的修正目标近似动作价值，再减去当前基线。在这个例子中，$`v_t-V_\phi(s_t)`$ 给出相同数值，因为 $`c_t=\widetilde\rho_t=\widetilde\rho_t^{\mathrm{pg}}`$；将这些相等系数代入式（19.14），即可证明两者相等。上限不同时，这种相等关系未必成立。例如，只将 $`\bar c`$ 改为 $`0.5`$，就有 $`v_2=0.75`$、$`v_1=0.625`$，所以 $`v_1-V_\phi(s_1)=0.225`$，而式（19.16）仍给出 $`\widehat A_1^{\mathrm{VT}}=0.35`$。RLax 官方实现明确区分价值误差、自举动作价值估计和策略梯度优势。[5]

回到原来的上限 $`\bar c=\bar\rho=\bar\rho_{\mathrm{pg}}=1`$，这个样本完整、未截断的轨迹权重为 $`2(0.5)=1`$，其加权总奖励为一；V-trace 目标 $`v_1`$ 则为 $`0.75`$。不同估计器无需在每个单独样本上相等。也不应将式（19.16）中的截断 actor 系数宣传为式（19.6）的精确轨迹梯度估计器。

实现这个经典例子时，先计算当前价值与行为比率，再向后计算式（19.14），并用停止梯度的 $`v_t`$ 作为价值目标。actor 的停止梯度系数按式（19.16）计算；它与价值目标误差相等，需要满足刚才讨论的系数条件。片段边界需要自举，真实终止则不需要。这些区别不意味着没有学习型 critic 的系统应额外加入 critic。例如，PipelineRL 报告的配置采用设有权重上限的重要性加权 REINFORCE，而非 V-trace。[2]

---

<a id="chapter-19--198-带部分轨迹的训练循环"></a>

## 19.8 带部分轨迹的训练循环

下面的流程描述长时程 RL 所需的接口。它是教学抽象，不代表不同模型团队使用相同软件或损失。

```mermaid
flowchart TD
    A["任务与策略快照"] --> B["智能体轨迹采样与环境"]
    B --> C["奖励与轨迹队列"]
    C --> D["策略更新"]
    D --> A
    B --> E["暂停的轨迹与沙箱"]
    E --> B
```

每个转移都携带数学信息：

| 接口 | 学习问题所需的信息 |
|---|---|
| 任务 → 轨迹采样 | 初始环境、任务标识、采样策略、解码规则和预算 |
| 轨迹采样 → 队列 | 实际上下文、动作与观测的来源、采样 token 概率、奖励和结束原因 |
| 队列 → 学习器 | 组成员关系、完成与选择规则、行为版本和可接受的滞后 |
| 学习器 → 采样器 | 更新后的参数，以及刷新推理状态与缓存状态的规则 |
| 暂停 → 恢复 | 已执行动作、环境状态，以及可复现的继续执行上下文 |

**部分轨迹（partial rollout）**会暂停尚未完成的交互，以便使用其他已经完成的经验。这不表示任务已经结束或失败。Kimi K3 描述了跨迭代恢复暂停轨迹，并在某个提示的回答组完整后更新的做法。MiniMax M4 将部分轨迹与半异步执行结合。[6, 8] 两种情况下，恢复后的轨迹都可能包含不同策略版本生成的动作。

考虑四个可独立接纳的提示组，其完成时间为 $`(1,1,1,9)`$。每个时间都指该组全部回答完成的时刻。严格同步四个组时，更新前需要等待九个时间单位。经过一个时间单位后，也可以先用前三个完整组更新，同时暂停第四组中尚未完成的成员。恢复后的动作便可使用较新的策略。如果这四个时间描述的是同一个 $`K=4`$ 组中的成员，前三个成员完成就不足以进行完整组更新。如果永久只保留三个快速完成的组，还会额外按完成时间选择数据。策略陈旧与样本选择是两种不同变化。

~~~text
算法 19.1：采集、完成并更新长时程轨迹

输入：明确规定的任务分布、组大小、奖励规则、
      更新目标、陈旧度上限和队列选择规则。

1. 分配任务与轨迹标识，在有记录的策略下采集。
2. 每次模型调用都存储实际输入、可训练动作掩码、
   行为对数概率、解码设置和策略版本。
3. 执行工具，将观测和奖励关联到正确动作。
4. 按调度器安排暂停或恢复未完成轨迹。
   保留环境，不把暂停转成终局失败。
5. 按指定队列规则接纳已完成的样本或组。
   保留任务失败与基础设施故障的区别。
6. 在记录的上下文上重新计算学习器的对数概率；
   按所选目标规定的比率、掩码和分母计算目标。
7. 更新参数，发布新版本，并刷新采样器状态。
8. 同时跟踪独立任务质量、滞后、选择情况和吞吐。
~~~

该算法有意将更新目标保留为必须明确指定的输入。CISPO、PPO 式裁剪和价值修正方法作用于不同量；第 16 章解释前两种方法。同策略蒸馏期间，可以用教师评分替代任务回报优势，同时不把教师输出当作学生采样的动作；第 20 章推导这一目标。正确的队列无法修复定义错误的损失，正确的损失也无法恢复缺失的轨迹来源信息。

<a id="chapter-19--199-训练系统必须保留的数学信息"></a>

## 19.9 训练系统必须保留的数学信息

<a id="chapter-19--1991-模型版本无法完整指定行为概率"></a>

### 19.9.1 模型版本无法完整指定行为概率

如果整条回答使用固定权重、固定解码和可复现实现，那么快照与全部采集条件可以重构其概率。仅有版本号，会遗漏温度、候选过滤、聊天模板、数值精度和缓存状态。

生成过程中的权重更新，可能使一条回答使用多个参数版本。在安装新权重时保留旧 KV 缓存，还可能混合旧缓存计算与新参数。PipelineRL 研究了这一问题，并将其与重新计算缓存的做法比较。[2] 数学上相关的记录，是实际采样条件下的行为对数概率。为整条回答只附一个版本标签，可能并不充分。

名为“行为对数概率”的字段，还必须说明它是在温度和过滤之前还是之后计算。原始 logits 对应的概率，与实际用于采样动作的概率，是不同的量。

实现一致性也是一个问题。即使权重相同，两个引擎也可能因数值计算核或量化而有所不同。MiniMax-M1 报告了训练与推理的精度不匹配，M4 的工程说明也专门讨论分布对齐。[8, 9] 在一个简化计算中，如果 100 个采样位置的系统性概率比均为 $`1.01`$，乘积约为 $`2.70`$。这不是实测误差估计；它说明，不能自动忽略长轨迹中的微小局部差异。比率记录的是被比较的分布，不能仅用检查点名称来界定。

<a id="chapter-19--1992-队列与完成时间可能选择数据"></a>

### 19.9.2 队列与完成时间可能选择数据

令 $`D(x)`$ 为预定任务分布。如果学习器只使用某个时间窗口内完成的任务，而任务 $`x`$ 在窗口内完成的概率为 $`c(x)`$，接收到的分布可能具有如下形式：

```math
D_{\mathrm{received}}(x)=
\frac{D(x)c(x)}{\sum_{x'}D(x')c(x')}.
\qquad\text{(19.17)}
```

回答更短或更容易完成的任务可能获得更高权重。这是对指定选择机制的分析，不代表所有异步系统都具有这种偏差。消费全部已提交任务、显式处理超时，以及保持固定评估分布，有助于明确最终目标。

例如，预定任务中一半为短任务，一半为长任务，但它们在采集窗口内完成的概率分别为 $`1`$ 和 $`0.1`$，则接收到的比例为 $`10/11`$ 和 $`1/11`$。仅修正动作概率无法恢复缺失的任务平衡。MiniMax M2.5 的带窗口先进先出（windowed-FIFO）设计，限制已完成任务可以超越此前未完成任务的程度。[7] 它处理了调度上的权衡，但仍需检查有限窗口、超时和被丢弃的轨迹。必须在这些选择之后测量实际学习分布。

丢弃失败调用、只保存通过验证的回答，或反复采样直到成功，也会改变数据分布。这些选择可能有用，但需要明确的统计解释。

<a id="chapter-19--1993-动态批处理必须保留预定分母"></a>

### 19.9.3 动态批处理必须保留预定分母

假设两个设备处理 10 个和 90 个有效 token。如果各自先计算 token 平均梯度，再等权平均两个均值，小批次中每个 token 的权重就是 $`1/20`$，大批次中则为 $`1/180`$，两者相差九倍。

如果目标是所有有效 token 的均值，应合并各设备的梯度和，再除以全局有效 token 数，并考虑分布式归约器是否已经执行过平均。如果目标是每条回答等权，则保留回答边界，采用相应权重。对填充位置、工具观测、排除位置和真实动作 token，应在各设备上使用一致的掩码规则。

序列打包还要求在无关样本之间设置注意力边界。允许一条回答读取前一个无关样本，会改变它的条件分布。仅修正损失分母，无法恢复原来的条件信息。

<a id="chapter-19--1994-轨迹记录属于算法的一部分"></a>

### 19.9.4 轨迹记录属于算法的一部分

适用于本章分析的轨迹，需要记录实际模型输入、动作 token、动作掩码、行为概率、奖励位置、结束原因和采样设置。多轮任务还需要相关工具版本与观测。这些字段使我们能够判断每个动作由哪个分布生成。

可以采用不同存储格式和压缩方案，但必须保留足够信息，以重构概率分解。只有最终答案和总分，无法复算多轮策略梯度。

<a id="chapter-19--1910-更高吞吐能否带来更多学习"></a>

## 19.10 更高吞吐能否带来更多学习？

至少应区分三个量：

- 单位时间产生的轨迹数或有效动作 token 数。
- 达到固定独立评估水平所需的样本数。
- 达到该水平所需的实际耗时。

更高吞吐可能伴随更大的策略不匹配和更低的样本效率。PipelineRL 研究了这些因素的共同权衡；其数值结果取决于报告中的模型、任务和资源。[2]

一个常用的权重退化诊断量为

```math
\mathrm{ESS}=\frac{(\sum_{i=1}^{N}w_i)^2}{\sum_{i=1}^{N}w_i^2}.
\qquad\text{(19.18)}
```

当权重相同且非零时，$`\mathrm{ESS}=N`$。权重集中于少数样本时，它会减小。如果全部记录权重都为零，分母也为零；此时应报告本批次没有正目标权重，不应给出数值 ESS。单凭这一现象，无法证明全局支持条件被违反。归一化形式为 $`\mathrm{ESS}/N`$。这个统计量诊断权重集中程度，并不普遍精确地等于独立可用样本数。重复轨迹、组内依赖、奖励方差和价值误差，都可能影响学习，却未被 ESS 完整表达。

应同时检查版本滞后分布、目标减行为的对数概率、裁剪率、回答长度、零信号组和独立任务成功率。平均比率接近一，仍可能掩盖少数极端权重，因此分位数也很有用。

<a id="chapter-19--1911-问答"></a>

## 19.11 问答

**问：重要性采样能修正任意旧数据吗？**

不能。行为支持必须覆盖目标支持，概率必须正确，其他数据生成机制也必须符合所用分解。动作比率无法修正未知的工具变化，也无法恢复本来就不可能采样到的动作。

**问：PPO 使用旧数据，是否意味着任意大的异步滞后都可接受？**

PPO 使用局部代理目标。陈旧数据的状态分布、优势估计和概率比率都可能发生较大偏离。具体滞后是否可接受，需要分析和测量。

**问：V-trace 的两个上限能否合并？**

它们可以具有相同数值，但作用依然不同。$`\bar\rho`$ 影响理想价值固定点；$`\bar c`$ 控制后续残差的传播。

**问：暂停的轨迹是终止样本吗？**

不是。暂停是采集过程中的事件。如果环境和策略仍能继续，轨迹就需要接续，或使用有依据的自举。将每次调度暂停都判为失败，会改变奖励问题，并可能偏向短任务。

**问：保存检查点就足以重新计算对数概率吗？**

只有当该检查点与其他记录条件能重构实际条件采样分布时才足够。生成过程中更新权重、混合缓存和解码变换都需要额外信息。

<a id="chapter-19--1912-习题与解答"></a>

## 19.12 习题与解答

**习题 19.1：支持集。** 目标分布为 $`(0.5,0.3,0.2)`$，行为分布为 $`(0.6,0.4,0)`$，奖励为 $`(0,0,1)`$。普通重要性采样能否从这些行为样本估计目标期望？

**解答。** 目标期望为 $`0.2`$，但唯一有奖励的动作，其行为概率为零。式（19.3）的支持条件不成立，因此这些样本无法恢复该动作的贡献。

**习题 19.2：裁剪与固定点。** 设 $`\mu=(0.75,0.25)`$、$`\pi=(0.25,0.75)`$、奖励 $`(0,1)`$，比率上限为一。求目标奖励、未归一化裁剪奖励估计的期望，以及单步 V-trace 固定点。

**解答。** 目标奖励为 $`0.75`$。截断比率为 $`(1/3,1)`$，得到裁剪奖励均值 $`0.25`$。截断总质量为 $`0.75(1/3)+0.25=0.5`$，因此价值固定点为 $`0.25/0.5=0.5`$。三个量均不同。

**习题 19.3：V-trace 递推。** 在第 19.7 节中，将 $`\bar c`$ 改为 $`0.5`$，保持 $`\bar\rho=1`$ 及其他量不变。求 $`v_1,v_2`$。

**解答。** 加权 TD 残差不变，因此 $`v_2=0.75`$。此时 $`c_1=0.5`$，且 $`v_1=0.4+0.1+0.5(0.75-0.5)=0.625`$。有限片段目标发生变化，与理想固定点由 $`\bar\rho`$ 决定并不矛盾。

**习题 19.4：有效样本量。** 计算权重 $`(1,1,4)`$ 的 ESS 与归一化 ESS。

**解答。** $`\mathrm{ESS}=6^2/(1+1+16)=2`$，$`\mathrm{ESS}/N=2/3`$。这不能证明其梯度方差等于两个独立同策略样本的梯度方差。

**习题 19.5：动态批处理。** 两个设备分别包含 20 个和 80 个有效 token。若目标对每个 token 等权，应该如何合并各自的平均梯度？

**解答。** 使用权重 $`0.2`$ 和 $`0.8`$。若将两个局部均值等权平均，第一个设备上每个 token 的权重就会是第二个设备的四倍。

<a id="chapter-19--参考文献"></a>

## 参考文献

数值例子、选择偏差推导和实现问题均为原创教学构造。V-trace 的定义与理想固定点结果来自 IMPALA。本章不把其表格理论扩展到任意神经网络优化。实际案例以官方模型报告为依据，研究系统另行标明。资料核查截至 2026-12-14。

1. Lasse Espeholt 等。**IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018，*PMLR* 80:1407–1416。第 4 节、式（1）—（3）、第 4.2 节和附录 A 支持目标、actor 系数与固定点。[会议论文集](https://proceedings.mlr.press/v80/espeholt18a.html)；[论文](https://proceedings.mlr.press/v80/espeholt18a/espeholt18a.pdf)。
2. Alexandre Piché、Ehsan Kamaloo、Rafael Pardinas、Dzmitry Bahdanau。**PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation.** arXiv:2509.19128v1，2025 年 9 月 23 日。第 2 节描述重要性加权 REINFORCE；第 4、5.1 节讨论流水线、生成期间的权重更新和 KV 缓存影响。[论文](https://arxiv.org/html/2509.19128v1)；[官方实现](https://github.com/ServiceNow/PipelineRL)。
3. Ari Holtzman 等。**The Curious Case of Neural Text Degeneration.** ICLR 2020；arXiv:1904.09751v2，2020 年 2 月 14 日。讨论核采样和保留候选集合的重新归一化。[论文](https://arxiv.org/abs/1904.09751v2)。
4. John Schulman 等。**Proximal Policy Optimization Algorithms.** arXiv:1707.06347v2，2017 年 8 月 28 日。讨论局部代理目标和重复小批次更新。[论文](https://arxiv.org/abs/1707.06347v2)。
5. Google DeepMind。**RLax，`rlax/_src/vtrace.py`。** 官方实现，仓库提交 `036c859d6be16659db1dce7e4381431149a8eed3`，核查日期为 2026-12-13。区分价值误差、下一状态的自举目标和策略梯度优势。[固定版本源码](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py)。
6. Kimi Team。**Kimi K3: Open Frontier Intelligence.** arXiv:2607.24653v2。第 4.1.2、5.3 节描述部分轨迹、完整回答组和沙箱状态保留。[官方技术报告](https://arxiv.org/html/2607.24653v2)。
7. MiniMax。**Forge: Scalable Agent RL Framework and Algorithm.** 官方工程文章，2026 年 2 月 13 日。第 3.1 节定义带窗口的先进先出调度规则。[文章](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)。
8. MiniMax。**Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** 官方工程文章，2026 年 12 月 4 日。讨论部分轨迹、半异步执行、AFlow 和训练与推理对齐。[文章](https://www.minimax.io/blog/forge-v2)。
9. MiniMax。**MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1，2025 年 6 月 16 日。第 3.2 节讨论推理与训练之间的精度不匹配。[官方技术报告](https://arxiv.org/html/2506.13585v1)。

---

[上一章：多轮工具智能体的强化学习](#chapter-18) · [目录](#contents) · [下一章：预训练、自训练、强化学习与蒸馏](#chapter-20)

---

<a id="chapter-20"></a>

<a id="chapter-20--第-20-章-预训练自训练强化学习与蒸馏"></a>

# 第 20 章 预训练、自训练、强化学习与蒸馏

> 本章以第 11 章的似然与策略梯度目标、第 12 章的 KL 分析，以及第 15 章的组基线为基础。我们通过写出各阶段的目标，考察完整训练过程：模型何时模仿数据，何时优化自身采样行为，学生何时向教师学习，以及如何将 RL 训练的专家整合到一个模型中。由 RL 衍生的文本预测研究作为选读，单独放在附录 E。

<a id="chapter-20--201-动机训练阶段的名称能说明什么"></a>

## 20.1 动机：训练阶段的名称能说明什么？

考虑三种操作。可以保留成功路线，再进行监督微调；可以采样路线，再用成功奖励计算策略梯度；也可以让学生到达某个前缀，再请经过 RL 训练的教师给出下一动作的分布。这三种操作都可能出现在同一个语言模型项目中，但优化变量和梯度路径不同。

两种描述方式都很有用。项目可以分为预训练、持续预训练、SFT、后训练和蒸馏等阶段；数学更新则可能采用最大似然、奖励加权似然、偏好损失、策略梯度或分布匹配。一个阶段可以结合多种机制，同一种机制也可以出现在多个阶段。

初始化是另一项独立选择。从随机参数训练、继续训练已有基础模型，以及从已经具备较强推理能力的模型开始，属于不同实验。实际模型报告记录了初始化、数据、奖励与迁移阶段的不同组合。这些依赖关系决定学习问题，单靠阶段名称无法确定。[8,11–15]

<a id="chapter-20--202-筛选如何产生新的训练分布"></a>

## 20.2 筛选如何产生新的训练分布

<a id="chapter-20--2021-接受函数"></a>

### 20.2.1 接受函数

固定输入 $`x`$。使用 $`\pi_{\mathrm{old}}`$ 生成 $`y`$，并以概率 $`a(x,y)\in[0,1]`$ 接受它。接受率为

```math
Z(x)=\sum_y\pi_{\mathrm{old}}(y\mid x)a(x,y).
\qquad\text{(20.1)}
```

如果 $`Z(x)>0`$，被接受回答的条件分布为

```math
q(y\mid x,\mathrm{accept})=
\frac{\pi_{\mathrm{old}}(y\mid x)a(x,y)}{Z(x)}.
\qquad\text{(20.2)}
```

这就是条件概率公式。分子是生成 $`y`$ 并接受它的概率，分母是接受事件的概率。对于二值正确性验证器，可以取 $`a(x,y)=R(x,y)`$。

现在对接受的回答进行 SFT。对每条完整回答使用 token 对数概率之和，不额外除以回答长度。理想的总体损失为

```math
\mathcal L_{\mathrm{accepted}}(\theta)
=-\mathbb E_{y\sim q}\log\pi_\theta(y\mid x)
=H(q)+D_{\mathrm{KL}}(q\Vert\pi_\theta).
\qquad\text{(20.3)}
```

当模型容量充足且优化精确时，新策略会趋近 $`q`$。如果接受意味着真实的二值成功，$`q`$ 就只给成功回答分配概率质量。这解释了理想筛选问题中的改进。一般接受函数未必具有这一性质：如果它奖励格式却忽略正确性，就可能降低实际成功率。

接受分布还继承了旧策略的支持限制。旧策略从不生成的解法，无法仅靠筛选出现。

<a id="chapter-20--算例-201以成功为条件的网格策略"></a>

### 算例 20.1：以成功为条件的网格策略

使用第 11 章的三个回答，旧概率为 $`(0.5,0.25,0.25)`$，二值奖励为 $`(1,1,0)`$。接受率为 $`Z=0.75`$，得到

```math
q=(2/3,\ 1/3,\ 0).
\qquad\text{(20.4)}
```

精确模仿会把成功率提高到一，同时保留两条成功路线原有的 $`2:1`$ 比例。成功标签没有提供二者之间的偏好。有限 logits 的 softmax 可以逼近式（20.4）中的精确零概率，但无法达到它。

如果某个任务的 $`Z(x)=0`$，筛选就不会为它产生样本。如果直接汇集所有任务接受的回答，接受率高的任务可能贡献更多样本。按任务设置配额、重新加权，以及额外探索，会定义不同的训练分布。

<a id="chapter-20--2022-与策略梯度的局部联系"></a>

### 20.2.2 与策略梯度的局部联系

对于固定输入，记 $`J(\theta)=\mathbb E_{y\sim\pi_\theta}[R(x,y)]`$。冻结采样快照，并定义

```math
F(\theta;\theta_{\mathrm{old}})
=\mathbb E_{y\sim\pi_{\mathrm{old}}}
[R(x,y)\log\pi_\theta(y\mid x)].
\qquad\text{(20.5)}
```

当 $`a=R`$ 是合法的接受概率，且 $`Z(x)>0`$ 时，

```math
F(\theta;\theta_{\mathrm{old}})
=Z(x)\mathbb E_q\log\pi_\theta(y\mid x)
=-Z(x)\mathcal L_{\mathrm{accepted}}(\theta).
```

快照决定了 $`Z(x)`$，因此它在本次更新期间保持常数。最小化接受数据的损失，就会最大化 $`F/Z(x)`$。对一个输入而言，这只是固定尺度。如果对各输入分别归一化损失，再等权平均，就会引入随任务变化的权重 $`1/Z(x)`$。

在 $`\theta=\theta_{\mathrm{old}}`$ 处，若奖励与参数无关，

```math
\left.\nabla_\theta F\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}[R\nabla_\theta\log\pi_\theta]
=\left.\nabla_\theta J\right|_{\theta_{\mathrm{old}}}.
\qquad\text{(20.6)}
```

网格例子中，接受数据的对数似然关于三个 softmax logits 的上升梯度为 $`q-\pi_{\mathrm{old}}=(1/6,1/12,-1/4)`$。奖励梯度为 $`(1/8,1/16,-3/16)`$；将其除以 $`Z=3/4`$，恰好得到接受数据的梯度。这验证了上述尺度关系，但没有将两种损失值等同。

这个等式在采样快照处成立。在固定样本上训练多个轮次后，采样分布并未跟随新参数变化，因此不能自动将这一等式延伸到整个优化路径。

<a id="chapter-20--203-star-与-rest把生成数据用于下一轮迭代"></a>

## 20.3 STaR 与 ReST：把生成数据用于下一轮迭代

现在的问题是，反复执行生成、筛选与拟合会改善什么。我们先推导单任务下界，再区分任务平均与汇集接受数据。初始化和验证设置决定了理想循环如何落实为具体实现。

STaR 生成推理过程和答案，保留答案正确的轨迹，再用它们微调。对于最初答错的情况，其原始流程还会在已知正确答案的条件下尝试生成推理过程。这种事后构造解释的步骤额外使用了答案信息，应明确记录。[1]

ReST 将生成与改进分开。[10] $`\mathrm{ReST}^{\mathrm{EM}}`$ 对这种交替结构给出了期望最大化解释。[2] 我们推导一个简单的条件接受版本，以明确归一化的作用。

令 $`O=1`$ 表示回答被接受，接受概率为 $`a(x,y)`$。考虑

```math
\log P_\theta(O=1\mid x)
=\log\sum_y\pi_\theta(y\mid x)a(x,y).
\qquad\text{(20.7)}
```

对于覆盖相关接受支持集的分布 $`q(y\mid x)`$，Jensen 不等式给出

```math
\begin{aligned}
\log P_\theta(O=1\mid x)
&=\log\mathbb E_q\left[
\frac{\pi_\theta(y\mid x)a(x,y)}{q(y\mid x)}\right]\\
&\geq\mathbb E_q\left[
\log\pi_\theta(y\mid x)+\log a(x,y)-\log q(y\mid x)\right].
\end{aligned}
\qquad\text{(20.8)}
```

二值接受情形下，$`q`$ 只给被接受的回答分配概率质量，因此不会对 $`\log0`$ 求平均。E 步将 $`q`$ 设为旧策略下的接受后验（20.2）。M 步固定 $`q`$，最大化 $`\mathbb E_q\log\pi_\theta`$。因此，生成、筛选与监督更新可以从这个下界得到。支持集变化时，下界仍然有用，但所列等式需要谨慎处理；对于有限的被接受结果，全支持 softmax 设置可以避开这一问题。

E 步为什么选择这个后验？将式（20.8）的右侧记为 $`\mathcal B(\theta,q)`$，将当前策略下的接受后验记为 $`q_\theta`$。在支持集相容且 $`Z_\theta(x)>0`$ 时，

```math
\log Z_\theta(x)-\mathcal B(\theta,q)
=\mathbb E_q\log\frac{q(y\mid x)}{q_\theta(y\mid x)}
=D_{\mathrm{KL}}(q\Vert q_\theta)\geq0.
```

取 $`q=q_{\mathrm{old}}`$，下界在旧策略处取等号。因此，M 步固定 $`q`$ 并提高下界，所提高的下界正是从旧对数接受率开始的。这给出了两个步骤之间的数学联系。

理想 EM 改进论证要求相应步骤足够精确，或确实提高目标。实际过程采用有限样本、不完美的筛选器、有限优化和共享参数，其任务权重也取决于数据汇集方式。这些差异使我们无法无条件声称每轮 SFT 都能提高全局成功率。

对于固定任务分布 $`\mathcal D`$，对式（20.7）取平均，得到如下形式的 M 步：

```math
\max_\theta\ \mathbb E_{x\sim\mathcal D}\left[
\frac1{Z_{\mathrm{old}}(x)}
\mathbb E_{y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[a(x,y)\log\pi_\theta(y\mid x)]\right].
\qquad\text{(20.8a)}
```

外层目标为 $`\mathbb E_x[\log Z_\theta(x)]`$，与平均成功率 $`\mathbb E_x[Z_\theta(x)]`$ 不同。假设两个等权任务的成功概率从 $`(0.9,0.1)`$ 变为 $`(0.5,0.25)`$。平均对数成功率从 $`\tfrac12\log0.09`$ 升至 $`\tfrac12\log0.125`$，平均成功率却从 $`0.5`$ 降至 $`0.375`$。这个例子比较两个目标，并不声称 EM 更新必然沿这条路径变化。对满足 $`Z>0`$ 的单个任务，对数的单调性使二者等价。共享参数和多任务设置则必须保留这一差别。

直接汇集接受样本，会产生与 $`\mathcal D(x)Z_{\mathrm{old}}(x)`$ 成正比的输入边缘分布。这是另一种加权方案。单任务最优解相同，并不足以支持省略这些任务权重。应根据 $`\mathrm{ReST}^{\mathrm{EM}}`$ 实际的数据汇集方式理解其奖励加权训练，不能无条件将它等同于固定任务权重的条件 EM。

论文还作了一项具体的初始化选择：每轮改进都从基础预训练模型微调，以限制任务特定的过拟合。[2，第 3 节] 下列教学算法既允许这种选择，也允许从上一轮模型继续更新。

<a id="chapter-20--算法-201生成筛选与再训练"></a>

### 算法 20.1：生成、筛选与再训练

```text
输入：训练任务 D、留出的验证任务、初始策略 π0、
      验证器 V、迭代次数 M。
对 m = 0, ..., M-1：
    使用冻结的 πm，为每个任务生成 K 个回答。
    应用 V；保存回答、任务标识、模型版本和接受结果。
    按明确的任务权重构造训练集。
    记录没有任何回答被接受的任务。
    从指定初始化开始拟合接受的回答，得到 πm+1。
    在验证任务上评估成功率、覆盖率和多样性。
```

初始化可以是上一轮模型，也可以是固定基础模型。这些选择产生不同优化路径，应作为实验设置报告。验证结果可以指导迭代次数及其他选择。另行保留最终测试集，在这些选择固定后评估选定流程；第 21.7.3 节解释二者的区别。

<a id="chapter-20--204-蒸馏学习教师的行为"></a>

## 20.4 蒸馏：学习教师的行为

<a id="chapter-20--2041-完整回答蒸馏"></a>

### 20.4.1 完整回答蒸馏

令 $`\pi_T`$ 为教师，$`\pi_\theta`$ 为学生，先假定二者使用相同的回答分词方式与结束约定。从教师采样完整回答，再训练学生模仿它们，得到

```math
\mathcal L_{\mathrm{seqKD}}
=-\mathbb E_x\mathbb E_{y\sim\pi_T(\cdot\mid x)}
\log\pi_\theta(y\mid x).
\qquad\text{(20.9)}
```

固定 $`x`$ 时，它与 $`D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)`$ 只差教师熵。Kim 和 Rush 建立了这一序列级蒸馏目标；其实用方法通过束搜索近似教师的众数。[9] 式（20.9）描述总体目标或采样版本。选取解码得到的众数，是进一步的近似，会产生不同的生成数据分布。

不同分词器需要明确的共同样本空间。设固定映射 $`m`$ 将教师 token 序列 $`y_T`$ 解码，再按指定结束约定，把文本重新分词为学生序列。学生需要模仿的序列分布便为

```math
q_{T\to S}(y_S\mid x)
=\sum_{y_T:\,m(y_T)=y_S}\pi_T(y_T\mid x).
```

此时，交叉熵恒等式使用 $`D_{\mathrm{KL}}(q_{T\to S}\Vert\pi_\theta)`$。多个教师 token 序列可能映射到同一个学生序列，因此它们的概率要相加。普通文本蒸馏可以使用这些重新分词的样本，无需访问教师 logits；它不会直接比较不同词表中 token ID 的概率。

教师回答可以包含推理、工具调用或经验证的答案。如果这些回答经过筛选，学生拟合的就是教师的接受条件分布。因此，学生可以学到 RL 训练教师获得的行为，而自身只接受监督更新。DeepSeek-R1 的蒸馏实验体现了这一差别。[8] 学生具有推理能力，并不能证明它经历过教师的 RL 过程。

<a id="chapter-20--2042-token-分布蒸馏"></a>

### 20.4.2 token 分布蒸馏

教师与学生共享动作词表，且能获得前缀 $`s`$ 上的教师分布时，可以使用 token 级目标

```math
D_{\mathrm{KL}}(\pi_T(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))
=\sum_a\pi_T(a\mid s)
\log\frac{\pi_T(a\mid s)}{\pi_\theta(a\mid s)}.
\qquad\text{(20.10)}
```

教师会为多个可能的 token 提供信息，而非只给出一个离散标签。温度蒸馏会在形成这些分布之前缩放 logits，必须明确教师温度、学生温度和损失缩放约定。[6]

将方向反转为 $`D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)`$，就会在学生分布下加权差异。当学生容量有限或教师分布具有多个模态时，两种方向可能得到不同解。使用正向和反向 KL 这些术语时，始终应明确两个分布。

---

**进一步讨论：token 匹配何时等于序列匹配？**

使用第 11 章的自回归分解，

```math
\begin{aligned}
D_{\mathrm{KL}}(\pi_T(y\mid x)\Vert\pi_\theta(y\mid x))
&=\mathbb E_{y\sim\pi_T}\sum_{t=1}^{T}
\log\frac{\pi_T(a_t\mid s_t)}{\pi_\theta(a_t\mid s_t)}\\
&=\sum_t\mathbb E_{s_t\text{ reached under }\pi_T}
D_{\mathrm{KL}}(\pi_T(\cdot\mid s_t)\Vert\pi_\theta(\cdot\mid s_t)).
\end{aligned}
```

最后一个期望采用教师在第 $`t`$ 步到达未终止前缀的未归一化概率，与附录 A 一致。它包括实际生成的 EOS，并采用共同的结束约定。对每一项以前缀为条件，就可以直接得到这个恒等式。它要求支持集相容，并对位置求和。将每条回答除以随机长度、使用学生前缀，或只选择教师的束搜索输出，都会改变这个表达式。这些选择可能有用，但应分别命名其目标。

---

<a id="chapter-20--2043-同策略蒸馏采样与求导"></a>

### 20.4.3 同策略蒸馏：采样与求导

部署后的学生会遇到自身生成的前缀。只使用教师前缀的数据，可能无法覆盖学生犯错后到达的状态。GKD 让学生生成回答，再在这些前缀处查询教师。[7]

完全由学生生成数据的情形，可以用以下教学表达式表示：

```math
\widehat{\mathcal L}_{\mathrm{GKD}}
=\frac1B\sum_{i=1}^{B}\frac1{T_i}\sum_{t=1}^{T_i}
D\bigl(\pi_T(\cdot\mid s_{i,t}),\pi_\theta(\cdot\mid s_{i,t})\bigr).
\qquad\text{(20.11)}
```

其中 $`B`$ 是学生生成的回答数，$`T_i`$ 是有效长度，$`s_{i,t}`$ 是相应前缀。该约定给每条回答相同权重，并在每条回答内部对位置取平均。一般的 GKD 还允许混合学生生成的序列，以及固定的教师生成序列或真实目标序列；式（20.11）的学生数据比例为一。一次更新期间，将采样前缀视为固定数据，只对局部散度求导。混合数据情形也采用这一求导约定。“同策略（on-policy）”描述前缀的来源，并不自动引入针对其生成概率的 REINFORCE 项。GKD 论文明确区分了其更新与沿采样过程反向传播。[7，第 3.1 节]

如果将目标写成 $`\mathbb E_{s\sim d_{\pi_\theta}}[D_s(\theta)]`$，并要求计算完整导数，还必须处理 $`d_{\pi_\theta}`$ 对参数的依赖。固定前缀更新采用不同的求导约定。第 19 章对行为分布与目标分布的区分仍然相关。

<a id="chapter-20--2044-用同策略蒸馏整合-rl-训练的专家"></a>

### 20.4.4 用同策略蒸馏整合 RL 训练的专家

假设一个专家擅长导航，另一个专家擅长使用查询工具。我们希望学生兼具这两种能力。只采样教师的成功回答，可以提供示范，却很少监督学生自身错误产生的前缀。同策略蒸馏（on-policy distillation，OPD）让学生行动，再请相应教师说明在同一前缀上会如何分配概率。

这种机制已有直接的模型训练证据。DeepSeek-V4 使用全词表反向 KL 蒸馏；Kimi K3 和 MiniMax M4 在训练流程中公开了基于采样 token 的教师/学生对数比信号。[11–13] 它们针对相关目标，采用了不同估计器与实现。此处蒸馏用于把专家整合成通用模型，并不要求减少参数量。

固定前缀 $`s`$、冻结的教师分布 $`q(a\mid s)`$，以及词表与支持集相容的学生 $`p_\theta(a\mid s)`$。局部反向 KL 损失及其梯度为

```math
\begin{aligned}
\ell_s(\theta)&=\sum_a p_\theta(a\mid s)
\log\frac{p_\theta(a\mid s)}{q(a\mid s)},\\
\nabla_\theta\ell_s
&=\mathbb E_{a\sim p_\theta}
\left[\log\frac{p_\theta(a\mid s)}{q(a\mid s)}
\nabla_\theta\log p_\theta(a\mid s)\right].
\end{aligned}
\qquad\text{(20.23)}
```

求导后，系数最初还包含额外的 $`1`$。由于 $`\sum_a\nabla_\theta p_\theta(a\mid s)=0`$，这一项抵消。因此，在采样快照处，用停止梯度的系数

```math
a_{\mathrm{KD}}(s,a)=
\mathrm{sg}\!\left[
\log q(a\mid s)-\log p_{\mathrm{old}}(a\mid s)\right]
\qquad\text{(20.24)}
```

执行梯度上升，其期望等于局部 KL 梯度的负值。这是固定前缀、同策略且不使用裁剪时的结论。它不对学生的状态访问分布求导，token 局部系数也不自动等于完整序列目标的 reward-to-go 梯度。第 20.4.3 节的区别仍然适用。

**算例 20.3：在学生犯错后的前缀处学习。** 一次不必要的查询之后，学生给“朝终点移动”和“再次查询”分配概率 $`(0.5,0.5)`$，教师则分配 $`(0.8,0.2)`$。两个系数为 $`\log(1.6)\approx0.4700`$ 和 $`\log(0.4)\approx-0.9163`$。如果 $`\alpha`$ 是学生的二元 logit，在 $`p=1/2`$ 处，期望上升更新为

```math
\mathbb E[a_{\mathrm{KD}}\nabla_\alpha\log p_\alpha]
=\frac14\log4\approx0.3466.
\qquad\text{(20.25)}
```

即使这个前缀未必出现在教师自身的示范中，学生仍能学会停止重复查询。如果教师在该前缀处不可靠，同一机制也会传递其错误。

对于多个专家，用 $`d`$ 表示任务领域，$`e`$ 表示可选的推理投入级别。按声明的任务混合分布选择教师 $`q_{d,e}`$。一个固定前缀的教学目标为

```math
\mathcal L_{\mathrm{local}}(\theta)
=\mathbb E_{(d,e,x),\,s\sim d_{\pi_{\mathrm{old}}}}
\left[D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid s,e)\Vert q_{d,e}(\cdot\mid s)
\right)\right].
\qquad\text{(20.26)}
```

其中 $`d_{\pi_{\mathrm{old}}}`$ 是冻结的前缀分布，其位置加权方式必须明确选择。按领域路由教师，可避免让编程专家监督无关任务。如果改为在*同一*前缀处平均对多个教师的反向 KL，则会偏向它们概率的归一化几何组合；匹配算术混合分布定义的是另一种目标。这两种操作都不意味着平均模型权重。

一个可实现的教学循环如下：

    冻结当前学生快照，以及选定的领域/推理投入级别教师。
    从声明的领域混合分布采样任务。
    让学生生成动作，并接收真实环境观测。
    在相同的可观测前缀处查询指定教师。
    计算全词表局部 KL，或停止梯度的采样 token 对数比信号。
    如果使用裁剪、陈旧数据修正或 token 平均，明确说明这些选择。
    仅在可训练动作 token 上更新学生，然后刷新学生快照。
    独立评估每个领域、推理投入预算，以及整合后的模型。

未经裁剪的式（20.23）是数学参照。实际训练中的裁剪会限制极端信号，同时改变这个梯度；局部重要性权重也无法完整修正前缀分布的变化。教师评分同样消耗计算资源，只能访问文本补全时，无法获取任意 token 分布。长轨迹还可能到达超出教师能力范围的状态。这些限制说明，除 KL 方向之外，教师选择、轨迹新鲜程度、时域、掩码与独立评估也都是方法的一部分。

<a id="chapter-20--205-常规预训练与-rl-衍生文本目标的边界"></a>

## 20.5 常规预训练与 RL 衍生文本目标的边界

常规预训练提供后续轨迹采样所依赖的初始分布，其下一 token 似然目标已在第 11.4 节推导。SFT 改变样本与评分位置；筛选式 SFT 按式（20.2）改变样本分布。这些变化本身都没有引入得分函数形式的奖励更新。即使验证器非常优秀，也无法强化初始策略从未采样到的有用行为。另一方面，要保留有用的语言行为，可能需要在后训练期间加入辅助似然损失。InstructGPT 的 PPO-ptx 实验给出了将预训练梯度与 RL 更新混合的具体例子。[14，第 3.1 节]

对于数据固定、奖励与参数无关的教材混合目标，使用式（13.20）中的非负似然权重 $`\alpha_{\mathrm{ptx}}`$：

```math
\mathcal J_{\mathrm{mix}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta\,\mathbb E_x D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
+\alpha_{\mathrm{ptx}}\,\mathbb E_{(u,v)\sim\mathcal D_{\mathrm{text}}}
\log\pi_\theta(v\mid u).
\qquad\text{(20.27)}
```

第一项使用模型生成的动作，最后一项使用数据提供的目标。它们的梯度相加，但采样分布与用途依然不同。系数、数据混合和参考策略都是需要选择的设置，无法从“RL 微调”这个名称推导出来。该表达式用于说明机制，并非对每个实际训练目标的精确重构。

RPT、Quiet-STaR 和 RLP 则从普通文本的预测中构造奖励。它们在数学上的区别仍然有用，但已审查的证据不足以支持将其作为有影响力模型训练的必需阶段讲授。[3–5] 保留的推导及其初始化限制见[附录 E](#research-extension)。声称某种目标改善了持续训练实验，与声称它可以替代从随机初始化开始的下一 token 预训练，必须分别判断。

<a id="chapter-20--206-一个公开的端到端案例deepseek-r1"></a>

## 20.6 一个公开的端到端案例：DeepSeek-R1

既然监督更新和强化更新都可能改善回答，为什么还要交替使用？公开的训练流程使我们能够追踪哪个模型提供数据，以及哪个检查点接受每次更新。DeepSeek-R1 提供了这样的案例。下表简要重构其报告中的依赖关系，并非通用阶段顺序。[8，第 3 节和附录 B.3]

| 阶段 | 起点与数据来源 | 更新与反馈 | 与数学推导的联系 |
|---|---|---|---|
| 冷启动 | DeepSeek-V3-Base 与筛选整理的长推理示范 | 监督 token 似然 | 11.4：数据目标与动作掩码 |
| 推理 RL | 冷启动检查点，以及在可验证任务上采样的回答 | GRPO，使用基于规则的正确性/格式反馈及明确说明的辅助奖励 | 15—17：相对奖励、采样与验证器限制 |
| 拒绝采样与 SFT | RL 检查点产生的有用推理输出，与非推理数据结合 | 整理示范，再用混合数据训练基础模型 | 20.2：接受规则改变回答和任务分布 |
| 最终 RL | 上一步 SFT 检查点与更广的任务混合分布 | 推理使用可验证反馈；通用有用性和安全性使用学习得到的反馈 | 12、15、17：不同奖励可以共用策略更新接口 |
| 蒸馏较小模型 | 相同的推理/非推理 SFT 数据混合，以及指定的 Qwen/Llama 起始检查点 | 报告中的蒸馏实验使用监督微调 | 20.4.1：教师接受 RL 不意味着学生也接受 RL |

蒸馏学生复用整理后的约 80 万样本混合数据：其中推理部分来自第一阶段 RL 检查点，非推理部分包含生成的数据和复用的 DeepSeek-V3 SFT 数据。其起始检查点并非全部为基础模型：70B 学生从 Llama-3.3-70B-Instruct 开始。[8，附录 B.3.3 和 B.4.3]

第三行很关键：可以用一个检查点收集数据，再从另一个检查点初始化后续监督模型。继续优化 RL 检查点，与用其选定输出重新训练基础检查点，是两种不同流程。

<a id="chapter-20--阶段转换的网格算例"></a>

### 阶段转换的网格算例

假设推理专家以概率 $`(0.5,0.25,0.25)`$ 生成三条路线，其二值正确性为 $`(1,1,0)`$。拒绝采样得到 $`(2/3,1/3,0)`$，与算例 20.1 相同。另一个检查点可以通过训练这些输出，学到已观测路线之间的偏好，而无需执行奖励梯度更新。如果最终 RL 阶段因第二条成功路线具有额外成本，而给两条成功路线评分 $`(1,0.8)`$，在概率 $`(2/3,1/3)`$ 处，同策略梯度为

```math
g=\left(\frac23\left(1-\frac{14}{15}\right),
\frac13\left(\frac45-\frac{14}{15}\right)\right)
=\left(\frac{2}{45},-\frac{2}{45}\right).
\qquad\text{(20.28)}
```

这个计算采用理想筛选后的双路线策略，并忽略 KL，以单独考察奖励的作用。仅基于成功的模仿保留采样中的 $`2:1`$ 比例，后续考虑成本的 RL 可以改变这一比例。它不能证明实际流程需要每一个阶段，也不能证明每次最终 RL 更新都提高留出数据上的质量。

<a id="chapter-20--什么证据能确定一个阶段的贡献"></a>

### 什么证据能确定一个阶段的贡献？

模型报告说明作者使用了哪些阶段，但仅凭报告本身，无法识别每个阶段的因果贡献。受控比较应固定初始检查点、任务池、生成预算、验证器和最终评估，再比较筛选式 SFT、直接 RL 及二者组合。如果针对每个起始模型分别重新筛选任务难度，干预就同时改变了初始化与数据。如果更强教师提供新示范，其生成成本也属于整个流程的预算。

其他重要模型采用了不同依赖关系。Qwen3 记录了长思维链冷启动、推理 RL、思考模式融合和通用 RL，并为较小模型设置了单独的教师迁移路径。[15，第 4—5 节] DeepSeek-V4 在专家训练后使用多教师 OPD，替代前代模型最终的混合 RL 整合；Kimi K3 和 MiniMax M4 也公开了从专家到通用模型的 OPD。[11–13] 第 20.4 节解释了这种变化背后的分布匹配原理。这些案例支持将训练讲解为可组合的操作，无需为每个模型规定“SFT、DPO、RL”这一固定次序。

<a id="chapter-20--207-连接训练计算与推理计算"></a>

## 20.7 连接训练计算与推理计算

Best-of-N、树搜索和重复验证，可以在不改变模型权重的情况下改善选出的答案；第 17 章讨论这些方法。要影响未来单次采样的行为，就必须让这些结果进入训练。成功搜索的输出可以成为示范，比较可以产生偏好对，奖励也可以训练生成策略。

一种常见循环为

```math
\text{generation and search}
\longrightarrow\text{verification or comparison}
\longrightarrow\text{training-signal construction}
\longrightarrow\text{model update}
\longrightarrow\text{evaluation}.
\qquad\text{(20.22)}
```

每一步都可能丢弃有用信息。只保留最佳答案，会丢失失败模式；二值成功标签会丢失成本信息；教师数据可能传递教师的盲点；选择与评估共用一个验证器，可能掩盖对验证器的过拟合。

<a id="chapter-20--算法-202明确的训练循环"></a>

### 算法 20.2：明确的训练循环

```text
输入：基础模型、训练任务、分离的验证集与最终测试集、
      每轮预算。
1. 用示范教授所需格式，记录实际 SFT 数据。
2. 采样或搜索；保留回答、行为策略、成本和验证结果。
3. 按目标选择更新：
   a. 模仿成功答案：筛选式 SFT。
   b. 学习比较：直接偏好损失。
   c. 优化生成成功率：明确采样约定的策略梯度。
   d. 迁移教师分布：蒸馏损失。
4. 在验证任务上，以匹配预算比较单次采样质量、
   搜索辅助后的质量及成本。
5. 使用验证结果选择下一轮训练分布和更新规则。
6. 选定并冻结模型与推理协议后，在最终测试集上评估。
```

这是本教材的实验组织方式，并非某篇论文或某个商业模型的完整方案。实际项目还涉及数据清理、优化器、并行系统和架构选择，需要分别研究。

<a id="chapter-20--208-问答"></a>

## 20.8 问答

**问：用自己生成的数据训练，是否都算强化学习？**

应先识别反馈与更新。未评分的生成数据可以训练似然目标；经过奖励筛选的数据可以训练加权模仿；期望奖励可以通过策略梯度优化。自生成只说明数据来源。

**问：成功答案可以用于 SFT，为什么还要使用策略梯度？**

筛选与加权模仿受到支持集和数据加权的限制。策略梯度可以直接处理相对奖励、负优势、多步成本和不断变化的同策略采样，同时也付出方差与稳定性方面的代价。合适的选择取决于任务与计算预算匹配的比较。

**问：从文本构造奖励，是否就不需要标签？**

可以不需要额外的人工偏好标注，但原始文本仍提供目标信息。用于评分的未来文本必须对行动策略隐藏。语料质量、信息泄漏和领域偏差依然重要。

**问：整合专家一定需要更小的学生吗？**

不需要。其目的可以是把不同领域或推理投入级别的专家合并到一个通用模型中。关键区别在于，教师输出是作为固定示范，还是由教师概率监督学生访问的前缀。两种过程仍受教师能力与数据覆盖范围的限制。

**问：训练时生成思考，部署时能否省略思考并保留收益？**

这取决于能力能否迁移到无思考输入、是否进行了额外蒸馏，以及推理协议。应分别评估启用思考与不启用思考的设置；仅凭训练目标无法回答这一经验问题。

<a id="chapter-20--209-习题与解答"></a>

## 20.9 习题与解答

**习题 20.1。** 对回答概率 $`(0.5,0.25,0.25)`$ 应用接受概率 $`(1,0.5,0)`$。求接受率和接受分布。

**解答。** $`Z=0.5+0.125=0.625`$，接受分布为 $`(0.8,0.2,0)`$。筛选改变了两条成功路线之间的比例。

**习题 20.2。** 任务 A、B 最初同样常见，接受率为 $`0.8`$ 和 $`0.2`$。每个任务获得相同的生成尝试次数。它们在汇集后的接受数据中各占多少？

**解答。** 未归一化质量为 $`(0.4,0.1)`$，因此比例为 $`(0.8,0.2)`$。筛选也改变了任务边缘分布。

**习题 20.3。** 在一个固定前缀处，两个等权教师的分布分别为 $`(0.8,0.2)`$ 和 $`(0.2,0.8)`$。求最小化对二者平均反向 KL 的学生分布。这能支持对每个任务查询所有领域专家吗？

**解答。** 未归一化几何组合为 $`(0.4,0.4)`$，因此最优解为 $`(0.5,0.5)`$。教师之间存在分歧，在这个前缀处整合会消除各自的偏好。领域路由则使用适合该任务的专家；它是另一个目标，不能由此计算推出。

**习题 20.4。** 在算例 20.3 中，将每个蒸馏系数裁剪到 $`[-0.5,0.5]`$。期望二元 logit 更新还等于局部反向 KL 的负梯度吗？

**解答。** 系数约为 $`(0.4700,-0.5)`$，得到 $`0.25(0.4700+0.5)=0.2425`$，不再是 $`0.3466`$。本例裁剪保留了方向，却改变了梯度。这里的同向性不能作为一般的无偏性结论。

**习题 20.5。** 有人把同策略蒸馏称为“对访问状态分布上平均的 KL 执行完整梯度下降”。必须检查什么？

**解答。** 确定更新是否对访问状态分布求导，还是只对固定生成前缀上的局部 KL 求导。还应检查采样快照、教师是否冻结、散度方向、长度加权和温度。

<a id="chapter-20--参考文献"></a>

## 参考文献

条件接受推导、任务加权反例、局部蒸馏梯度和网格计算均为独立教学分析。模型报告只支持其公开的训练依赖关系；实际精确目标可能还包含其他机制。RPT、Quiet-STaR、RLP 的推导及其来源限制保留在附录 E。采用证据核查截至 2026-12-14（Australia/Sydney）。

1. Eric Zelikman、Yuhuai Wu、Jesse Mu、Noah D. Goodman。**STaR: Bootstrapping Reasoning With Reasoning.** NeurIPS 2022；arXiv:2203.14465v2，2022 年 5 月 20 日。讨论生成、利用已知答案构造解释，以及筛选后的微调。[论文](https://arxiv.org/abs/2203.14465v2)。
2. Avi Singh 等。**Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** TMLR 2024；arXiv:2312.06585v4，2024 年 4 月 18 日。第 3 节和算法 1 定义 $`\mathrm{ReST}^{\mathrm{EM}}`$；其改进轮次从基础模型初始化。[论文](https://arxiv.org/html/2312.06585v4)。
3. Qingxiu Dong 等。**Reinforcement Pre-Training.** arXiv:2506.08007v1，2025 年 6 月 9 日。第 3 节和式（3）定义前缀匹配奖励；第 3.3 节明确起始模型与语料。[论文](https://arxiv.org/html/2506.08007v1)。
4. Eric Zelikman 等。**Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2，2024 年 3 月 18 日。第 4.3—4.4 节讨论预测混合、推理策略反馈、额外似然损失和负奖励抑制。[论文](https://arxiv.org/html/2403.09629v2)。
5. Ali Hatamizadeh 等。**RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 终稿；arXiv:2510.01265v2，2026 年 3 月 1 日。第 2 节、式（5）—（8）和算法 1 支持所述奖励与更新。共享参数求导和基线抵消的独立分析见[附录 E，第 E.2.3—E.2.4 节](#research-extension--e23-共享参数需要明确求导对象)。[论文](https://arxiv.org/html/2510.01265v2)。
6. Geoffrey Hinton、Oriol Vinyals、Jeff Dean。**Distilling the Knowledge in a Neural Network.** arXiv:1503.02531v1，2015 年 3 月 9 日。讨论软目标与基于温度的蒸馏。[论文](https://arxiv.org/abs/1503.02531v1)。
7. Rishabh Agarwal 等。**On-policy Distillation of Language Models: Learning from Self-Generated Mistakes.** ICLR 2024；arXiv:2306.13649v3，2024 年 1 月 17 日。第 3 节和算法 1 解释学生生成的前缀与广义蒸馏。[论文](https://arxiv.org/html/2306.13649v3)。
8. DeepSeek-AI 等。**DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** Nature 2025；核查的扩展报告为 arXiv:2501.12948v2，2026 年 1 月 4 日。附录 B.3.3、B.4.3 明确复用的 SFT 数据混合与学生起始检查点。[已发表文章](https://www.nature.com/articles/s41586-025-09422-z)；[指定版本报告](https://arxiv.org/html/2501.12948v2)。
9. Yoon Kim、Alexander M. Rush。**Sequence-Level Knowledge Distillation.** EMNLP 2016，第 1317—1327 页。第 3.2 节给出序列分布目标及其束搜索众数近似。[会议论文集](https://aclanthology.org/D16-1139/)；[论文](https://aclanthology.org/D16-1139.pdf)。
10. Caglar Gulcehre 等。**Reinforced Self-Training (ReST) for Language Modeling.** arXiv:2308.08998v2，2023 年 8 月 21 日。提出原始的生成/改进框架。[论文](https://arxiv.org/abs/2308.08998v2)。

11. DeepSeek-AI。**DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.** 官方技术报告，arXiv:2606.19348v1。第 5.1.1—5.1.2 节公开专家 SFT/GRPO 与多教师反向 KL OPD；第 5.2.2 节描述全词表教师评分。[报告](https://arxiv.org/html/2606.19348v1)。
12. Kimi Team。**Kimi K3: Open Frontier Intelligence.** 官方技术报告，arXiv:2607.24653v2。第 4.1.2—4.1.3 节和式（15）公开领域/推理投入级别专家，以及停止梯度、经过裁剪的采样 token 蒸馏反馈。[报告](https://arxiv.org/html/2607.24653v2)。
13. MiniMax。**Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** 官方工程文章，2026 年 12 月 4 日。“RL and MOPD”“Expert RL”和“MOPD Consolidation”部分区分专家训练与学生整合，并给出采样 token 反馈。[文章](https://www.minimax.io/blog/forge-v2)。
14. Long Ouyang 等。**Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022。第 3.1 节描述 PPO，以及加入辅助预训练梯度的 PPO-ptx 变体。[会议论文集](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html)。
15. Qwen Team。**Qwen3 Technical Report.** arXiv:2505.09388v1。第 4—5 节区分旗舰模型的四阶段方案与强到弱蒸馏。[报告](https://arxiv.org/html/2505.09388v1)。

---

[上一章：行为策略、异步采样与训练系统](#chapter-19) · [目录](#contents) · [下一章：实验与评估](#chapter-21)

---

<a id="chapter-21"></a>

<a id="chapter-21--第-21-章-从手算到可信的实验结论"></a>

# 第 21 章 从手算到可信的实验结论

> 本章将前面各章的公式组织成可复现的小实验，再讨论真实语言模型的评估。我们将区分数学恒等式、估计器性质、有限模型中的优化结果，以及关于大模型的经验结论，并学习如何设计每次只改变一种机制的比较。

<a id="chapter-21--211-动机奖励上升说明了什么"></a>

## 21.1 动机：奖励上升说明了什么？

假设训练将平均奖励从 0.5 提高到 0.8。我们由此知道了什么？回答之前，需要弄清任务是否变得更容易、验证器是否变得更宽松、回答是否使用了更多计算，以及采样策略是否发生变化。还需要检查独立测试数据上的表现。

数学结果具有明确条件。例如，在独立同策略采样下，留一基线保留期望梯度。仅凭这个结果，无法保证复杂训练系统达到某个最终成功率。反过来，大模型基准上的提升也不能证明梯度估计器无偏。

我们先从可以枚举全部结果的小环境开始，再引入采样、轨迹边界和任务变化。按这个顺序，可以先识别每项实验测量的对象，再判断它支持哪些结论。

<a id="chapter-21--212-配套实验做了什么"></a>

## 21.2 配套实验做了什么

本补充教材提供 [toy_text_grid.py](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/toy_text_grid.py)。它使用 Python 和 NumPy，优化三个完整回答上的 softmax 策略。Matplotlib 为可选依赖，仅用于绘图。在仓库根目录运行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

输出为 `report.json`、`training.csv`，以及启用绘图时的 `convergence.svg`。已保存结果位于 [examples/results](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/main/LLM-RL-Supplement/examples/results)。脚本不下载模型，也不调用外部推理服务。[6]

实验检查数学表达式和有限策略优化，其中没有 Transformer、自然语言泛化、GPU 通信、学习型奖励模型，也没有真实的长回答。图中的一次更新，不能作为真实训练系统之间计算量匹配的单位。因此，该实验无法证明某个算法在真实大语言模型上更快或更有效。

<a id="chapter-21--213-实验一kl-正则策略优化与总体-dpo"></a>

## 21.3 实验一：KL 正则策略优化与总体 DPO

接下来两个实验检验不同结论。本节检查共同的解析最优解，以及两种优化过程的路径。第 21.4 节则冻结策略，检查梯度估计器的期望。

<a id="chapter-21--2131-建立可独立计算的答案"></a>

### 21.3.1 建立可独立计算的答案

采用第 11 章的三个网格回答，以及参考概率

```math
\pi_{\mathrm{ref}}=(0.5,0.25,0.25).
```

为区分两条成功路线，本实验有意采用优化奖励 $`R=(2,1,0)`$，并设 $`\beta=1`$。原始导航成功指示仍为 $`(1,1,0)`$。我们分别记录这些量：偏好分数与任务成功率回答不同问题。

根据第 12 章的推导，精确最优策略为

```math
\pi_i^*=\frac{\pi_{\mathrm{ref},i}e^{R_i}}
{\sum_j\pi_{\mathrm{ref},j}e^{R_j}}
\approx(0.79897261,0.14696280,0.05406459).
\qquad\text{(21.1)}
```

这样便得到一个无需运行任何优化过程就能计算的目标。接下来用两种方式逼近它。

第一种方法使用以下目标的精确梯度：

```math
J(\theta)=\sum_i\pi_{\theta,i}R_i
-\beta\sum_i\pi_{\theta,i}\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
\qquad\text{(21.2)}
```

令

```math
f_i=R_i-\beta\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
```

对于 softmax logits，$`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$。对式（21.2）求导，起初会在每个系数中产生额外的 $`-\beta`$。由于 $`\sum_j\partial\pi_j/\partial\theta_i=0`$，这个常数项消失。最终梯度为

```math
\frac{\partial J}{\partial\theta_i}
=\pi_{\theta,i}\left(f_i-\sum_j\pi_{\theta,j}f_j\right).
\qquad\text{(21.3)}
```

第二种方法构造所有无序回答对，使用其真实 Bradley–Terry 比较概率 $`q_{ij}=\sigma(R_i-R_j)`$。它最小化*总体*二元交叉熵，不使用单次随机抽取的偏好标签。定义

```math
\Delta_{ij}=\beta\left[
\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}
-\log\frac{\pi_{\theta,j}}{\pi_{\mathrm{ref},j}}\right].
```

一对回答的损失为

```math
\mathcal L_{ij}
=-q_{ij}\log\sigma(\Delta_{ij})
-(1-q_{ij})\log(1-\sigma(\Delta_{ij})).
\qquad\text{(21.4)}
```

训练目标对三个无序回答对分别赋予权重 $`1/3`$：

```math
\mathcal L_{\mathrm{DPO}}(\theta)
=\frac13\left(\mathcal L_{AB}+\mathcal L_{AC}+\mathcal L_{BC}\right).
```

报告的学习率作用于这个平均损失。由于 $`\log\pi_i-\log\pi_j=\theta_i-\theta_j`$，每对的梯度简化为

```math
\nabla_\theta\mathcal L_{ij}
=\beta[\sigma(\Delta_{ij})-q_{ij}](e_i-e_j),
\qquad\text{(21.5)}
```

其中 $`e_i`$ 为索引 $`i`$ 对应的单位向量。因此，可以独立于自动微分检查这两个梯度。在式（21.1）处，$`\Delta_{ij}=R_i-R_j`$，因此每对的预测概率都达到总体最优。这就是第 14 章和 DPO 原论文建立的、KL 正则 RL 与 DPO 之间的条件关系。[3]

<a id="chapter-21--2132-随附运行的结果"></a>

### 21.3.2 随附运行的结果

| 方法 | $`P(y_A)`$ | $`P(y_B)`$ | $`P(y_C)`$ |
|---|---:|---:|---:|
| 闭式最优解 | 0.79897261 | 0.14696280 | 0.05406459 |
| 精确策略梯度，3,000 次更新 | 0.79897261 | 0.14696280 | 0.05406459 |
| 总体 DPO，3,000 次更新 | 0.79897261 | 0.14696280 | 0.05406459 |

两种方法都采用学习率 0.3，并从参考策略开始。这些数值来自配套有限策略脚本的运行。[6]

共同最优解不意味着相同更新。初始化时，式（21.3）给出上升方向 $`(0.375,-0.0625,-0.3125)`$。对式（21.5）取负，再对三对回答取平均，则约为 $`(0.203952,0,-0.203952)`$。这两个向量不平行：DPO 最初不改变第二个 logit，奖励目标却会减小它。相同的最终结果检验了指定假设下的最优解一致性，并未使学习率或每次更新成为等价的进度单位。

![有限候选策略的优化](https://raw.githubusercontent.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/main/LLM-RL-Supplement/examples/results/convergence.svg)

左图比较共同的 KL 正则目标，右图展示到闭式解的 $`L_1`$ 距离。这里的 DPO 具有完整比较图、精确的总体偏好概率，以及能够表示最优解的策略族。这些条件经过有意选择，有利于第 14 章的对应关系成立。稀疏含噪标签、缺失比较边、有限模型容量，或不一致的奖励尺度，都需要重新分析。

<a id="chapter-21--214-实验二基线能否保留梯度"></a>

## 21.4 实验二：基线能否保留梯度？

恢复二值任务奖励 $`R=(1,1,0)`$，并将策略固定为 $`(0.5,0.25,0.25)`$。第 11 章给出了精确 logit 梯度

```math
g=(0.125,0.0625,-0.1875).
\qquad\text{(21.6)}
```

取组大小 $`K=4`$，独立抽取回答。共有 $`3^4=81`$ 个有序组。将一组写为 $`\mathsf g=(i_1,i_2,i_3,i_4)\in\lbrace A,B,C\rbrace ^4`$，其概率为 $`P(\mathsf g)=\prod_{k=1}^4\pi_{i_k}`$。对优势 $`A_k(\mathsf g)`$，枚举

```math
\widehat g(\mathsf g)=\frac14\sum_{k=1}^4
 A_k(\mathsf g)(e_{i_k}-\pi),\qquad
\mathbb E[\widehat g]=\sum_{\mathsf g\in\{A,B,C\}^4}
 P(\mathsf g)\widehat g(\mathsf g).
```

例如，$`(A,B,C,C)`$ 的概率为 $`(1/2)(1/4)^3=1/128`$。其奖励为 $`(1,1,0,0)`$，均值为 $`1/2`$，总体标准差为 $`1/2`$。标准化得到优势 $`(1,1,-1,-1)`$，因此该组估计为 $`(1/4,1/4,-1/2)`$，对总和的贡献为 $`(1/512,1/512,-1/256)`$。对全部有序组重复计算，就能得到精确期望，无需进行大规模 Monte Carlo 运行。

| 优势构造 | 期望梯度的第一分量 | 与真实梯度的关系 |
|---|---:|---|
| 真实目标梯度 | 0.12500000 | 参考值 |
| $`R_i-\bar R`$，均值包含当前样本 | 0.09375000 | $`3/4`$ 倍 |
| 留一基线，RLOO | 0.12500000 | 相等 |
| 按组内标准差归一化 | 0.20562897 | 尺度和权重已经改变 |

最后一行单独考察与 GRPO 相关的标准化组优势部分，不包含 PPO 裁剪、KL 正则化或长度归一化，因此并非完整的 GRPO 训练器。脚本使用各组的总体标准差，并在标准差为零时显式赋予零优势。[6]

在这个单输入、二值奖励例子中，标准化后的期望梯度与原梯度方向相同。不过，存在多个输入或多个奖励等级时，不同组可能获得不同缩放，其相对贡献会改变。上述观察不能证明标准化总等同于调整学习率。

<a id="chapter-21--应如何检验新基线"></a>

### 应如何检验新基线？

先冻结策略和输入分布，将估计器的期望与真实梯度比较。分别考察奖励随机性、采样随机性，以及优化引起的变化。如果基线使用当前动作的信息，应检查它与得分函数的相关性。最后逐项加入裁剪和归一化，以便识别各自的影响。

<a id="chapter-21--215-实验三终止截断与离策略修正"></a>

## 21.5 实验三：终止、截断与离策略修正

<a id="chapter-21--2151-gae-的边界条件"></a>

### 21.5.1 GAE 的边界条件

考虑奖励为 $`(0,1)`$、价值估计为 $`(0.4,0.7)`$ 的轨迹片段，设 $`\gamma=1`$、$`\lambda=0.9`$。这些数值允许直接检查第 13 章的 GAE 递推。[4]

如果第二步真实终止任务，其后继价值为零。因此

```math
\delta_2=1-0.7=0.3,\qquad
\delta_1=0+0.7-0.4=0.3,
```

```math
\widehat A_2=0.3,\qquad
\widehat A_1=0.3+0.9(0.3)=0.57.
\qquad\text{(21.7)}
```

假设结束的只是采集窗口，任务允许继续，边界状态的自举价值为 0.5。那么

```math
\delta_2=1+0.5-0.7=0.8,\qquad
(\widehat A_1,\widehat A_2)=(1.02,0.8).
\qquad\text{(21.8)}
```

两种结果都可能符合各自的任务定义。如果环境的 token 预算定义了真实终止，就适用终止处理。如果训练系统只是将仍可继续的轨迹切成片段，就应使用后续价值。一个不加区分的“超时”标志会丢失这一区别。

<a id="chapter-21--2152-裁剪重要性权重会改变估计"></a>

### 21.5.2 裁剪重要性权重会改变估计

采用第 19 章的二动作例子。行为策略为 $`\mu=(0.8,0.2)`$，目标策略为 $`\pi=(0.4,0.6)`$，奖励为 $`(0,1)`$。行为策略下的期望奖励为 0.2，目标策略下为 0.6。精确重要性权重为 $`(0.5,3)`$，得到

```math
\mathbb E_\mu\left[\frac\pi\mu R\right]
=0.8(0.5)(0)+0.2(3)(1)=0.6.
\qquad\text{(21.9)}
```

将这些权重上限设为一，未归一化的加权均值就变为 0.2。V-trace 固定点策略是另一个对象。上限为一时，其质量与 $`\min(\mu,\pi)=(0.4,0.2)`$ 成正比，归一化得到 $`(2/3,1/3)`$。它的单步价值为 $`1/3`$，并非 0.2。不能混用未归一化裁剪奖励估计与归一化有效策略的价值。固定点结论还依赖第 19 章解释的表格与平稳策略假设。[5]

<a id="chapter-21--216-数学检查能确立什么"></a>

## 21.6 数学检查能确立什么

配套脚本执行 33 项检查，包括两组有限差分梯度比较、解析最优解处的驻点条件、三种组大小下 RLOO 与包含自身的均值基线期望、GAE 边界、正负优势下的 PPO 裁剪、共享参数奖励中共同基线的抵消，以及多轮例子的梯度。额外检查涵盖基线方差、随机长度分母、前缀分布修正、不同的接受目标，以及 pass@k 的二项枚举。[6]

英文版修订时的独立复跑通过了全部 33 项检查。最大绝对误差约为 $`1.08\times10^{-10}`$，来自数值有限差分。这支持所检查具体表达式与例子的内部一致性，不能证明每个随机训练过程都收敛，也没有验证本补充教材讨论的每种算法的生产实现。

一个有用的验证顺序是：

1. 独立推导有限问题的答案，避免实现与自身比较。
2. 在远离不可微裁剪边界的参数处，用有限差分检查解析梯度。
3. 枚举结果，检查估计器期望，再用随机实验研究方差。
4. 有意构造涉及零概率、零标准差、截断和不完整支持集的失败案例。
5. 将已确立的结果用于更大模型，同时跟踪新增误差来源。

<a id="chapter-21--217-真实模型成功率的报告方式"></a>

## 21.7 真实模型成功率的报告方式

<a id="chapter-21--2171-pass1passk-与答案选择"></a>

### 21.7.1 pass@1、pass@k 与答案选择

对于固定输入，假设每次独立生成的成功概率为 $`p`$，则 $`k`$ 次生成中至少一次成功的概率为

```math
\mathrm{pass}@k=1-(1-p)^k.
\qquad\text{(21.10)}
```

它测量候选集合是否包含成功答案。部署系统还必须选出一个答案。如果选择器无法识别成功候选，实际交付答案的成功率可能更低。应分别报告候选覆盖率和选择过程的结果。

如果一道题采样 $`n`$ 个回答，其中 $`c`$ 个成功，常用估计器为 [1]

```math
\widehat{\mathrm{pass}@k}
=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad n\geq k.
\qquad\text{(21.11)}
```

该比值表示大小为 $`k`$ 且全部失败的子集所占比例。用一减去它，就得到至少包含一次成功的子集比例。如果 $`n-c\lt k`$，全失败子集的数量为零。

**为什么它是式（21.10）的无偏估计器？** 固定题目与生成协议。令 $`X_i`$ 表示回答 $`i`$ 是否成功，$`X_1,\ldots,X_n`$ 独立服从 $`\mathrm{Bernoulli}(p)`$。对于大小为 $`k`$ 的索引集合 $`S`$，全失败指示量为

```math
I_S=\prod_{i\in S}(1-X_i),\qquad
\mathbb E[I_S]=(1-p)^k.
```

对全部 $`\binom nk`$ 个子集的 $`I_S`$ 取平均，其观测值恰好为 $`\binom{n-c}{k}/\binom nk`$。由期望的线性性，式（21.11）的期望为 $`1-(1-p)^k`$。这些子集存在重叠，但均值计算无需*子集之间*独立；原始生成结果的独立性提供了乘积期望。

如果输出来自分支相互约束的搜索、跨样本去重、不断变化的策略，或成功后即停止的过程，上述解释可能失效。组合式仍描述观测候选集合的子集覆盖率，但不会自动保持为 $`k`$ 次新独立生成的无偏估计。

**算例 21.1。** 当 $`n=10`$、$`c=2`$、$`k=3`$ 时，式（21.11）得到 $`1-56/120\approx0.5333`$。将经验成功概率 $`0.2`$ 代入式（21.10），得到 $`0.488`$。这是两个不同的有限样本估计器。

各题的成功概率也不同。应逐题计算指标，再取平均。假设一半题总能成功，另一半总会失败，平均 pass@1 和平均 pass@2 都是 0.5。将平均单次成功概率代入式（21.10），会错误地得到 pass@2 为 0.75。

<a id="chapter-21--2172-成功率需要指定预算"></a>

### 21.7.2 成功率需要指定预算

记录每题生成次数、生成 token 数、工具调用数、验证器成本、超时和总耗时。不同控制方式回答不同问题。

| 控制量 | 回答的问题 |
|---|---|
| 每题样本数 | 相同尝试次数下，成功率是多少？ |
| 生成 token 总数 | 相同输出预算内，能达到什么质量？ |
| 总 FLOPs | 计算使用效率如何？适用时须包括生成、训练和奖励评估。 |
| 实际耗时与硬件 | 完整训练系统的时间效率如何？ |
| 部署延迟或成本 | 在预定运行预算内，可以获得什么答案质量？ |

训练计算与推理计算应分别报告。额外推理投入会改变比较，搜索也消耗资源。Snell 等人在特定模型和任务条件下研究了测试时计算的明确分配；这些结果支持考虑预算的比较，不能推出测试时计算总能替代模型扩大的普遍结论。[2]

<a id="chapter-21--2173-训练奖励验证与泛化"></a>

### 21.7.3 训练奖励、验证与泛化

策略可能利用训练奖励模型或验证器的弱点。独立评估应检查：是否与训练数据完全或近似重复，验证器是否覆盖任务要求，以及是否不当地删除超时或格式失败。第 17 章给出了验证器误差改变优化方向的明确例子。

按作用区分训练、验证和最终测试数据。与第 20 章一样，使用验证数据选择检查点、提示、解码预算、超参数和下一轮训练。随后冻结选定模型与推理协议，再评估最终测试集。一旦测试结果影响这些选择，该数据集就参与了模型选择，不再提供未经使用的最终评估。即使样本从未进入梯度更新，反复选择也可能偏向恰好在有限评估样本上得分较高的配置。Cawley 和 Talbot 分析了这一选择偏差来源。[9] 应将选择流程及其预算与最终测试结果一同报告。

比较模型时，应尽可能使用相同测试题和一致推理协议。保留每道题上两个模型的结果，分析配对差值。重复生成测量生成波动；研究训练引起的波动，则需要多个独立训练运行。这是两种不同的不确定性来源。Agarwal 等人在深度 RL 评估分析中，也强调报告有限评估数据和训练运行所带来的不确定性。[8]

按题目进行 bootstrap 时，应将每道题及其全部生成结果一起重采样。把每次生成当作独立新题，会丢弃这些输出共享的难度信息。报告区间时，要说明它表示的是抽样题目、生成答案，还是训练种子的变化。Bootstrap 是通用估计方法，采样单位的选择必须服从所问的问题。[7]

**算例 21.2：配对比较。** 在 100 道共同题目上，两个模型都答对 60 题，只有 A 答对 10 题，只有 B 答对 20 题，剩余 10 题都答错。A、B 的成功率为 0.70、0.80，差为 0.10。定义

```math
d_x=\mathbf1\{\text{B succeeds on }x\}
-\mathbf1\{\text{A succeeds on }x\}.
```

共有 20 个值为 $`1`$，10 个值为 $`-1`$，70 个值为 $`0`$。配对题目 bootstrap 重采样完整题目记录，再计算 $`\bar d`$，不应独立重采样 A、B 的结果。保留配对关系，就保留了哪些题对两个模型都容易，以及哪些题只有一个模型能解的信息。如果测试题全部固定，而问题关注重复生成的波动，就需要新生成结果或明确的生成模型。题目 bootstrap 处理的是另一种不确定性来源。

<a id="chapter-21--2174-开放式回答偏好胜率测量什么"></a>

### 21.7.4 开放式回答：偏好胜率测量什么？

对于解释或助手对话，可能没有可执行的正确答案判定条件。一种有用的评估方式，是比较同一留出提示下的两个回答，隐藏模型身份，随机排列展示顺序，再请独立评判者按声明的评分准则判断。InstructGPT 评估人类对输出的偏好，其结果以采用的提示分布和标注者分布为条件。[10] 人类评判与 AI 评判都需要明确的评估协议。

令 $`N`$ 为提示级比较次数，$`W`$ 为新策略获胜次数，$`T`$ 为平局次数。按平局折半计分的得分为

```math
\widehat w=\frac{W+\tfrac12T}{N}.
\qquad\text{(21.12)}
```

100 个提示中有 55 胜、20 平、25 负时，$`\widehat w=0.65`$。它是在选定评分准则与平局约定下的分数，不能解释为每条陈述有 65% 的概率真实。如果多名评判者评价同一个提示，应先明确如何汇集判断，并在估计不确定性时仍以该提示为聚类单位。应报告平局率和一致程度，避免将分歧隐藏在一个平均值中。

AI 评判器还需要记录模型及版本、评分准则、可见证据、解码设置和答案顺序协议。第 12 章解释了生成式评判器可以检查推理或执行工具，但这些能力并不能使评估自动独立或无误。已有研究记录了 LLM 评判器的位置、冗长偏好和自我偏好偏差。[11] 反转答案顺序，并对分层抽取的样本开展人工审核，有助于发现这些影响。小规模审核未发现偏差，无法证明它在所有任务上都可靠。

**评分准则示例。** 在网格任务中，分别评价：（i）到达终点；（ii）遵守封闭格子约束；（iii）准确报告工具使用情况。假设一个回答得到 $`(1,0,1)`$，算术平均为 $`2/3`$，而要求同时满足三项条件的任务定义会给零分。对准则取平均，改变了预定目标。除总体偏好、成本、拒绝行为和任务完成情况外，也应单独呈现关键失败。单个标量不能仅凭其定义就代表所有这些维度上的优势。

<a id="chapter-21--2175-奖励模型需要三种不同评估"></a>

### 21.7.5 奖励模型需要三种不同评估

奖励模型可以正确分类已存储的偏好对，同时仍无法很好地排序新生成候选。用它优化策略，又会改变它随后看到的回答。RewardBench 2 明确研究了静态奖励模型评估与候选选择、RLHF 训练之间的关系；报告中的相关性属于经验结果，并非保证。[12] 下列三层协议使这些区别可以被检验。

| 评估 | 固定输入与测量结果 | 单独无法证明的内容 |
|---|---|---|
| 留出反馈预测 | 未见过的比较或评分标签；一致性、声称输出概率时的校准，以及分领域错误 | 对这一数据分布以外输出的可靠性 |
| 候选选择 | 固定候选集、生成器和采样预算；独立评估选中答案的质量 | 用 RL 改变生成器之后的质量 |
| 策略优化 | 匹配起始策略、任务混合、更新预算和停止规则；跨检查点独立评估输出 | 对不同策略、任务或预算的普遍优势 |

例如，在改变策略之前，先让奖励模型 A、B 在*相同*候选集上比较。然后分别使用二者提供的奖励，从同一初始策略开始训练，同时明确生成和评分预算，并用单独流程评估。如果 A 赢得静态分类测试，却在优化后落后，应调查策略发现了哪些高奖励失败，不能通过删除这些输出来“修复”测试。

独立评估必须提供超出训练分数的信息。只是给训练评判器改名，同时保留相同的准则、数据和盲点，难以提供这种信息。有用的补充检查包括：对策略隐藏的可执行测试、对采样输出的人类评估、直接检查生成产物，以及训练验证器未测量的要求。这是建议的评估设计，并不声称某个官方模型使用了全部检查。

智能体任务使这种区别尤其具体。智能体可能改动产物、测试过程或可访问的评分文件。应核验所要求的最终状态，以及测量过程的完整性，再分别归类任务失败、工具失败和评估器失败。Anthropic 的奖励投机研究，通过修改训练条件调查这些风险；其发现不能证明每个已发布的 Claude 检查点都具有相同行为。[13]

    冻结策略检查点、任务划分、候选预算和评估准则。
    保留全部尝试，包括格式错误输出和运行失败。
    用训练奖励与独立结果评估流程为候选评分。
    按领域检查分歧和高奖励失败。
    在匹配预算下比较选中答案和后训练策略。
    用验证集上的分歧修订训练，保持最终测试结果不参与这些选择。

对于多领域或多教师训练，除加权总指标外，还应检查每个领域和推理投入级别。否则，提高简单任务权重可能掩盖困难领域的退步。第 20 章的任务权重，也是解释评估结果的一部分。

<a id="chapter-21--2176-智能体重复成功与环境可复现性"></a>

### 21.7.6 智能体重复成功与环境可复现性

候选覆盖与重复执行可靠性回答不同问题。在相互独立、配置相同、成功概率为 $`p`$ 的尝试下，$`k`$ 次中至少一次成功的概率为 $`1-(1-p)^k`$，而*全部* $`k`$ 次都成功的概率为

```math
P(\text{all }k\text{ attempts succeed})=p^k.
\qquad\text{(21.13)}
```

当 $`p=0.8`$、$`k=5`$ 时，二者分别为 $`0.99968`$ 和 $`0.32768`$。重视重复可靠执行时，第二个量很有用。任务具有异质性时，应先计算每项任务的统计量，再平均；$`(\mathbb E p)^k`$ 通常不同于 $`\mathbb E[p^k]`$。共享缓存、自适应重试或不断变化的外部服务，也会使简单独立模型失效。

记录环境快照、工具接口定义、初始文件和状态、重置过程、可能使用的用户模拟器，以及智能体运行框架。比较产生的产物与动作轨迹，不能只看最终文本。同时报告轮数、生成 token 数、延迟、超时率，以及基础设施调用失败的处理方式。训练中的部分轨迹不会自动成为评估中的失败任务；部署期限则可以是真实终止条件。

测量行为波动时，应在固定任务与环境配置上重复生成。测量对任务条件的稳健性时，应按声明的方式改变环境，并将这种变化保留在采样单位中。最后，训练系统改进应通过达到指定独立质量水平所需的时间与总资源来评价，从而连接第 19 章的系统分析与本章的评估设计。

<a id="chapter-21--218-复杂度逐步增加的课程项目"></a>

## 21.8 复杂度逐步增加的课程项目

以下是建议的扩展，尚未作为配套有限候选实验的一部分运行。

<a id="chapter-21--第一阶段可枚举模型"></a>

### 第一阶段：可枚举模型

从三个回答开始，改变奖励、参考概率、$`\beta`$、偏好噪声和比较图。确定闭式 KL 最优解、总体 DPO 最优解与有限样本解何时一致。这个阶段识别目标本身的变化。

<a id="chapter-21--第二阶段完整-token-前缀树"></a>

### 第二阶段：完整 token 前缀树

允许更长的 `R/D/L/U/STOP` 命令串，由每个前缀处的 softmax 生成。先为各前缀采用独立参数，再引入参数共享。比较回答级 REINFORCE、RLOO 和 token 级价值基线，记录真实期望梯度、方差、成功率和终止分布。

<a id="chapter-21--第三阶段部分可观测交互"></a>

### 第三阶段：部分可观测交互

加入第 18 章的隐藏障碍和查询动作。记录工具成本、查询频率，以及收到观测后的动作。有意将工具观测计为策略动作，或将采集截止当作终止，构造能够预先确定错误影响的负对照。

<a id="chapter-21--第四阶段真实的小型语言模型"></a>

### 第四阶段：真实的小型语言模型

在引入小型自回归模型时，固定训练数据、验证器、预算和评估协议。新增问题包括分词、格式漂移、长回答、从错误前缀泛化，以及训练与推理的数值差异。按照第 19 章的讨论，记录行为概率与模型版本。

<a id="chapter-21--算法-211可解释的算法比较"></a>

### 算法 21.1：可解释的算法比较

```text
固定训练、验证和最终测试集划分、初始化、奖励/验证器、
参考策略和总预算。
选择只改变一种机制的比较，例如是否除以回答长度。
为两种条件记录相同的采样、更新和评估字段。
用小例子预测加权方式的变化。
使用验证结果选择模型与协议，记录选择预算。
冻结选定模型和协议，再在最终测试集上比较。
报告均值、波动、成本和异常轨迹。
检查改进在独立验证和固定预算下是否仍然存在。
将结论限定在实际测试的模型、任务和采样条件内。
```

<a id="chapter-21--219-问答"></a>

## 21.9 问答

**问：如果小例子不能代表真实模型，它有什么价值？**

独立已知的答案有助于识别符号错误、归一化变化、估计器偏差和梯度路径。真实模型实验回答泛化与效率问题。每项实验为自身的问题提供证据。

**问：图中 DPO 与策略梯度到达同一点，它们是否总等价？**

实验有意满足总体 Bradley–Terry 偏好、完整比较覆盖和可实现策略。第 14 章解释了这些假设不成立时的差异。图中验证的是有条件的结果。

**问：零方差 GRPO 组的奖励优势为零，可以不把它计入计算预算吗？**

生成与验证已经消耗资源。零奖励优势移除了该组的奖励策略项；KL 正则化或其他辅助项仍可能贡献梯度。筛选可能提高每次保留更新的信息量，但效率比较也必须计算被丢弃的组。

**问：pass@64 提高而 pass@1 下降，模型是否有改进？**

候选覆盖与单次采样质量发生了不同变化。这种变化是否满足任务要求，取决于部署预算和可靠选择器是否可用。应同时报告两项指标和选择过程。

<a id="chapter-21--2110-习题与解答"></a>

## 21.10 习题与解答

**习题 21.1。** 给实验一中的每个奖励加 100，闭式最优解是否改变？如果每个奖励乘 100，而 $`\beta`$ 保持固定，会怎样？

**解答。** 加常数会给每个未归一化策略权重引入相同乘数，因此归一化时抵消。乘 100 会提高奖励相对于 KL 的强度，使策略更集中。如果同时将 $`\beta`$ 乘 100，$`R_i/\beta`$ 保持不变，就会恢复相同最优解。

**习题 21.2。** 为什么有限差分检查应避开 PPO 裁剪的折点？

**解答。** 折点处可能没有唯一的普通导数，左右差分可能经过不同分支。应先检查各光滑区域内部的导数，再分别检查边界函数值，以及所选导数或广义梯度约定。

**习题 21.3。** 当 $`n=5`$、$`c=1`$、$`k=2`$ 时，计算式（21.11）。

**解答。** 结果为 $`1-\binom42/\binom52=1-6/10=0.4`$。

**习题 21.4。** 某算法每次优化器更新的耗时减少 20%，但要获得相同数量的可用组，需要生成两倍回答。总训练一定更快吗？

**解答。** 不一定。应计算生成、验证、优化、等待和重试的成本，并考虑哪些操作会重叠。只报告优化器更新时间，可能遗漏主导成本。

**习题 21.5。** 从有限候选实验中删除所有涉及 $`y_C`$ 的偏好比较，还能唯一确定其相对概率吗？

**解答。** $`y_A`$ 与 $`y_B`$ 之间的比较约束二者的对数概率比，却无法识别这个连通分量相对于 $`y_C`$ 的总概率。需要比较图连通或额外约束。

<a id="chapter-21--参考文献"></a>

## 参考文献

三个候选的计算、估计器枚举、边界例子、pass@k 解释和配对比较例子，均为本补充教材的教学分析。数值结论对应随附代码与数据，不对应所引论文的大模型实验。原始脚本检查记录于 2026-12-13；基于采用证据的修订及新增评估例子核查于 2026-12-14（Australia/Sydney）。

1. Mark Chen 等。**Evaluating Large Language Models Trained on Code.** arXiv:2107.03374v2，2021 年 7 月 14 日。第 2 节引入组合式 pass@k 估计器。[论文](https://arxiv.org/abs/2107.03374v2)。
2. Charlie Snell、Jaehoon Lee、Kelvin Xu、Aviral Kumar。**Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.** arXiv:2408.03314v1，2024 年 8 月 6 日。讨论明确实验条件下的测试时计算分配，以及与扩大模型的比较。[论文](https://arxiv.org/html/2408.03314v1)。
3. Rafael Rafailov 等。**Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** NeurIPS 2023；arXiv:2305.18290v3，2024 年 7 月 29 日。讨论奖励与策略的变换及偏好目标；相关假设见第 14 章。[论文](https://arxiv.org/abs/2305.18290v3)。
4. John Schulman 等。**High-Dimensional Continuous Control Using Generalized Advantage Estimation.** ICLR 2016；arXiv:1506.02438v6，2018 年 10 月 20 日。讨论 GAE 估计器和基于价值的时序差分构造。[论文](https://arxiv.org/abs/1506.02438v6)。
5. Lasse Espeholt 等。**IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018，PMLR 80:1407–1416。第 4 节定义 V-trace；固定点分析识别了截断重要性权重的影响。[会议论文集](https://proceedings.mlr.press/v80/espeholt18a.html)。
6. 本补充教材的实验实现：[toy_text_grid.py](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/toy_text_grid.py)；完整数值结果：[report.json](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/report.json)；优化序列：[training.csv](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/training.csv)。
7. Bradley Efron。**Bootstrap Methods: Another Look at the Jackknife.** *The Annals of Statistics* 7(1):1–26，1979 年。Bootstrap 估计的原始论文。本章采用配对题目记录，是教材针对指定采样单位的应用。[出版页面](https://doi.org/10.1214/aos/1176344552)。
8. Rishabh Agarwal、Max Schwarzer、Pablo Samuel Castro、Aaron Courville、Marc G. Bellemare。**Deep Reinforcement Learning at the Edge of the Statistical Precipice.** NeurIPS 2021；arXiv:2108.13264v4，2022 年 1 月 5 日。讨论有限训练运行下的不确定性报告与评估。[论文](https://arxiv.org/abs/2108.13264v4)。
9. Gavin C. Cawley、Nicola L. C. Talbot。**On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.** *Journal of Machine Learning Research* 11(70):2079–2107，2010 年。第 4—5 节分析对模型选择准则的过拟合及其评估偏差。[出版页面](https://www.jmlr.org/papers/v11/cawley10a.html)；[论文](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)。

10. Long Ouyang 等。**Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022。第 3—4 节描述训练、提示/标注者分布，以及留出数据上的人类评估。[会议论文集](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html)。
11. Lianmin Zheng 等。**Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023 Datasets and Benchmarks。论文检查位置、冗长偏好和自我偏好偏差（self-enhancement bias），以及与人类判断的一致性。[会议论文集](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)。
12. Saumya Malik 等。**RewardBench 2: Advancing Reward Model Evaluation.** ICLR 2026；arXiv:2506.01937。评估测试设置中奖励模型的准确率，以及它与 best-of-N 选择、PPO 训练的关系。[会议论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html)；[论文](https://arxiv.org/abs/2506.01937)。
13. Anthropic。**Natural Emergent Misalignment from Reward Hacking.** 官方研究文章，2025 年 11 月 21 日；**Training a Misaligned Reward Seeker.** 官方研究报告，2026 年。这些研究对存在漏洞的环境实施干预，并非描述所有部署模型都具有相同行为。[2025 年文章](https://www.anthropic.com/research/emergent-misalignment-reward-hacking)；[2026 年报告](https://alignment.anthropic.com/2026/reward-seeker/)。

---

[上一章：预训练、自训练、强化学习与蒸馏](#chapter-20) · [目录](#contents)

---

<a id="notation"></a>

<a id="notation--附录-a统一符号与术语"></a>

# 附录 A：统一符号与术语

本附录统一第 11—21 章的约定。比较不同章节的公式前，请先阅读 A.1 和 A.5 节。同一个熟悉的符号在其他论文中可能表示不同的量，因此应以采样分布和目标函数的定义为准。

<a id="notation--a1-从原书到本补充教材"></a>

## A.1 从原书到本补充教材

原书通常用 $`r_{t+1}`$ 表示执行动作 $`a_t`$ 后观察到的奖励。本教材将同一个奖励记为 $`r_t`$。这只改变下标约定，不改变决策过程。除非另有说明，语言生成采用有限时域，并取 $`\gamma=1`$。

回答长度 $`T`$ 统计策略实际生成的动作。实际生成的 EOS 或 `STOP` 算一个动作，padding 不计入。如果采集达到长度上限时尚未生成 EOS，记录的结果就是截断前缀；不能事后补入 EOS 及其概率。

| 符号 | 含义 | 限定条件 |
|---|---|---|
| $`x\sim\mathcal D`$ | 输入或任务 | 改变任务分布就会改变目标。 |
| $`y=(a_1,\ldots,a_T)`$ | 回答或记录下来的生成结果 | $`T`$ 可以是随机变量；实际生成的 EOS 是动作。 |
| $`d_{\theta,t}(s\mid x)`$ | $`P_\theta(T\ge t,s_t=s\mid x)`$ | 未结束前缀上的权重，其总质量为 $`P_\theta(T\ge t\mid x)`$，不一定等于 1。 |
| $`H`$、$`H_t`$ | 最大生成预算和已记录的后缀长度 | 有限 GAE 中，$`H_t=T-t+1`$ 统计从 $`t`$ 到记录终点的动作数，不一定等于尚未使用的生成预算。 |
| $`s_t=(x,a_{\lt t})`$ | 无外部反馈时的 token 生成状态 | 有限预算可由状态和时间确定；交互过程还需包含观测与历史。 |
| $`\pi_\theta`$ | 当前正在优化的策略 | 用概率模型表示策略。 |
| $`\pi_{\mathrm{old}}`$ | 一轮优化期间冻结的旧策略快照 | 与正则化参考策略承担不同作用。 |
| $`\pi_{\mathrm{ref}}`$ | 用于正则化的参考策略 | 通常固定；如需更新，必须说明规则。 |
| $`\mu`$ | 实际用于生成数据的行为分布 | 包含温度、采样截断以及已记录的版本变化。 |
| $`R(x,y)`$ | 完整回答的任务奖励 | 可来自规则、环境或学习得到的模型。 |
| $`r_t`$ | 当前动作之后的奖励 | 可包含任务奖励、成本或正则项。 |
| $`G_t`$ | 从动作 $`t`$ 开始的折扣回报 | $`G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k`$。 |
| $`V_\phi(s)`$ | 学习得到的价值估计 | 价值估计器与奖励模型执行不同任务。 |
| $`Q^\pi(s,a)`$ | 动作价值 | 执行 $`a`$ 后继续遵循 $`\pi`$ 的期望回报。 |
| $`A^\pi(s,a)`$ | 真实优势 | $`Q^\pi(s,a)-V^\pi(s)`$。 |
| $`\widehat A`$ | 估计优势或更新系数 | 标准化的组分数不一定估计真实优势。 |
| $`r_\psi(x,y)`$ | 学习得到的奖励模型 | 预测反馈信号，不一定衡量真实任务目标。 |
| $`\beta`$ | KL 系数或隐式奖励尺度 | 具体作用取决于目标函数。 |
| $`\lambda`$ | GAE 的迹参数 | 其他局部用法会单独定义。 |
| $`K`$ | 每个输入生成的回答数 | 即组大小。 |
| $`B`$ | 一个 batch 中的输入数或回答数 | 每个公式会说明统计单位。 |
| $`\rho_t`$ | token 比率 $`\pi_\theta/\pi_{\mathrm{old}}`$ | 用于 PPO、GRPO 的局部替代目标。 |
| $`\varrho_t`$ | 相对实际行为分布的比率 $`\pi_\theta/\mu`$ | 第 19 章使用。 |
| $`w`$ | 回答或轨迹的重要性权重 | 在同一环境中，等于各动作概率比率的乘积。 |
| $`q_i=w_i^{1/T_i}`$ | GSPO 的几何平均比率 | 通常不是精确的重要性权重。 |
| $`q^\mu(s)`$ | 固定续写策略从前缀 $`s`$ 出发的成功概率 | 第 17 章的局部记号，与 GSPO 的 $`q_i`$ 不同。 |
| $`p_E`$ | 固定策略分析中保留候选组的概率 | 第 16 章使用，与时域 $`H`$ 不同。 |
| $`\epsilon`$ | 裁剪参数 | 与数值稳定常数不同。 |
| $`\varepsilon_{\mathrm{num}}`$ | 避免除零的小常数 | 不能凭空产生缺失的任务学习信号。 |
| $`\mathrm{sg}`$ | 停止梯度算子 | 保持数值不变，改变求导路径。 |

对于一个已记录的结果，回答概率等于各实际采样动作的概率乘积：

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
```

平均 token 对数概率是另一个量，显式包含 $`1/T`$ 因子。对该平均值取指数，得到条件概率的几何平均；它通常不能定义回答空间上的归一化分布。

<a id="notation--目标估计器与更新"></a>

### 目标、估计器与更新

理解书中每个算法时，都应回答三个问题：优化的是哪个总体量？样本来自什么分布？实际对哪个样本表达式求导？

例如，一个非负样本表达式在指定分布下可能具有正确的 KL 期望值。但在冻结的 batch 上对它求导，不会自动得到总体 KL 的全导数，因为采样分布也可能依赖策略。第 12、15 章会显式推导相关项。

<a id="notation--a2-多轮交互"></a>

## A.2 多轮交互

| 符号 | 含义 |
|---|---|
| $`z_j`$ | 完整环境状态，可能包含隐藏信息 |
| $`h_j`$ | 第 $`j`$ 轮之前的可见历史，包括过去的动作、观测和已观察到的奖励 |
| $`c_j=C(h_j)`$ | 实际提供给模型的上下文；固定映射 $`C`$ 可以截断或概括历史 |
| $`u_j`$ | 模型在一轮中生成的回答或工具动作 |
| $`o_j`$ | 环境观测或工具返回结果 |
| $`j`$ | 交互轮次下标 |
| $`n_j`$ | 半马尔可夫讨论中，第 $`j`$ 轮动作占用的基本时间步数 |
| $`d_j`$ | 第 $`j`$ 轮动作后回合是否真正终止的指示量 |
| $`t`$ | token 下标，或在明确指定粒度下的决策下标 |
| $`\tau`$ | 完整交互轨迹 |

工具结果由环境产生。其 token 通常不向该轨迹的策略更新贡献对数概率，不过后续模型动作可以以这些 token 为条件。模型上下文可能同时包含动作、观测、用户输入和模板文本；这些内容的来源决定训练掩码。

即使环境部分可观测，完整的可见历史仍可支持基于历史的决策过程。截断后的上下文不一定保留历史中的全部信息。第 18 章会区分推导所用的历史与实际提供给策略或 critic 的信息。

<a id="notation--a3-缩写描述训练过程的不同部分"></a>

## A.3 缩写描述训练过程的不同部分

| 缩写 | 全称 | 描述的对象 |
|---|---|---|
| NTP | Next-token prediction，下一 token 预测 | 预测任务，通常用最大似然训练 |
| SFT | Supervised fine-tuning，监督微调 | 监督训练阶段或更新过程 |
| RLHF | Reinforcement learning from human feedback，基于人类反馈的强化学习 | 反馈来源及一类训练流程 |
| RLAIF | Reinforcement learning from AI feedback，基于 AI 反馈的强化学习 | 反馈来源 |
| RLVR | Reinforcement learning with verifiable rewards，基于可验证奖励的强化学习 | 奖励的构造方式 |
| RM | Reward model，奖励模型 | 学习得到的评分模型 |
| ORM / PRM | Outcome / process reward model，结果／过程奖励模型 | 结果层面或步骤层面的反馈 |
| GAE | Generalized advantage estimation，广义优势估计 | 优势估计器 |
| PPO | Proximal policy optimization，近端策略优化 | 一类策略优化算法 |
| GRPO | Group relative policy optimization，组相对策略优化 | 基于组的策略优化方法 |
| DPO | Direct preference optimization，直接偏好优化 | 偏好学习目标与更新方法 |
| IS | Importance sampling，重要性采样 | 改变期望中所用分布的方法 |
| GRM | Generative reward model，生成式奖励模型 | 先生成评估过程，再给出分数或比较结果 |
| OPD / MOPD | On-policy / multi-teacher on-policy distillation，同策略／多教师同策略蒸馏 | 在学生生成的前缀上接受教师监督，可用于整合专家能力 |
| PARL | Parallel-agent reinforcement learning，并行智能体强化学习 | 已披露的一种冻结执行智能体、训练调度智能体的配方，见第 18 章 |
| KD / GKD | Knowledge distillation / generalized knowledge distillation，知识蒸馏／广义知识蒸馏 | 学习教师的输出或分布 |
| RPT | Reinforcement Pre-Training | 附录 E 的一项选读研究方案 |
| RLP | Reinforcement as a Pretraining Objective | 附录 E 的另一项选读研究方案 |

例如，“使用 AI 标签的在线 DPO”同时说明了反馈来源、数据刷新过程和优化损失。仅凭 RLAIF 这个标签，还无法确定训练是否使用显式奖励模型或 PPO。

<a id="notation--a4-需要谨慎使用的术语"></a>

## A.4 需要谨慎使用的术语

**On-policy（同策略）。** 应说明目标策略，以及该术语描述的是数据采集还是梯度估计器。温度缩放和 top $`p`$ 采样可能使实际行为分布偏离原始模型分布。

**Offline（离线）。** 通常指数据集固定。在离线比较数据上拟合偏好损失，与离策略价值学习，处理的是不同的估计问题。

**Baseline（基线）。** 可以指用于减小方差的函数、参考分数，也可以指实验中的比较方法。它们的数学作用不同。

基线精确消去的一个充分条件是：给定状态后，拟合得到的基线与被评分动作条件独立。即使预测器只接收状态，其拟合数据也可能使它依赖该动作。停止梯度只会切断自动微分路径，不能消除统计依赖。第 15、18 章讨论独立样本与冻结的基线估计。

**梯度方向。** 奖励目标取最大值，训练损失通常取最小值。如果 $`\widehat g`$ 是上升方向，相应的策略梯度损失满足 $`\nabla\widehat{\mathcal L}_{\mathrm{PG}}=-\widehat g`$。第 13 章用 $`L^{\mathrm{sur}}`$ 和 $`L^{\mathrm{clip}}`$ 表示某些需要最大化的目标。仅凭字母不能判断更新符号。

**无偏。** 必须说明被估计的量、全部随机性来源，以及计算期望时的参数值。固定标量倍数、随机分母和裁剪会产生不同影响。

**等价。** 最优解相同、某一点的梯度相同，以及训练轨迹相同，是三个不同的主张。DPO 与正则化强化学习的关系，需要明确偏好、支持集、表达能力及优化条件。

**终止与截断。** 任务真正终止时，后继价值为零。在采集窗口边界处，未来仍可能存在回报。如果预算上限本身属于任务的终止规则，就应始终遵循该任务定义。

**SAPO。** 本版指第 16 章的 Soft Adaptive Policy Optimization。其他论文可能用同一缩写表示不同方法；解释算法前应核对完整标题与来源。

<a id="notation--a5-贯穿网格算例如何变化"></a>

## A.5 贯穿网格算例如何变化

各章共用坐标与命令，但有时会改变奖励或候选集合，以单独考察一个数学问题。行号向下递增，列号向右递增。起点为 $`(0,0)`$，终点为 $`(1,1)`$。命令包括 `R`、`D`、`L`、`U` 和 `STOP`。尝试越界时，位置保持不变。

| 位置 | 回答或动作空间 | 奖励与反馈 | 保留的设定 |
|---|---|---|---|
| 第 11 章；第 15 章开头的基线分析；第 21 章的基线实验 | $`y_A=`$ `R D STOP`、$`y_B=`$ `D R STOP`、$`y_C=`$ `R STOP` | 成功指示量 $`(1,1,0)`$ | 无隐藏障碍；起点与终点固定 |
| 第 12—14 章；第 15 章的双样本标准化反例；第 21 章的正则化实验 | 相同的三个回答，或等价的前缀树 | 路线偏好分数 $`(2,1,0)`$，与成功指标分别记录 | 参考概率 $`(0.5,0.25,0.25)`$ |
| 第 13 章的 GAE 算例 | `R D STOP`，共三个实际动作 | 终止奖励为 2；使用示意性的价值预测 | 不折扣；终止后的后继价值为零 |
| 第 16 章的长度与比率算例 | 显式扩大的命令串空间，允许绕行 | 长度算例中优势固定；比率算例另行给出有效的新条件概率 | 保留边界行为；长度包含实际生成的 `STOP` |
| 第 17 章的探索与过程反馈 | 每小节指定续写空间或候选集合 | 成功验证、过程标签或势函数 | 每项新的反馈假设均在局部说明 |
| 第 18 章的工具算例 | 查询工具，或在两条路线中选择 | 一个中间格随机受阻；查询成本为 0.1 | 原有起点、终点和两条基本路线 |
| 第 20 章的筛选算例 | 原有三个回答，按成功与否接受 | 条件接受分布 $`(2/3,1/3,0)`$ | 旧概率 $`(0.5,0.25,0.25)`$ |

第 19 章还用双动作分布单独说明重要性采样。这些概率不应代入第 11 章的固定前缀树。不同小节中的示意价值、优势和比率，不一定来自同一个训练 checkpoint。

<a id="notation--a6-跨章学习时应核对的连接"></a>

## A.6 跨章学习时应核对的连接

1. 第 11 章把回答概率分解为乘积。后文出现的 $`1/T`$ 平均会改变权重，不属于该概率恒等式。
2. 第 12 章的正则化 KL 与第 13 章的信赖域 KL 作用不同，方向也可能不同。应识别两个分布以及期望所用的测度。
3. 第 13 章的语言生成主线采用 $`\gamma=1`$。带折扣的起始状态目标需要相应的外层时间权重。第 18 章的轮次折扣与 token 折扣也需要分别定义。
4. 第 15 章关于 RLOO 无偏性的结论，假设样本在固定策略下条件独立。第 16 章引入的标准化、裁剪或筛选必须分别分析。
5. 第 19 章的精确轨迹重要性采样允许使用逐步记录的行为概率。标准 V-trace 不动点结论另有自己的假设。
6. 第 20 章的筛选、蒸馏和强化学习可以使用相关数据，但各自的目标、采样分布和求导路径仍需分别定义。

[中文目录](#contents) · [算法定位速查](#algorithms)

---

<a id="algorithms"></a>

<a id="algorithms--附录-b训练机制与实现阅读指南"></a>

# 附录 B：训练机制与实现阅读指南

本附录索引各章的数学内容。选择算法前，应先确定可获得的反馈、优化目标和采样预算；方法名称不能完整规定这三项。下表描述核心数学形式，实际实现可以叠加其他组件。

**核心**指被广泛采用的机制，或解释这些机制所必需的前置知识。**代表性**指已在重要模型中披露、但采用范围较窄的训练配方。**选读**指研究比较或更深入的经典分析，其具体采用情况尚未在本次调研的模型中得到确认。这些分类用于安排课程，不代表数学有效性的高低。依据见[采用情况审查](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/coverage-and-literature-audit-2026-12-14.md)和[模型训练证据清单](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/model-training-evidence-2026-12-14.md)。

<a id="algorithms--b1-训练机制与实现案例"></a>

## B.1 训练机制与实现案例

表中同时列出核心机制、代表性模型配方和选读比较，后文的阅读优先级进一步区分其作用。

| 方法 | 主要反馈 | 学习信号 | 主要假设或选择 | 章节 |
|---|---|---|---|---|
| NTP / SFT | 数据中的目标 token | 交叉熵 | 数据前缀、掩码和样本权重 | [11](#chapter-11) |
| Bradley–Terry 奖励模型 | 成对回答偏好 | 奖励差的 logistic 似然 | 奖励加性偏移的不可识别性与分布偏移 | [12](#chapter-12) |
| KL 正则化策略优化 | 标量奖励 | 期望奖励减去 KL | 参考策略支持集及奖励／KL 的相对尺度 | [12](#chapter-12) |
| Soft Bellman 方程 | 逐步奖励 | 参考分布加权的 log-sum-exp | 充分状态、终止与折扣 | [12](#chapter-12) |
| GAE | 奖励与价值预测 | TD 残差的加权和 | 自举误差、$`\lambda`$ 与终止条件 | [13](#chapter-13) |
| TRPO | 优势 | 信赖域内的替代目标优化 | KL 方向与近似约束 | [13](#chapter-13) |
| PPO | 优势 | 按优势符号处理的局部比率裁剪 | 旧状态分布；裁剪不提供硬性 KL 保证 | [13](#chapter-13) |
| DPO | 偏好／非偏好回答对 | 隐式奖励差的 logistic 损失 | 偏好模型、比较覆盖与参考策略 | [14](#chapter-14) |
| 迭代／在线偏好优化 | 新生成回答的比较 | 在本次更新固定的数据上计算偏好损失 | 在线采集本身不会产生 REINFORCE 梯度 | [14](#chapter-14) |
| REINFORCE | 标量回报 | 得分函数乘以回报 | 方差与完整回答概率 | [11](#chapter-11)、[15](#chapter-15) |
| RLOO | 同一输入的多个回报 | 留一基线 | 条件独立性、组大小与采样快照 | [15](#chapter-15) |
| GRPO | 组内回报 | 标准化组系数与裁剪 | 难度／长度加权、恒定奖励组及 KL | [15](#chapter-15) |
| 归一化分析（Dr. GRPO 案例） | 组内回报 | 去掉长度和组内标准差归一化 | 仍需考虑包含自身样本的均值所产生的缩放及裁剪 | [16](#chapter-16) |
| DAPO | 正确性与长度反馈 | 非对称裁剪和 token 聚合 | 动态采样、长回答与采集成本 | [16](#chapter-16) |
| GSPO | 组内回报 | 回答级几何比率与裁剪 | 几何比率不构成精确的轨迹重要性采样 | [16](#chapter-16) |
| CISPO | 组内回报 | 经裁剪并停止梯度的权重乘以对数概率 | 梯度行为与 PPO 的平坦区间不同 | [16](#chapter-16) |
| Soft Adaptive Policy Optimization | 组内回报 | 依赖概率比率的平滑梯度衰减 | 温度、长度权重与局部近似 | [16](#chapter-16) |
| RLVR | 基于规则或执行的验证 | 可验证任务奖励 | 假阳性与可被利用的验证器 | [17](#chapter-17) |
| 过程奖励／奖励塑形 | 步骤反馈或势函数 | 修改逐步回报 | 策略不变性需要条件，包括终止势函数条件 | [17](#chapter-17) |
| Best-of-N / MCTS / PUCT | 候选或过程分数 | 推理时搜索与选择 | 用固定模型搜索不会更新模型参数 | [17](#chapter-17)、[20](#chapter-20) |
| 多轮策略训练 | 环境奖励与成本 | 轨迹回报与轮次优势 | 部分可观测、工具掩码和压缩历史 | [18](#chapter-18) |
| 轨迹重要性采样 | 行为概率与目标概率 | 轨迹上的精确换测度 | 支持集覆盖，以及可能很大的方差 | [19](#chapter-19) |
| V-trace（经典选读分析） | 离策略 TD 残差 | 使用截断比率的多步价值目标 | 不动点依赖截断方式；还需覆盖条件 | [19](#chapter-19) |
| 筛选后 SFT（STaR / ReST-EM 分析） | 接受或筛选反馈 | 生成、筛选，再拟合似然目标 | 任务接受率、支持集和近似 EM | [20](#chapter-20) |
| 序列蒸馏 / GKD | 教师回答或分布 | 似然或分布匹配 | 教师／学生前缀，以及采样过程的求导约定 | [20](#chapter-20) |
| 生成式反馈与评分规则反馈 | 评判标准、已观测证据和 AI 比较 | 将评判结果转为标量分数或偏好 | 评判者能力、聚合方式与独立验证 | [12](#chapter-12)、[17](#chapter-17) |
| Kimi 从 KL 推导的更新 | 组中心化奖励与变化的参考策略 | 使对数策略比率回归到相对奖励目标 | 配分函数近似与局部替代目标 | [16](#chapter-16) |
| PARL（代表性配方） | 任务结果与调度反馈 | 冻结执行智能体，更新调度智能体 | 委派激励与关键路径成本 | [18](#chapter-18) |
| 多教师同策略蒸馏 | 指定专家在学生前缀上的分布 | 全词表局部 KL，或采样 token 的对数比率反馈 | 教师分配、状态访问、裁剪与数据新鲜度 | [20](#chapter-20) |

算法归属与来源版本见相应章节。本表不表示使用相同反馈的方法具有相同目标，也不表示它们的计算成本可以直接比较。

<a id="algorithms--实际采用与阅读优先级"></a>

### 实际采用与阅读优先级

PPO、DPO 和 GRPO 在多个重要模型家族中有直接采用证据，但具体版本与辅助损失各不相同。GSPO（后续 Qwen3）、CISPO（MiniMax）和 Soft Adaptive Policy Optimization（Qwen3-VL）适合用代表性案例讲授，现有证据不足以把其中任何一种称为行业默认方案。DAPO 已披露的影响包括组件复用；应区分采用某个组件与使用完整算法。各章文献给出一手证据。

DeepSeek-V4、Kimi K3 和 MiniMax M4 都披露了多教师同策略蒸馏，因此其机制属于核心内容。全词表 KL 与经过裁剪的采样 token 实现仍需区分。Constitutional AI、deliberative alignment，以及 Gemma 3 改进的 BOND/WARM/WARP 路线，在第 12 章以实际模型为依据作简短案例介绍，各自无需独立成章。

| 选读比较 | 教学作用 | 位置 |
|---|---|---|
| IPO；KTO/ORPO/SimPO | 有限间隔对照；标签、分数和参考策略选择的变化 | 第 14 章 |
| ReMax / REINFORCE++ | 其他基线或归一化案例 | 第 15 章 |
| 过程估计器、势函数塑形、树搜索 | 信用分配、策略不变性与推理时计算 | 第 17 章 |
| V-trace | 经典截断修正方法的不动点，不据此宣称旗舰模型采用 | 第 19 章 |
| RPT / Quiet-STaR / RLP | 预测目标、采样动作与停止梯度奖励的区别 | [附录 E](#research-extension) |

本轮不把 SDPO、RLVE、PAV、PretrainZero、TRIP、WebRL/RAGEN 和 SCoRe 列为必须增加的内容。这些方法提出的问题仍可能重要；具体命名方案要获得较多课程篇幅，需要相应的采用或影响证据。本次审查未确认采用，不等于无人使用过该方法。

<a id="algorithms--b2-阅读实现的基本步骤"></a>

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

[中文目录](#contents) · [统一符号与术语](#notation)

---

<a id="sources"></a>

<a id="sources--附录-c来源与证据的适用范围"></a>

# 附录 C：来源与证据的适用范围

各章末尾的编号文献表是该章引用的正式依据，编号在每章重新开始。本附录说明如何阅读这些文献，以及主要学习目标的一手证据在哪里。

<a id="sources--c1-四类表述"></a>

## C.1 四类表述

**论文中的定义或算法。** 引用应指向原始工作及所用版本。不同实现有差异时，正文会说明本书讲授的形式。例如，标为 GRPO 的一个公式，不被默认视为所有后续同名训练库的共同实现。

**论文报告的实验发现。** 正文将发现归于对应研究，并保留其适用范围。针对特定模型、任务、奖励函数和计算预算得到的结果，不能确立某个优化器普遍更优。奖励模型的评估准确率，也不能保证策略优化后其误差保持不变。

**模型采用情况。** 来源必须指明模型或版本，以及实际使用的方法或组件。某篇论文存在、某方法在一个基础模型上做过评估，或训练框架支持某个优化器，都不能证明已发布模型采用过它。仅披露“RL”仍未说明具体优化器。同一厂商的多个代际也不能算作跨公司的独立采用。

**教学推导或算例。** 本教材的四格网格、有限候选分布和许多计算，都是为解释数学而构造的，不属于所引论文报告的实验。推导会说明自己的假设；引用论文为基础方法提供依据，并不为算例中的每个数值背书。

同一小节可以同时包含这些表述。例如，第 12 章引用原始成对比较模型与正则化 MDP 理论，随后推导有限支持集上的最优解，并计算本教材构造的三回答算例。

<a id="sources--c2-各章证据"></a>

## C.2 各章证据

| 章节 | 需要一手证据的内容 | 主要来源及用途 |
|---|---|---|
| [11](#chapter-11--参考文献) | 训练阶段；得分函数估计器 | Llama 3、InstructGPT 和 DeepSeek-R1 记录具体训练流程；Williams 提供原始 REINFORCE 基础。概率树和最大似然反例是教材构造。 |
| [12](#chapter-12--参考文献) | 成对偏好、KL 正则、AI 与评分规则反馈、奖励可靠性 | Bradley–Terry 与正则化 MDP 理论提供基础。InstructGPT、Constitutional AI、deliberative alignment、Gemini 2.5 和 Gemma 3 记录实际反馈或训练组合。原始研究说明奖励过度优化和评估器偏差。 |
| [13](#chapter-13--参考文献) | GAE、信赖域、PPO 裁剪及 RLHF 组件 | GAE、TRPO、PPO 原始论文及 InstructGPT。正文区分信赖域理论结论与实际裁剪。 |
| [14](#chapter-14--参考文献) | 直接偏好目标与在线采集 | DPO 和 Llama 3 报告提供主目标及真实迭代配方，后者包含偏好回答似然与格式掩码。相近损失变体只作有限比较。 |
| [15](#chapter-15--参考文献) | 基线不变性、留一估计和组标准化 | 策略梯度与基线的基础工作；DeepSeekMath/R1、Qwen2.5/Qwen3 和 Command A 支持实际采用的组方法及留一机制。ReMax、REINFORCE++ 属选读比较。 |
| [16](#chapter-16--参考文献) | 近期优化变体的精确定义 | Qwen 的 GSPO/SAPO 报告、MiniMax-M1/CISPO 及后续 MiniMax 披露、Seed 和 Kimi 提供代表性配方；归一化分析区分机制影响与同名算法的实际采用。 |
| [17](#chapter-17--参考文献) | 可验证和生成式反馈、任务供给与课程、验证局限；选读的过程反馈和搜索分析 | Qwen3、Seed1.5-Thinking 和 DeepSeek-V3.2 记录任务选择或构建；DeepSeekMath-V2 和 V4 支持生成式验证。Let's Verify Step by Step、Math-Shepherd、塑形理论和 AlphaGo Zero 支持选读分析；pass@k 与奖励过度优化研究支持评估边界。 |
| [18](#chapter-18--参考文献) | 部分可观测、时间抽象与工具智能体训练 | POMDP 和半马尔可夫基础；Kimi K2/K2.5 与 MiniMax 环境报告支持实际智能体训练。查询成本和关键路径算例是教材构造。 |
| [19](#chapter-19--参考文献) | V-trace、采样变换与异步采集 | Kimi K3、MiniMax Forge 支持 partial rollout、队列和概率来源记录。IMPALA/V-trace 保留为经典选读推导，不据此声称这些生产系统使用了 V-trace。 |
| [20](#chapter-20--参考文献) | 筛选训练、教师能力整合及已披露的阶段依赖 | DeepSeek-R1 提供完整流程案例；DeepSeek-V4、Kimi K3 和 MiniMax M4 证明 OPD 用于专家能力整合。经典 KD/GKD 与筛选分析解释机制。基于 RL 的预训练研究移至附录 E。 |
| [21](#chapter-21--参考文献) | 评估估计器、计算预算与模型选择偏差 | pass@k 原始论文、模型选择分析、InstructGPT 评估、LLM 评判者研究、RewardBench 2 和 Anthropic 奖励投机研究。有限策略和新增评估算例属于教材计算。 |

<a id="sources--c3-版本与实现约定"></a>

## C.3 版本与实现约定

带有 `v2` 等后缀的 arXiv 编号，标明核对过的论文版本。正式会议论文页面或 DOI 标明已发表工作。原始发表年份与后续核对的预印本日期可能不同；相关章节会在必要时区分。

官方仓库有助于确认会改变实际目标的细节，例如掩码、分母的统计范围和停止梯度。可变的仓库链接只提供阅读入口，不能确定冻结的复现环境。如果用某段具体代码作为证据，章节会给出核对时的 commit。本教材交付的数值实验使用本地程序，不依赖这些训练仓库。

文献审查关注来源能否支持具体主张，不以引用数量为目标。当近期语言模型论文不足以说明数学来源时，会补充基础文献。同一论文在不同章重复出现，可能因为它支持不同推导；不能将这些引用视为多项独立研究。

<a id="sources--c4-原书与教学衔接"></a>

## C.4 原书与教学衔接

原书核查基线为上游提交 [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。代表性英文章节包括：第 2 章的网格动机与 Bellman 方程、第 9 章的策略表示与目标，以及第 10 章的 actor–critic 方法与基线不变性。

本补充教材沿用这一教学顺序：解释问题、定义数学量、推导更新，再回到具体算例。正文采用新写的叙述和独立网格任务，没有复制原书章节段落。[中文历史核查](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/cn/research/book-audit-notes.md)记录了原书提供哪些前置知识，以及补充内容从哪里开始。

<a id="sources--c5-采用证据与公开披露的边界"></a>

## C.5 采用证据与公开披露的边界

[2026-12-14 覆盖审查](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/coverage-and-literature-audit-2026-12-14.md)替代了此前主要按文献安排的增补优先级。[模型训练证据清单](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/model-training-evidence-2026-12-14.md)记录了对 OpenAI、Anthropic、Google DeepMind、Meta、DeepSeek、Qwen、Kimi 和 MiniMax 的独立核查，并在需要时加入其他模型报告作为佐证。

课程优先讲授反复被实际采用的机制，允许用单个重要模型家族的方案作简短案例，并保留少量理解原理所需的经典或研究性对照。正式发表有助于追溯来源，但不能证明采用情况。对于已部署的采样、奖励和调度细节，官方工程文章可能提供最直接的依据。其中的性能表述仍归于作者报告，不视为本教材独立复现的结果。

证据清单也记录了只披露广义 RL 类别的近期模型卡。这类记录说明公开证据的边界，不能据模型跑分或前代配方反推出当前优化器。

<a id="sources--c6-审阅记录与剩余边界"></a>

## C.6 审阅记录与剩余边界

[英文审阅记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/en/review/README.md)列出编写分组、独立评审者、修正内容与剩余局限。编写记录进一步对应具体主张与已核对来源，并区分数学分析与论文中的实验主张。本次中文按英文同步的范围和检查记录见[中文同步报告](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/chinese-sync-2026-12-14/README.md)。

本教材没有运行大模型训练，也没有完整复现所引研究。关于近期预训练研究的引用，只说明原文记录的目标和实验，不据此认定这些方案能普遍替代常规下一 token 预训练。

[中文目录](#contents) · [验证与复现说明](#validation)

---

<a id="validation"></a>

<a id="validation--附录-d验证与复现说明"></a>

# 附录 D：验证与复现说明

本教材的实验是小规模数学实验。有限回答空间使期望能够精确计算，也使梯度能够通过独立的有限差分核验。这种设置让假设可见，计算可复现。

<a id="validation--d1-运行实验"></a>

## D.1 运行实验

在仓库根目录执行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

脚本使用 NumPy；只有 `--plot` 需要 Matplotlib。程序不下载模型，也不访问推理服务。输出为 `report.json`、`training.csv`，启用绘图时还会生成 `convergence.svg`。

英文版编写时于 2026-12-13 重新运行了共享程序，**33 项数值检查全部通过**，最大绝对差异约为 $`1.08\times10^{-10}`$。[已记录的数值报告](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/report.json)列出各项结果，[第 21 章](#chapter-21)解释其含义。

按实际采用情况修订时，于 2026-12-14 再次运行相同的 33 项检查，并独立计算了修订章节中的 13 项新增算例，均通过。[修订验证记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/adoption-verification-2026-12-14.json)包含这些检查，其中包括局部 OPD 梯度与有限差分的比较；[独立复审记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/adoption-review-2026-12-14.md)区分了数值验证、来源核查和编辑审阅。

| 数学问题 | 独立数值比较 |
|---|---|
| 三个候选回答的概率和结束规则是否符合算例定义？ | 用固定 token 概率因子重建三个回答概率；分别检查未完成路线和 STOP 后仍有文本的情况。 |
| KL 正则目标与 DPO 的梯度是否正确？ | 比较解析表达式与中心有限差分。 |
| 闭式策略权重是否解出了正则化目标？ | 在解析最优解处检查驻点条件。 |
| 组基线包含当前样本时会发生什么？ | 对多个组大小枚举全部候选组合。 |
| 终止和采集截断如何影响 GAE？ | 分别使用不同的后继价值条件。 |
| PPO 裁剪是否依赖优势符号？ | 分别计算正优势和负优势情形。 |
| 共同奖励偏移是否会在组中心化后保留？ | 比较偏移前后的中心化系数。 |
| 查询工具的解析梯度是否与期望效用一致？ | 比较查询期望效用的有限差分与解析梯度。 |
| 给出的基线方差是否符合直接计算？ | 对四个指定基线枚举二阶矩，其中包含解析求得的最优基线。 |
| 随机长度分母能否改变平均更新方向？ | 先对每个可能的 batch 归一化，再取期望。 |
| 局部比率是否修正前缀分布？ | 比较局部换测度与完整轨迹换测度。 |
| 两种基于接受率的目标是否以相同方式加权任务？ | 比较平均对数接受率与成功率的算术平均。 |
| 有限样本 pass@k 估计器是否无偏？ | 枚举成功次数的二项分布。 |

这些检查支持有限算例中使用的表达式，不能代替数学论证所需的假设。

<a id="validation--d2-一个完整优化算例"></a>

## D.2 一个完整优化算例

程序还分别运行 3,000 步精确 KL 正则策略优化和 3,000 步总体 DPO。参考分布为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，KL 系数为 1。两种过程都接近解析最优解

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

偏好概率是完整比较图上精确的 Bradley–Terry 总体概率，策略可以表示三个候选上各概率均严格为正的任意分布。这些假设是结果一致的关键条件。该结果不表示两者具有相同优化轨迹、有限数据行为或大模型性能。

参见[训练记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/training.csv)和[收敛图](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/convergence.svg)。中英文使用相同的代码与数值输出。

<a id="validation--d3-检查-markdown-版本"></a>

## D.3 检查 Markdown 版本

在仓库根目录执行既有结构检查：

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
```

该程序检查第 11—21 章是否齐全、习题和算法编号是否保留（允许已明确记录的课程变更）、编号引用是否闭合，以及本地链接是否有效。2026-12-14 的英文采用情况修订将第 14 章较长的变体列表替换后，停用了四个公式编号和一个算法编号，并将第 20 章的十个研究公式移到附录 E。检查器记录了这些历史变更，不要求英文继续镜像较早的中文版。它还检查选读块是否闭合、公式编号是否重复，以及英文正文是否意外出现中文。

当前英文基线有 **56 道习题**：第 11 章四道，第 14 章七道，其余各章五道；较早中文源稿为 55 道。本次中文同步采用相同的 56 道习题和解题要点。编号检查只能确认条目存在，题目及解答本身需要独立审阅。

早期公式语法检查使用 KaTeX 0.16.22，双语教学修订使用 KaTeX 0.19.1；每次运行均记录版本。解析可以发现错误命令或分隔符，不能证明定理正确。同样，文件链接检查无法保证在线来源始终可用，也不能保证每种 Markdown 阅读器以相同方式显示 Mermaid 图和选读块。

第二轮教学修订在 GitHub 实页检查中发现，一些公式虽然通过 KaTeX，却未在发布页面正常显示：GitHub 拒绝了 `operatorname` 宏，部分行内表达式也受到 Markdown 解析干扰。修订改用等价的受支持记号，并用 GitHub 文档规定的分隔符保护受影响的行内公式。检查器能够识别这些分隔符，也会标记已观察到的不兼容宏。后续实页检查还发现，美元符号围起的展示公式存在编号位置错误和 TeX 转义丢失。维护中的正文因此采用 [GitHub 数学围栏](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)，并显式显示公式编号。含数学的选读讨论直接展开，因为 GitHub 实页渲染器会将 HTML 折叠元素中的数学围栏显示为源代码。公式编号清单仍受检查，格式转换前后的展示公式也经过逐项比较。[教学审阅报告](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/pedagogy-review-2026-12-14.md)区分了数学编译与真实页面检查；任何单项检查都不能证明对所有渲染器的兼容性。

安装 KaTeX 后，可以重复语法检查：

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

中文规范源文件和表格列数可用以下命令检查：

```bash
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
```

最后一个脚本独立计算新增的前缀 KL、自举偏差、重要性加权 KL 求导、有限候选筛选、接受数据梯度、EM 界和首次更新算例，其有限差分与枚举补充了已有的 33 项检查。[教学审阅记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/pedagogy-review-2026-12-14.md)记录各轮的实际结果与边界。较早中文的式 (14.19) 曾对应英文式 (14.13)，旧完整性检查器记录了这一映射；本次同步后，中文正文直接采用英文编号，不再使用这组旧编号差异。

后续独立复审增加了一个仅依赖标准库的脚本，核验另外八组有限算例：

```bash
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
```

它枚举或计算性能差异恒等式、DPO 系数算例、IPO 交叉项恒等式、双样本标准化梯度、截断下的奖励塑形、数据依赖基线反例、V-trace 截断上限和重分词蒸馏。[各轮复审记录](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/independent-recheck-2026-12-14/README.md)将这些数值检查与全章审查、匿名比较分别记录。

本次中文同步另用下面的程序，对照英文检查章节及附录清单、展示公式、编号、习题、文献来源、表格形状和中文导航：

```bash
python3 LLM-RL-Supplement/scripts/check_chinese_sync.py
```

[同步报告](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/chinese-sync-2026-12-14/README.md)记录本次实际检查及独立翻译复核；[英文历史审阅](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/en/review/README.md)保留此前发布版本的记录。所有数量均对应各自指定版本，不能自动套用于未来修改。

<a id="validation--d4-重建连续阅读版"></a>

## D.4 重建连续阅读版

分章文件与附录是维护源。重建完整中文 Markdown：

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language cn \
  --output /tmp/llm-rl-supplement-cn.md \
  --revision main
```

英文版使用 `--language en`。为兼容既有命令，默认语言仍为 `cn`。如果缺少第 11—21 章中的任意一章，脚本会拒绝构建。重写链接时，数学表达式与代码块均受保护。

<a id="validation--d5-尚未复现的内容"></a>

## D.5 尚未复现的内容

本教材没有运行全规模语言模型预训练、RLHF、推理 RL 或工具智能体训练。所引论文的性能主张依据一手报告核对，没有在相同硬件和数据上复现。第 21 章的选做实验项目属于建议练习，不是已经完成的结果。

独立审阅覆盖数学、教学、英语、内容范围和来源支持。本次同步另行核对中文表达与内容一致性。这些工作均为 AI 辅助编辑审阅，不等于外部同行评审，也不代表原书作者认可。

[中文目录](#contents) · [来源指南](#sources)

---

<a id="research-extension"></a>

<a id="research-extension--附录-e选读研究从普通文本构造强化学习目标"></a>

# 附录 E：选读研究——从普通文本构造强化学习目标

本附录将 RPT、Quiet-STaR 和 RLP 作为研究方案讨论。采用情况审查尚未确认它们被所调查的重要代表模型用作通用预训练配方。这里保留这些内容，是为了说明预测、采样动作与停止梯度奖励之间的区别；它们不属于主线课程的前置知识。

第 20 章集中讲授常规预训练、筛选后 SFT、推理 RL 和教师能力整合。本附录保留原第 20 章的公式编号 (20.12)–(20.21)，便于追溯已有数学分析。算例和求导分析是教材构造，不据此宣称生产系统采用。例如，来源说明某个模型进行了继续预训练，不能证明它采用了 RL 预训练目标。

<a id="research-extension--e1-从普通文本构造强化学习任务"></a>

## E.1 从普通文本构造强化学习任务

<a id="research-extension--e11-先推理再预测"></a>

### E.1.1 先推理，再预测

第 11 章已经给出常规下一 token 预测目标。现在取文本前缀 $`u`$ 及其观测到的下一 token $`v`$，让模型先生成思考 $`c`$，再生成预测 $`\hat v`$。把 $`(c,\hat v)`$ 视为动作序列，定义

```math
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\qquad\text{(20.12)}
```

数据提供可验证标签，模型提供采样动作。第 11 章的二元算例说明，最大化这种匹配奖励，与通过交叉熵拟合完整的下一 token 分布不同。

<a id="research-extension--e12-rpt-与前缀匹配奖励"></a>

### E.1.2 RPT 与前缀匹配奖励

Reinforcement Pre-Training（RPT）把文本前缀转成推理任务，并对照已观测的续写检查预测。[1] 它的实际预测规则比式 (20.12) 的单 token 理想化形式更细致。预测可以跨越多个 token，因此会比较字节前缀，并要求预测长度结束在真实 token 的边界上。

令 $`b_{\mathrm{gt}}`$ 为真实续写的字节串，$`b_{\mathrm{pred}}`$ 为预测字节串，$`\ell`$ 为预测长度，$`\mathcal B`$ 为真实 token 边界对应的有效长度集合，则

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(20.13)}
```

因此，答案提取、边界与格式规则都会影响奖励。训练可以使用前面章节已经讲过的 GRPO 方法。

v1 实验从 DeepSeek-R1-Distill-Qwen-14B 初始化，使用 OmniMATH 文本，并按预测难度筛选位置。[1，第 3.3 节] 这些实验支持在该初始化和语料下讨论此目标，不能证明所有场景都可以用它替代从随机初始化开始的通用预训练。

<a id="research-extension--e13-实际出现的下一-token-与合理的下一-token"></a>

### E.1.3 实际出现的下一 token 与合理的下一 token

语料在每个位置只提供一个实际出现的续写。另一个续写即使合理，也可能得到零匹配奖励。这一区别由目标函数决定。概率校准需要交叉熵或分布层面的评估；准确猜中需要匹配准确率；推理迁移则需要单独的下游任务评估。

真实续写 $`v`$ 还必须对思考生成策略不可见，评分器可以读取它。提前把它提供给策略，会改变策略掌握的信息并泄漏目标。

<a id="research-extension--e2-用预测改善替代二元匹配"></a>

## E.2 用预测改善替代二元匹配

<a id="research-extension--e21-对数似然比奖励"></a>

### E.2.1 对数似然比奖励

二元匹配信号可能稀疏。另一种做法是检查某段思考是否改善了对已观测续写的预测。令 $`p_\omega(v\mid u,c)`$ 为以思考为条件的预测器，$`p_{\bar\omega}(v\mid u)`$ 为无思考基线，定义

```math
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\qquad\text{(20.14)}
```

先冻结两个预测器，只优化思考策略 $`\pi_\theta(c\mid u)`$，其梯度为

```math
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\qquad\text{(20.15)}
```

固定 $`u,c`$，对 $`p_{\mathrm{data}}(v\mid u)`$ 取期望，得到

```math
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\qquad\text{(20.16)}
```

期望分数等于相对基线的交叉熵下降量。这是一个评分恒等式。单个样本得分为正，说明预测器给该样本分配了更高概率，不能证明思考内容在语义上正确。

<a id="research-extension--例-202对预测产生相反作用的两段思考"></a>

### 例 20.2：对预测产生相反作用的两段思考

假设导航记录中的下一条命令为 `D`，无思考时其概率为 $`0.25`$。思考 $`c_1`$ 将该概率变为 $`0.5`$，思考 $`c_2`$ 将其变为 $`0.125`$，因此

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(20.17)}
```

如果两段思考等概率，平均奖励为零。令 $`P(c_1)=\sigma(\alpha)`$，在概率为 $`1/2`$ 时，导数为

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(20.18)}
```

沿梯度上升一步会提高第一段思考的概率。该计算只涉及指定的预测分数，不能普遍保证提高概率的解释一定真实。

<a id="research-extension--e22-quiet-star-与-rlp"></a>

### E.2.2 Quiet-STaR 与 RLP

Quiet-STaR 在文本位置生成内部思考，并依据对后续已观测 token 的预测获得 REINFORCE 反馈。其实现包含并行思考生成与预测混合头。[2] 文本因此可以提供反馈，无需在每个训练位置都由人编写推理说明。

Quiet-STaR 还包含用于预测已观测文本的负对数似然损失。该项训练预测／混合组件，并在思考生成的 REINFORCE 更新之外，为基础模型提供下一 token 学习信号。v2 为提高稳定性，在思考生成的 REINFORCE 更新项中抑制负奖励；论文明确指出这可能引入偏差。[2，第 4.4.3 节] 因此，该方法同时学习生成哪些思考，以及如何利用思考进行预测。上面的冻结预测器推导只单独考察第一种机制。

RLP（*Reinforcement as a Pretraining Objective*）v2 使用形如式 (20.14) 的奖励，比较有思考的预测器与无思考的 EMA 教师。思考生成和预测共用网络参数，但策略更新会停止奖励评分路径上的梯度。[3，第 2 节]

**按版本阅读。** v2 的第 2.4 节和算法 1 明确规定，不增加标准 NTP 损失，策略更新作用于生成的思考 token。引言又提到与似然训练交替，这与上述明确描述存在冲突。本教材遵循方法部分与算法的规定，不推测未报告的训练配置。这一不一致是来源自身的局限，不能当作某种未说明混合目标的证据。

其修正后的组优势为

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(20.19)}
```

它等于留一优势。更新还使用 token 比率、裁剪和思考长度归一化。基线组件无偏，不能证明在评分器变化时，整个经过裁剪和归一化的过程仍然无偏。

<a id="research-extension--e23-共享参数需要明确求导对象"></a>

### E.2.3 共享参数需要明确求导对象

如果评分器也使用当前参数，奖励就是 $`R_\theta(c)`$，完整导数为

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(20.20)}
```

停止奖励梯度只保留第一项。一种解释是在一次更新内冻结已计算的奖励，再依据这些奖励优化行为。当共享网络参数随后发生变化时，评分器也可能改变。这可以是一种有意设计的算法，但其更新并非式 (20.20) 的完整导数。

交叉熵恒等式 (20.16)、固定奖励下的策略梯度性质，以及共享网络实现的稳定性，是不同的结论。近似的有限步优化、裁剪、函数近似与变化的评分器，不能从该恒等式直接继承单调改善保证。这里对导数的区分，是本教材对所写目标的独立分析，不应归为文献 [3] 中更强的定理。

<a id="research-extension--e24-组中心化会消去什么"></a>

### E.2.4 组中心化会消去什么

对于一个前缀，假设所有采样思考共享相同基线分数 $`B=\log p_{\bar\omega}(v\mid u)`$，有思考的条件分数为 $`S_i`$。由 $`R_i=S_i-B`$，可得

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(20.21)}
```

因此，共同基线会在纯组中心化的策略系数中消去。它仍可用于报告绝对改善量，或用于额外筛选、缩放步骤。若声称它改变了中心化系数，就必须指出这样的额外操作。这一结论来自对目标的代数分析。

---

**进一步讨论：对数概率的期望与期望概率的对数**

固定 $`u,v`$，定义边缘预测器

```math
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
```

由对数函数的凹性，

```math
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
```

当所有具有正概率的思考都给这个 $`v`$ 分配相同概率时，等号成立。因此，优化采样思考下的期望对数分数，可以视为优化边缘对数分数的一个下界。下界提高本身，不能保证每次有限更新都会提高它所界定的上方量，尤其当评分器也在变化时。

---

<a id="research-extension--参考文献"></a>

## 参考文献

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1，2025 年 6 月 9 日。第 3 节及式 (3) 定义前缀匹配奖励；第 3.3 节说明初始模型与语料。[论文](https://arxiv.org/html/2506.08007v1)。
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2，2024 年 3 月 18 日。第 4.3—4.4 节讨论预测混合、思考策略反馈、附加似然损失与负奖励抑制。[论文](https://arxiv.org/html/2403.09629v2)。
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready；arXiv:2510.01265v2，2026 年 3 月 1 日。第 2 节、式 (5)–(8) 及算法 1 支持所述奖励和更新。本附录 E.2.3—E.2.4 节另行分析共享参数求导和基线消去。[论文](https://arxiv.org/html/2510.01265v2)。

[返回第 20 章](#chapter-20) · [中文目录](#contents)

---
