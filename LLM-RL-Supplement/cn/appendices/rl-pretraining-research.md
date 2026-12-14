# 附录 E：选读研究——从普通文本构造强化学习目标

本附录将 RPT、Quiet-STaR 和 RLP 作为研究方案讨论。采用情况审查尚未确认它们被所调查的重要代表模型用作通用预训练配方。这里保留这些内容，是为了说明预测、采样动作与停止梯度奖励之间的区别；它们不属于主线课程的前置知识。

第 20 章集中讲授常规预训练、筛选后 SFT、推理 RL 和教师能力整合。本附录保留原第 20 章的公式编号 (20.12)–(20.21)，便于追溯已有数学分析。算例和求导分析是教材构造，不据此宣称生产系统采用。例如，来源说明某个模型进行了继续预训练，不能证明它采用了 RL 预训练目标。

## E.1 从普通文本构造强化学习任务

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

### E.1.3 实际出现的下一 token 与合理的下一 token

语料在每个位置只提供一个实际出现的续写。另一个续写即使合理，也可能得到零匹配奖励。这一区别由目标函数决定。概率校准需要交叉熵或分布层面的评估；准确猜中需要匹配准确率；推理迁移则需要单独的下游任务评估。

真实续写 $`v`$ 还必须对思考生成策略不可见，评分器可以读取它。提前把它提供给策略，会改变策略掌握的信息并泄漏目标。

## E.2 用预测改善替代二元匹配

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

## 参考文献

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1，2025 年 6 月 9 日。第 3 节及式 (3) 定义前缀匹配奖励；第 3.3 节说明初始模型与语料。[论文](https://arxiv.org/html/2506.08007v1)。
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2，2024 年 3 月 18 日。第 4.3—4.4 节讨论预测混合、思考策略反馈、附加似然损失与负奖励抑制。[论文](https://arxiv.org/html/2403.09629v2)。
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready；arXiv:2510.01265v2，2026 年 3 月 1 日。第 2 节、式 (5)–(8) 及算法 1 支持所述奖励和更新。本附录 E.2.3—E.2.4 节另行分析共享参数求导和基线消去。[论文](https://arxiv.org/html/2510.01265v2)。

[返回第 20 章](../chapters/20-pretraining-distillation.md) · [中文目录](../README.md)
