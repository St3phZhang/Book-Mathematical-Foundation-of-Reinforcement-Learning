# 附录 E：选读——从普通文本构造强化学习目标

普通文本没有人打分，也可以用来做强化学习。本附录讲三项研究：RPT 把“预测下一个 token”改写成可以打分的任务，Quiet-STaR 和 RLP 用“预测改善了多少”代替对错。

需要先学过第 11 章的下一 token 目标与策略梯度，以及第 15 章的组内基线。

## E.1 从普通文本构造强化学习任务

### E.1.1 先推理，再预测

第 11 章的下一 token 目标，直接提高语料中实际 token 的概率。现在换一种做法：取文本前缀 $`u`$ 和实际出现的下一 token $`v`$，让模型先写一段思考 $`c`$，再给出预测 $`\hat v`$。把 $`(c,\hat v)`$ 看作一串动作，就可以定义

```math
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\qquad\text{(E.1)}
```

标签由数据提供，动作由模型采样，猜对得一分。用交叉熵训练，拟合的是下一 token 的整个分布，这里只看猜没猜对，两者的差别见第 11 章的二元算例。

### E.1.2 RPT 与前缀匹配奖励

Reinforcement Pre-Training（RPT）就是把文本前缀变成推理任务，再拿预测与真实续写对照 [1]。实际做起来，比式 (E.1) 只猜一个 token 要复杂些，因为模型的预测可能跨越多个 token。所以 RPT 按字节比较前缀，并要求预测恰好结束在真实 token 的边界上。

设真实续写的字节串为 $`b_{\mathrm{gt}}`$，预测的字节串为 $`b_{\mathrm{pred}}`$，预测长度为 $`\ell`$，真实 token 边界对应的长度集合为 $`\mathcal B`$，则

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(E.2)}
```

怎样提取答案、怎样划定边界、要求什么格式，都会影响奖励。有了奖励，就可以直接用 GRPO 来训练。

实验以 DeepSeek-R1-Distill-Qwen-14B 为起点，语料是 OmniMATH，并按预测难度挑选训练的位置 [1，第 3.3 节]。在中等难度的位置上，原模型直接预测，准确率为 29.46%；训练以后先推理再预测，升到 33.56%。下游的推理成绩也从 51.2 升到 56.3。用同样的语料改做普通的下一 token 训练，推理成绩反而掉到 10.7 [1，表 1 和表 2]。这个起点已经会推理，语料又是数学，从随机初始化开始做通用预训练是另一回事。

### E.1.3 实际出现的下一 token 与合理的下一 token

语料在每个位置只给出一个实际的续写。另一种续写即使同样合理，匹配奖励也可能是零。所以怎样评估要看目的：关心概率校准，就看交叉熵或整个分布；关心有没有猜中，就看匹配准确率；关心推理能力能不能迁移，就另外测试下游任务。

真实续写 $`v`$ 只能给评分器看，不能让写思考的策略看到。否则等于泄题。

## E.2 用预测的改善程度代替对错

### E.2.1 对数似然比奖励

猜对才得分，奖励可能很稀疏。换一个问法：有了这段思考，模型预测真实续写是不是更容易了？设 $`p_\omega(v\mid u,c)`$ 是看得到思考的预测器，$`p_{\bar\omega}(v\mid u)`$ 是没有思考的基线，定义

```math
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\qquad\text{(E.3)}
```

先冻结两个预测器，只优化写思考的策略 $`\pi_\theta(c\mid u)`$。这时奖励与 $`\theta`$ 无关，梯度就是

```math
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\qquad\text{(E.4)}
```

再看这个奖励的期望。固定 $`u,c`$，对 $`p_{\mathrm{data}}(v\mid u)`$ 取期望，得到

```math
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\qquad\text{(E.5)}
```

期望奖励恰好等于交叉熵相对基线下降了多少。对单个样本来说，得分为正，说明有了这段思考，预测器给真实续写的概率更高；思考的内容是否正确，还要另外检查。

### 算例 E.1：两段思考，对预测的作用相反

设语料里有一句“小明有 3 支笔，又买了 4 支，一共有”，后面实际出现的 token 是 `7`。没有思考时，预测它的概率为 $`0.25`$。思考 $`c_1`$ 想的是“把两个数加起来”，把概率提高到 $`0.5`$；思考 $`c_2`$ 想的是“用 4 减去 3”，把概率降到 $`0.125`$，因此

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(E.6)}
```

如果两段思考出现的概率相等，平均奖励为零。令 $`P(c_1)=\sigma(\alpha)`$，在概率为 $`1/2`$ 处，导数为

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(E.7)}
```

沿梯度走一步，第一段思考出现的概率就会提高。

### E.2.2 Quiet-STaR 与 RLP

Quiet-STaR 让模型在文本的各个位置先写一段内部思考，再看有了这段思考，后面的真实 token 预测得怎样，据此给出 REINFORCE 反馈。具体实现时，各处的思考是并行生成的，另外加了一个混合头（mixing head），由它决定有思考和没有思考的两种预测各占多大比重 [2]。这样一来，文本本身就能提供反馈，不必在每个位置都由人写出推理过程。

Quiet-STaR 还有一项预测真实文本的负对数似然损失。它训练预测与混合的部分，也让基础模型继续学习预测下一 token，与训练思考生成的 REINFORCE 更新同时起作用。v2 为了训练稳定，在 REINFORCE 项里压掉了负奖励，论文也承认这可能引入偏差 [2，第 4.4.3 节]。可见 Quiet-STaR 同时在学两件事：写什么样的思考，以及怎样利用思考来预测。上一小节冻结了预测器，那里的推导只对应前一件。

RLP（*Reinforcement as a Pretraining Objective*）v2 的奖励与式 (E.3) 形式相同，比较的是有思考的预测器与无思考的 EMA 教师，后者的参数是当前网络参数的指数滑动平均。思考生成和预测共用一套网络参数，但更新策略时，给奖励评分的那部分计算停止梯度。训练不另加下一 token 预测损失，只更新思考 token [3，第 2 节]。

RLP 用修正后的组内优势：

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(E.8)}
```

它等于第 15 章的留一优势，此外还用到 token 概率比、裁剪和思考长度归一化。

两种做法都有效果，起点也都是训练好的模型。Quiet-STaR 用网页语料 C4 训练 Mistral 7B，GSM8K 的成绩从 5.9% 升到 8.1% [2，第 5.1 节]。RLP 在 Qwen3-1.7B 上的平均成绩，比用同样的语料继续预训练相对高 17%。逐个位置都写思考太费算力，所以 RLP 在每段文本里只随机选一个 token 来做 [3，第 4 节和附录]。

### E.2.3 参数共享时要说清对什么求导

E.2.1 小节冻结了预测器。如果评分器也用当前参数，奖励就成了 $`R_\theta(c)`$，完整的导数为

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(E.9)}
```

停止奖励的梯度，等于只保留第一项。可以这样理解：每次更新先把算好的奖励固定下来，再按这些奖励改进策略。更新之后，共享的网络变了，评分器也可能跟着变。算法完全可以这样设计，只是它的更新已经不是式 (E.9) 的完整导数。

因此，式 (E.5) 的交叉熵恒等式和奖励固定时的策略梯度，都不能直接推出共享网络的训练会一直改善，那还牵涉到有限步优化、裁剪和不断变化的评分器。

### E.2.4 减去组均值会消去什么

对同一个前缀，设所有采样的思考共用基线分数 $`B=\log p_{\bar\omega}(v\mid u)`$，看到思考后的分数为 $`S_i`$。由 $`R_i=S_i-B`$，可得

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(E.10)}
```

共同的基线消去了。如果策略系数只用到减去组均值以后的奖励，基线取多少都不影响更新。

RLP 就是这样。式 (E.8) 减去了组均值，所以无思考的 EMA 教师更新得快还是慢，都不影响策略更新，它只能用来报告预测改善了多少。真正得到奖励的，是比同组其他思考更有帮助的那些；一组思考如果全都帮了倒忙，其中最不坏的一段仍会被强化。

---

**选读：先取对数再平均，与先平均再取对数**

固定 $`u,v`$，把各段思考给出的预测平均起来，定义边缘预测器

```math
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
```

由对数函数的凹性，

```math
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
```

如果所有概率为正的思考都给这个 $`v`$ 相同的概率，等号成立。所以，优化各段思考的平均对数分数，就是在优化边缘对数分数的一个下界。下界升高时，边缘对数分数本身未必每一步都随之升高。

---

## 参考文献

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1，2025 年 6 月 9 日。前缀匹配奖励的定义见第 3 节及式 (3)，起始模型与语料见第 3.3 节，结果见表 1 和表 2。[论文](https://arxiv.org/html/2506.08007v1)。
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2，2024 年 3 月 18 日。两种预测怎样混合，怎样给思考策略反馈，另加的似然损失是什么，负奖励怎样压掉，都在第 4.3—4.4 节；下游成绩见第 5.1 节。[论文](https://arxiv.org/html/2403.09629v2)。
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 终稿；arXiv:2510.01265v2，2026 年 3 月 1 日。奖励和更新见第 2 节、式 (5)–(8) 及算法 1，成绩见第 4 节，计算量见附录中的 “Computational Cost and FLOP Analysis of RLP”。引言说要与似然训练交替进行，与第 2 节和算法 1 不同，这里以后者为准。[论文](https://arxiv.org/html/2510.01265v2)。

[返回第 21 章](../chapters/21-pretraining-distillation.md) · [中文目录](../README.md)
