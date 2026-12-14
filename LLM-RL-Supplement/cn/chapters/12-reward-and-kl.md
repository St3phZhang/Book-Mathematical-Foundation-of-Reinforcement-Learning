# 第 12 章 从偏好到奖励与 KL 正则化

> 本章接续第 11 章的策略表示，以及原书第 2–3 章的价值函数与 Bellman 方程。我们将把回答比较转化为可训练的奖励模型，解释参考策略的作用，推导 KL 正则化的最优回答分布，并将这一结果连接到逐 token 决策。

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

## 12.2 Bradley–Terry 偏好模型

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

## 12.3 奖励模型与价值模型

critic 也会输出一个数值，但它回答的问题与奖励模型不同。

| 对象 | 输入与输出 | 回答的问题 | 典型训练信号 |
|---|---|---|---|
| 奖励模型 $`r_\psi(x,y)`$ | 输入与完整回答 $`\to`$ 分数 | 这个回答在多大程度上满足评价标准？ | 人类或 AI 的比较与评分 |
| 价值模型 $`V_\phi(s_t)`$ | 当前前缀 $`\to`$ 期望剩余回报 | 策略从这个前缀继续生成，预期会获得多少回报？ | 采样轨迹的回报或 TD 目标 |
| 策略 $`\pi_\theta(a_t\mid s_t)`$ | 当前前缀 $`\to`$ token 分布 | 下一步应采取哪个动作？ | 策略优化目标 |

奖励模型可以在一轮策略训练中保持冻结。价值模型通常需要跟随策略变化：随着策略改进，同一前缀的期望回报也可能提高。一个模型即使能够准确排列完整回答的优劣，也不自动成为未完成前缀的准确价值估计器。

本补充教材统一用 $`\theta`$ 表示策略参数，$`\psi`$ 表示奖励模型参数，$`\phi`$ 表示价值模型参数。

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

## 12.7 反馈来自 AI 时，会改变什么？

RLHF 中的 H 表示人类反馈。如果比较由另一个模型提供，仍可用相同的损失式 (12.3) 训练奖励模型，并用相同的目标式 (12.5) 训练策略。这是基于 AI 反馈的强化学习（RLAIF）的一种形式。

### 12.7.1 已公开的训练应用

Constitutional AI 首先构造依据原则修订的回答，用于监督学习；随后利用 AI 比较训练偏好模型，再用于 RL。[4] Anthropic 明确记录了该方法在 Claude 中的应用。[12] 原始方案还包含来自人类的有用性比较。替换无害性标签，并未消除人类在宪法原则及其余反馈上的选择。

OpenAI 的 deliberative alignment 提供了另一个具体应用：先通过合成样例和 SFT 教授依据规范进行推理，再用知晓规范的奖励模型指导 o 系列的 RL。[11] 监督更新提高给定推理与回答样例的似然；RL 更新评估策略自身采样的结果。规范同时影响数据和奖励，但两者仍对应不同的学习规则。

Gemini 2.5 公开记录了人类偏好奖励模型，以及一个通过提示词按评分细则评分的 Critic，还使用了可验证奖励和生成式模型奖励。[10] 这里的 *Critic* 指回答评估器，未必是第 12.3 节中的价值函数。这类生成式评估器可以直接给出判定，也可以为学得的奖励模型或 DPO 提供比较数据。[5] 使用了这类评估器，并不能确定具体的策略优化器。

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

### 12.7.3 条件与限制

评判模型只能看到提供给它的证据。连贯的评述无法确认隐藏事实、执行未运行的测试，也无法证明每个中间推理步骤。AI 判断还可能受到展示顺序与冗长程度的影响。[5,9] 有用的控制措施包括交换回答对的顺序，用独立的人类评审或程序测试检查当前策略输出，以及将评判模型错误与策略奖励分开跟踪。第 21 章将展开评估循环。

已有公开实现的方法未必需要各占一个独立章节。Gemma 3 报告使用了基于改进版 BOND、WARM 和 WARP 的 RL，并结合人类、代码执行和数学反馈。[13] WARM 涉及奖励模型权重的平均，WARP 涉及奖励优化后的策略权重；这些对象与式 (12.13) 中取平均的判定不同。该报告说明了这些方法在其方案中的作用，但未公开所有修改。这里将其保留为反馈与训练组合的一个代表性应用。第 20 章将解释共同的筛选和蒸馏原理，不再逐一复现这三个额外算法。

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

## 12.9 问答

**奖励模型准确率达到 90%，是否足以支持无限制地优化？**

这个准确率描述的是某个特定比较分布。随着策略变化，输出可能暴露不同的错误，优化也可能集中到剩余错误上。应同时评估当前策略输出上的奖励可靠性与独立任务表现。

**为什么不直接选择分数最高的回答？**

从生成的候选回答中选择最优者，是推理时的选择过程。策略训练会改变未来生成的分布。二者的采样成本和学习效果不同。式 (12.5) 还显式规定了分布变化的代价。

**参考策略必须是 SFT 模型吗？**

推导要求参考策略是满足给定支持集条件的固定概率分布。SFT 检查点是一种有用的选择，并非数学要求。更换参考策略会改变目标。

**更大的 $`\beta`$ 是否总能避免能力下降？**

无法得到这样的保证。更大的 $`\beta`$ 倾向于让策略更接近参考策略，也可能限制任务改进。奖励、提示词、模型容量和优化共同决定结果。

## 12.10 习题与解题要点

### 习题 12.1：奖励的零点

对同一输入的三个奖励全部加上 100，比较概率和式 (12.7) 会如何变化？如果只有 $`y_A`$ 与 $`y_B`$ 的奖励增加，结论是否仍然成立？

**解题要点。** 共同平移不会改变任何分数差或比较概率。所有未归一化策略权重同乘 $`e^{100/\beta}`$，该因子在归一化时抵消。期望奖励与正则化目标增加 100。只平移 $`y_A`$ 与 $`y_B`$，会保留二者之间的比较，但改变它们与 $`y_C`$ 的分数差，也改变完整的最优分布。

### 习题 12.2：并列最高奖励

将奖励恢复为 $`(1,1,0)`$，保留参考概率 $`(0.5,0.25,0.25)`$。求 $`\beta\to0^+`$ 时最优分布的极限。

**解题要点。** 最高奖励集合为 $`\lbrace y_A,y_B\rbrace`$，它们的参考概率之比为 $`2:1`$，因此极限为 $`(2/3,1/3,0)`$。并列最高奖励不意味着极限为均匀分布。

### 习题 12.3：负的 KL 样本

某个采样 token 的当前概率为 $`0.2`$，参考概率为 $`0.4`$。计算 $`k_t`$。结果是否说明实现有误？

**解题要点。** $`k_t=\log0.5\approx-0.6931`$。采样得到的对数比可以为负。要检查 KL，应考察采样分布、完整词表上的条件 KL，或在正确分布下使用足量样本得到的估计。

### 习题 12.4：奖励缩放

将 $`R`$ 替换为 $`3R`$。为了保持式 (12.7) 的最优解不变，$`\beta`$ 应如何变化？

**解题要点。** 将 $`\beta`$ 替换为 $`3\beta`$，使 $`R/\beta`$ 保持不变。只缩放奖励会改变正则化的有效强度。

### 习题 12.5：soft Bellman 方程中的参考分布

某状态有两个动作，参考概率均为 $`1/2`$，动作价值为 $`Q^*=(0,\log3)`$，且 $`\beta=1`$。求最优动作概率和状态价值。

**解题要点。** 未归一化权重为 $`(1/2,3/2)`$，因此策略为 $`(1/4,3/4)`$，$`V^*=\log2`$。正则化状态价值包含 KL 代价，并不简单等于动作价值的期望。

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

[上一章：语言模型作为策略](11-language-model-as-policy.md) · [目录](../README.md) · [下一章：PPO 与 RLHF](13-ppo-rlhf.md)
