# 第 13 章 从优势估计到 PPO 与 RLHF

> 本章接续原书第 9 章的策略梯度、第 10 章的 actor–critic 方法，以及本补充教材第 12 章的 KL 正则化奖励。我们将推导广义优势估计，区分精确重要性采样与局部替代目标，解释信赖域更新和裁剪更新，并将这些组件组成一轮完整的语言模型 RLHF 训练。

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

## 13.3 广义优势估计 GAE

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

### 13.6.2 裁剪没有提供什么保证

每个裁剪后的样本项都不大于对应的未裁剪项。这是该替代目标项的下界，并不构成真实回报的全局下界。

PPO 也没有将所有概率比强制投影到 $`[1-\epsilon,1+\epsilon]`$。参数由许多样本共享，一个样本自己的梯度变为零之后，其他更新仍可能改变它的概率。未采样动作的概率同样可能变化。因此，实现中可以监控相对于旧策略的 KL，并在观察到的偏移过大时提前停止本轮更新。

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

## 13.10 习题与解题要点

### 习题 13.1：GAE 的两个端点

使用第 13.3.3 节的奖励与价值，分别计算 $`\lambda=0`$ 和 $`\lambda=1`$ 的优势，并解释差别。

**解题要点。** $`\lambda=0`$ 为 $`(0.3,0.3,0.2)`$；$`\lambda=1`$ 为 $`(0.8,0.5,0.2)`$。后者等于实际回报减当前价值，前者只使用一步奖励与下一状态的价值估计。

### 习题 13.2：裁剪方向

设 $`A=-3`$、$`\epsilon=0.2`$。分别求 $`\rho=0.5`$ 与 $`\rho=1.5`$ 时的裁剪目标。

**解题要点。** 前者 $`\min(-1.5,-2.4)=-2.4`$；后者 $`\min(-4.5,-3.6)=-4.5`$。差动作的概率增加时，惩罚不会被上端裁剪抹掉。

### 习题 13.3：token 比率与整段比率

一条三 token 回答的概率比分别为 $`1.1`$、$`0.9`$ 和 $`1.2`$。求精确的回答重要性权重。平均概率比能否替代它？

**解题要点。** 精确权重为 $`1.1\times0.9\times1.2=1.188`$，平均概率比约为 $`1.0667`$。它们是不同的量，平均值通常不满足精确重要性采样恒等式。

### 习题 13.4：替代目标在旧策略点的梯度

证明 $`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$，并据此解释式 (13.11)。

**解题要点。** 求导时分母保持不变。在旧参数处，$`\rho_t=1`$，得到优势加权的得分函数。在这一计算中，优势必须停止梯度。

### 习题 13.5：两种 KL 的职责

某模型每轮与上一轮的 KL 都很小，但与初始 SFT 模型的 KL 已经很大。这个观测与 PPO 的裁剪矛盾吗？

**解题要点。** 不矛盾。局部小更新可以累积为整体大变化，且裁剪本身也不保证每轮 KL 的硬上界。还需要监控固定参考策略正则项和独立的质量指标。

## 参考文献

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. 首次发表于 2015 年；ICLR 2016；核对版本：arXiv v6，2018 年 10 月 20 日。第 3 节：多步估计量、GAE 及其准确性条件。[论文](https://arxiv.org/html/1506.02438v6)。
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015；核对版本：arXiv v5，2017 年 4 月 20 日。第 3–6 节与附录 C：性能界、替代目标、实用约束及近似更新。[论文](https://arxiv.org/html/1502.05477v5)。
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017；核对版本：arXiv v2，2017 年 8 月 28 日。第 2–5 节、式 (6)–(9) 与算法 1。PDF 是可用的全文来源；该版本的实验性 HTML 不含论文正文。[论文](https://arxiv.org/pdf/1707.06347v2)。
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022；核对版本：arXiv v1。第 3.5 节、式 (2) 与附录 C.4：基于 PPO 的语言模型训练与 PPO-ptx。[论文](https://arxiv.org/html/2203.02155v1)。
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023；核对版本：arXiv v2。第 3.2.3 节记录了迭代式拒绝采样微调，以及后续与 PPO 的结合。[报告](https://arxiv.org/html/2307.09288v2)。
6. OpenAI. *Learning to reason with LLMs*. 2024 年 9 月 12 日。公开介绍了 o1 的大规模推理 RL，但未说明策略优化器。[官方文章](https://openai.com/index/learning-to-reason-with-llms/)。

有限时域 GAE 展开、价值误差分解、伯努利信赖域计算，以及三个回答的 PPO 示例，都是本补充教材的推导算例。其数值是教学选择，并非已报告的大模型实验结果。

---

[上一章：奖励与 KL 正则化](12-reward-and-kl.md) · [目录](../README.md) · [下一章：直接偏好优化](14-direct-preference-optimization.md)
