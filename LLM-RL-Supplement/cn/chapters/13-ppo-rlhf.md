# 第 13 章 从优势估计到 PPO 与 RLHF

> 本章接续原书第 9 章的策略梯度、第 10 章的 actor–critic 方法，以及本补充教材第 12 章的 KL 正则化奖励。我们将推导广义优势估计，分清精确的重要性采样与局部替代目标，解释信赖域更新和裁剪更新，最后把这些组件拼成一轮完整的语言模型 RLHF 训练。

## 13.1 三个需要分别处理的问题

策略梯度要靠样本来估计。到了语言模型这里，一条回答可能很长，生成它往往比做一次训练前向计算更贵，于是马上会遇到三个问题。

1. 奖励只在回答结束时给出一次，各个 token 的更新信号从哪里来？
2. 一批回答来之不易，能不能用它做多次参数更新？
3. 某一次更新步子太大、把策略改坏了，怎么降低这种风险？

本章依次回答：用优势估计分配信号，用旧策略数据上的替代目标重复利用样本，用信赖域或裁剪限制步幅。GAE、TRPO 和 PPO 各自解决其中一部分，也可以与其他组件搭配使用 [1–3]。

默认设定是有限时域、$`\gamma=1`$。语言模型生成回答时，状态为 $`s_t=(x,a_{\lt t})`$。奖励模型 $`r_\psi`$ 和参考策略 $`\pi_{\mathrm{ref}}`$ 都已冻结，奖励沿用第 12 章的正则化形式：

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}
{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

其中 $`\pi_{\mathrm{old}}`$ 是本轮采样前保存的旧策略快照。本章先假设回答确实由它采样得到；温度、top $`p`$ 采样和异步策略版本带来的变化留到第 19 章处理。

## 13.2 策略梯度与优势

先从第一个问题开始。假设任务奖励只在整段回答结束后给出，且不显含策略参数，目标就是

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,y\sim\pi_\theta}[R(x,y)].
```

在有限的回答空间上展开求导，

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

这里每个 token 都乘上了同一个 $`R(x,y)`$。如果奖励是逐步给出的，还可以做得更细：动作 $`a_t`$ 改变不了已经收到的奖励，取条件期望后，过去奖励与当前得分函数的乘积为零，只剩下从当前时刻算起的回报（reward-to-go）：

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

式 (13.3) 不含折扣。如果目标改成 $`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$，第 $`t`$ 时刻的梯度项还要乘上外层因子 $`\gamma^{t-1}`$，有些教材把这个因子吸收进状态访问测度。只在 $`G_t`$ 内部加折扣而漏掉外层因子，得到的就不是这个目标的梯度了。

$`G_t`$ 的数值里有很大一部分与当前动作无关：在一个本来就容易得分的状态，选什么动作回报都高。能不能把这部分减掉？给定状态，任何与当前动作无关的基线 $`b(s)`$ 都满足

```math
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta1=0.
\end{aligned}
```

所以把 $`G_t`$ 换成 $`G_t-b(s_t)`$，期望梯度不变。最自然的基线是价值函数，由此引出优势函数

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

它衡量当前动作比该状态的平均表现好多少。真实的优势只能估计，估计方式会影响偏差、方差和计算成本，这是下一节的主题。

还要交代一下 KL 奖励。第 12 章已经检查过 KL 奖励显含策略参数时的总导数：任务奖励与参考策略冻结时，在当前策略点上，同策略的得分函数估计可以直接使用停止梯度的正则化回报。本章把由 $`\pi_{\mathrm{old}}`$ 算出的奖励固定下来，围绕这一点做多次更新，因此得到的是一个局部的优化过程。

## 13.3 广义优势估计 GAE

### 13.3.1 一步与多步估计

本节的 $`r_t^{\mathrm{reg}}`$ 就是式 (13.1) 中用冻结旧策略算好的正则化奖励。为了看清折扣出现在哪里，保留一般的 $`\gamma`$，定义

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

设 $`V_{\phi_{\mathrm{old}}}`$ 是采样时保存的价值模型（即 critic），简写为 $`V_{\mathrm{old}}`$。它估计的是同一套奖励与折扣下的 $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$；本章主要算例使用 $`\gamma=1`$。有了它，走一步就能给出一个优势估计，即 TD 残差

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

真正终止后令 $`V_{\mathrm{old}}(s_{T+1})=0`$。如果 $`V_{\mathrm{old}}`$ 恰好等于旧策略的真实价值，那么给定 $`(s_t,a_t)`$ 时，$`\delta_t`$ 的条件期望就是旧策略的优势；如果价值估计有误，误差也会跟着进入 $`\delta_t`$。

不想这么依赖价值模型，可以多看几步实际奖励，再接上价值估计。$`n`$ 步估计为

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

它与 TD 残差有什么关系？把连续 $`n`$ 个残差加起来，中间的价值项两两抵消，得到

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

步数短，估计主要靠价值模型；步数长，用到的实际奖励更多，但也把更多未来的随机性带了进来。与其挑定一个 $`n`$，不如把各种长度混合起来，用一个参数 $`\lambda\in[0,1]`$ 调节比例，这就是 GAE [1]。

### 13.3.2 从混合多步估计到递推式

具体怎样混合？设从当前位置到终止还有 $`H_t=T-t+1`$ 个动作。对 $`n\lt H_t`$ 的 $`n`$ 步估计赋权 $`(1-\lambda)\lambda^{n-1}`$，最后的 $`H_t`$ 步估计赋权 $`\lambda^{H_t-1}`$，权重之和为 1。把式 (13.6) 代入，$`\delta_{t+l}`$ 的总系数为

```math
\gamma^l\left[
(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}
+\lambda^{H_t-1}
\right]
=(\gamma\lambda)^l.
```

于是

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

右边的递推形式更便于实现：从后向前扫一遍，线性时间就能算完。起点是 $`\widehat A_{T+1}=0`$；换到下一条回答时必须重新置零，否则就把批次里相邻的两条样本接成了一条轨迹。

看两个端点。$`\lambda=0`$ 只保留一步 TD 残差；$`\lambda=1`$ 在完整终止的轨迹上给出 $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$；中间的取值混合了不同长度的估计。

通常说 $`\lambda`$ 在偏差与方差之间权衡，这里的“偏差”其实有两种：优势数值的偏差，和策略梯度的偏差。

- 取 $`\lambda=1`$ 时，如果基线不准，$`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ 作为真实优势的数值估计一般是有偏的。但基线在当前状态下与动作无关，只要时间权重按第 13.2 节处理，同策略的策略梯度估计仍然无偏。
- 取 $`\lambda\lt1`$ 时，估计里用到了后续状态的价值，而走到哪个后续状态取决于当前动作，所以这些状态上的价值误差可能进入期望梯度。

如果价值函数精确且采样匹配，任何 $`\lambda`$ 给出的优势条件期望都是正确的。实际中价值函数总有误差，合适的 $`\lambda`$ 因任务而异。

---

**选读：价值误差从哪里进入 GAE？**

记 $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$，终止状态满足 $`e=0`$。分别用近似价值和精确价值构造 GAE，二者之差为

```math
\widehat A_t[V_{\mathrm{old}}]
-\widehat A_t[V^{\pi_{\mathrm{old}}}]
=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
```

把相邻 TD 残差中的价值误差合并，就能得到这个恒等式。第一项只依赖当前状态，乘上当前得分函数后期望为零。后面各项涉及当前动作之后才访问的状态，一般消不掉；只有 $`\lambda=1`$ 时它们才全部消失。

如果片段在系统边界被截断，且后续的价值误差不为零，还要保留边界项 $`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$。可见，终止怎样定义、自举值准不准，都会影响偏差。

---

### 13.3.3 手算三个 token 的优势

下面用一条具体的回答把递推走一遍。考虑 `R D STOP`，终局任务奖励为 2。假设本轮 $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$，沿这条回答的 KL 惩罚为零，逐步奖励就是 $`(0,0,2)`$。再设价值模型给出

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

![图 13.1：R D STOP 三步的奖励、价值、TD 残差与从后向前的优势递推](../../examples/figures/gae-timeline-cn.svg)

**图 13.1** 回答 `R D STOP` 的 GAE 计算，$`\gamma=1`$、$`\lambda=0.5`$。先由奖励和相邻两个价值得到每一步的 TD 残差，再从最后一步向前递推，每退一步，把后一步的优势乘以 $`\gamma\lambda`$，再加上当前残差。

见图 13.1：最终奖励只出现在第三步，前两步的优势却也是正的。这一方面是因为价值预测沿途在升高，另一方面是因为递推把后面的残差传了回来。

算好优势，价值模型的回归目标也随之确定，可以取

```math
\widehat V_t
=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

其中 $`\mathrm{sg}`$ 是第 11 章的停止梯度，更新价值模型时目标保持不变。这里得到 $`(1.7,1.9,2.0)`$。换成 $`\lambda=1`$，优势为 $`(0.8,0.5,0.2)`$，三个价值目标都等于实际回报 2；换成 $`\lambda=0`$，优势就是 $`(0.3,0.3,0.2)`$。

**价值误差如何改变期望更新。** 上面说 $`\lambda\lt1`$ 时价值误差可能进入期望梯度，可以用整棵网格前缀树算出来。令旧回答概率为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，仍取 $`\gamma=1`$、$`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$。在根状态选择 `R` 的概率为 $`p=\sigma(\alpha)=0.75`$。`R` 分支下有两条回答，概率 0.5 的奖励为 2，概率 0.25 的奖励为 0；`D` 分支下只有一条，概率 0.25、奖励为 1。因此两个后继前缀的真实价值为 $`V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3`$、$`V^\pi(D)=1`$，真实梯度为

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

现在换一个不准的价值模型：$`V_{\mathrm{old}}(s_1)=1.25`$、$`V_{\mathrm{old}}(R)=2`$、$`V_{\mathrm{old}}(D)=1`$，它高估了 `R` 之后的价值。第一步选择 `R`、`D` 后的 TD 残差分别为 $`0.75`$、$`-0.25`$，乘上各自的得分函数再取期望，

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

结果是真实梯度的三倍，采样再多轨迹也纠正不了。改用完整轨迹和 $`\lambda=1`$，后续价值项逐项抵消，期望又回到 $`0.0625`$。这里比较的只是自举带来的偏差，没有涉及方差。

**终止与截断。** 上面的计算令终止后的价值为零，用的是真正的终止：EOS 之后不再有奖励。如果系统只是从一条还会继续的环境轨迹中截取一段，边界处通常要用价值估计自举。如果任务规定达到长度预算就算结束并在那里评分，则按终止处理。代码里只有一个 `done` 标志时，先弄清它指的是哪一种。

## 13.4 为什么要保存旧策略

接下来看第二个问题：同一批回答能不能多用几次？麻烦在于，第一次更新之后，参数已经变成 $`\theta`$，而回答来自 $`\pi_{\mathrm{old}}`$。为了比较二者，定义 token 概率比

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

只要支持集覆盖且期望存在，就有 $`\mathbb E_{\pi_\theta}f=\mathbb E_{\pi_{\mathrm{old}}}[wf]`$。问题是长回答包含很多个概率比，它们的乘积方差可能很大。

PPO 因此不用这个乘积，改用一个局部的替代目标，每个 token 只乘自己的概率比：

```math
L^{\mathrm{sur}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[\sum_t\rho_t(\theta)\widehat A_t\right].
\qquad\text{(13.10)}
```

优化过程中 $`\widehat A_t`$ 保持固定。对它求导，再代入 $`\theta=\theta_{\mathrm{old}}`$ 处的 $`\rho_t=1`$，

```math
\left.\nabla_\theta L^{\mathrm{sur}}\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\widehat A_t
\right]_{\theta_{\mathrm{old}}}.
\qquad\text{(13.11)}
```

也就是说，只要优势估计满足前述准确性条件，替代目标在采样点处的梯度就是我们想要的优势加权策略梯度。

离开采样点以后呢？式 (13.10) 里的前缀仍按旧策略分布。token 概率比修正的是**给定前缀后**的动作分布，到达这个前缀的概率是否变化，它并不处理。

究竟漏掉了什么，可以从一个精确恒等式看出来。假设奖励固定且不依赖参数，旧策略的优势精确，轨迹是完整的有限时域轨迹，则

```math
J(\pi)-J(\pi_{\mathrm{old}})
=\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t).
```

把优势写成旧策略的 Bellman 形式，再取期望即可验证：

```math
\begin{aligned}
\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t)
&=\mathbb E_{\tau\sim\pi}\sum_t
\left[r_t+V^{\pi_{\mathrm{old}}}(s_{t+1})-V^{\pi_{\mathrm{old}}}(s_t)\right]\\
&=J(\pi)-\mathbb E_{s_1}V^{\pi_{\mathrm{old}}}(s_1)
=J(\pi)-J(\pi_{\mathrm{old}}).
\end{aligned}
```

这里用到了终止价值为零，以及两个策略的初始状态分布相同。注意恒等式中的期望是在**新策略**的轨迹上取的。把其中新策略的状态访问分布换成旧策略的，就得到式 (13.10) 这样的替代目标。所以被忽略的正是状态访问分布的变化。另外，这个恒等式要求奖励固定；式 (13.1) 中的 KL 奖励按旧策略计算并在本轮冻结，与新策略自己的正则化目标并不相同。

新旧策略相差越远，状态访问分布的差别通常越大，用式 (13.10) 判断真实回报是升是降也越不可靠。这就引出第三个问题：怎样控制更新的步幅？

## 13.5 信赖域与 TRPO

信赖域策略优化（Trust Region Policy Optimization，TRPO）的想法很直接：既然替代目标只在旧策略附近可靠，就在提高它的同时限制策略变化。一种实用形式为 [2]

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

这里 $`d_{\mathrm{old}}`$ 是指定的旧策略状态访问分布，有限时域下状态中包含时间；$`\eta_{\mathrm{KL}}`$ 是允许的平均 KL 变化。注意这个 KL 的分母是新策略，约束的是单次更新；第 12 章的 KL 则是目标中的惩罚项，相对的是固定的参考策略。

怎样求解？在旧参数附近，令 $`\Delta=\theta-\theta_{\mathrm{old}}`$。对目标作一阶近似，对 KL 作二阶近似，得到

```math
\max_\Delta g^\top\Delta,\qquad
\tfrac12\Delta^\top F\Delta\le\eta_{\mathrm{KL}},
\qquad\text{(13.13)}
```

其中 $`g`$ 是替代目标的梯度。为什么 KL 要展开到二阶？因为新旧策略相同时 KL 为零，恰好是最小值，一阶导数也为零。记 $`u(s,a)=\left.\nabla_\theta\log\pi_\theta(a\mid s)\right\rvert_{\theta_{\mathrm{old}}}`$，在支持集有限且固定、求导与求和可交换等条件下，二阶矩阵为

```math
F=\mathbb E_{s\sim d_{\mathrm{old}},a\sim\pi_{\mathrm{old}}}
[u(s,a)u(s,a)^\top].
```

这就是 Fisher 信息矩阵；$`\Delta^\top F\Delta`$ 衡量一次参数移动在局部引起多大的分布变化。若 $`F`$ 可逆、$`g\ne0`$，引入乘子 $`\kappa>0`$，对 $`g^\top\Delta-\kappa(\tfrac12\Delta^\top F\Delta-\eta_{\mathrm{KL}})`$ 求导，得到

```math
g-\kappa F\Delta=0,\qquad
\Delta=\kappa^{-1}F^{-1}g.
```

目标是非零的线性函数，最优解一定会用满预算，所以 $`\tfrac{1}{2\kappa^2}g^\top F^{-1}g=\eta_{\mathrm{KL}}`$。解出 $`\kappa`$ 后代回，得到

```math
\Delta^*
=\sqrt{\frac{2\eta_{\mathrm{KL}}}{g^\top F^{-1}g}}\,F^{-1}g.
\qquad\text{(13.14)}
```

可以用一个只有两个动作的前缀检验这个结果。第一个动作的概率写为 $`p=\sigma(\theta)`$，两个动作的得分函数分别为 $`1-p`$ 和 $`-p`$，所以

```math
F=p(1-p)^2+(1-p)p^2=p(1-p).
```

取 $`p=1/2`$，且只有第一个动作有奖励 1，则 $`g=p(1-p)=1/4`$。再取 $`\eta_{\mathrm{KL}}=0.005`$，式 (13.14) 给出 $`\Delta^*=0.2`$，新概率约为 $`0.5498`$。直接计算这两个伯努利分布之间的 KL，约为 $`0.00499`$，与预算 $`0.005`$ 几乎相同，说明这一步的二阶近似相当准确。

推导中还假设了 $`g\ne0`$ 和 $`F`$ 可逆。若 $`g=0`$，局部线性模型没有给出改进方向，直接取 $`\Delta=0`$，不要代入分母为零的式 (13.14)。神经网络参数有冗余，$`F`$ 很可能奇异，而且大到无法显式求逆。所以实际算法只计算 Fisher 矩阵与向量的乘积，用共轭梯度等方法近似求解，再加上阻尼和线搜索。

TRPO 的理论分析说明了为什么要约束更新，但其中的性能保证属于理想情形。实际算法约束的是平均 KL，用的是有限样本和近似求解，所以仍要用真实回报来检查每次更新的效果。

## 13.6 PPO 的裁剪目标

TRPO 要解一个带约束的问题，实现起来比较重。能不能把“不要走太远”直接写进目标，然后只用普通的一阶优化器？PPO-Clip 就是这样做的 [3]。对一个样本，定义

```math
\ell_t^{\mathrm{clip}}(\theta)
=\min\left(
\rho_t(\theta)\widehat A_t,\,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right).
\qquad\text{(13.15)}
```

最大化时还要说明这些项怎样汇总。为了与有限时域的回答目标一致，本章默认先在每条回答内对 token 求和，再对回答取平均：

```math
L^{\mathrm{clip}}(\theta)
=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}
\ell_{i,t}^{\mathrm{clip}}(\theta).
\qquad\text{(13.16)}
```

归一化方式也是更新的一部分。如果每条回答再除以自身长度，长短回答的相对权重就变了。如果把整个批次除以 token 总数，在固定批次内只相当于换了一个共同尺度，但这个尺度逐批变化，还会改变其他损失的相对强弱。第 16 章再仔细分析。

### 13.6.1 为什么同时使用裁剪与最小值？

式 (13.15) 里既有 `clip` 又有 `min`，各起什么作用？固定优势 $`A`$，把它看成概率比 $`\rho`$ 的函数。

当 $`A>0`$ 时，

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
\rho A,&\rho\le1+\epsilon,\\
(1+\epsilon)A,&\rho>1+\epsilon.
\end{cases}
\qquad\text{(13.17)}
```

提高好动作的概率会让这一项增大，直到概率比碰到上阈值。再往上提，这一项就不再增加了。

当 $`A\lt0`$ 时，

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
(1-\epsilon)A,&\rho\lt1-\epsilon,\\
\rho A,&\rho\ge1-\epsilon.
\end{cases}
\qquad\text{(13.18)}
```

降低差动作的概率会让这一项增大，直到概率比降到下阈值。但反过来，如果差动作的概率升高，惩罚一直都在，即使概率比已经超过上阈值。

![图 13.2：优势为正与为负时，裁剪目标随概率比的变化](../../examples/figures/ppo-clip-cn.svg)

**图 13.2** $`\epsilon=0.2`$ 时的裁剪目标，左图取 $`A=2`$，右图取 $`A=-2`$。曲线只在有利方向上变平：好动作在 $`\rho>1.2`$ 之后，差动作在 $`\rho\lt0.8`$ 之后。

见图 13.2，两种情形都只在一侧变平。取几个具体数值核对：

| 优势 $`A`$ | 比率 $`\rho`$ | 未裁剪项 $`\rho A`$ | 裁剪目标 | 含义 |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | 继续提高好动作的概率，不再有额外收益 |
| 2 | 0.6 | 1.2 | 1.2 | 降低好动作的概率仍然吃亏 |
| -2 | 0.6 | -1.2 | -1.6 | 继续降低差动作的概率，不再有额外收益 |
| -2 | 1.4 | -2.8 | -2.8 | 提高差动作的概率仍然受罚 |

如果只用 $`\mathrm{clip}(\rho)A`$，第二行和第四行的惩罚也会被一并抹平。取 `min` 正是为了保留它们。

### 13.6.2 裁剪不能保证什么

裁剪后的每一项都不大于对应的未裁剪项，所以它是替代目标的下界。这个下界只针对替代目标，不能当作真实回报的下界。

裁剪也不会把所有概率比强行拉回 $`[1-\epsilon,1+\epsilon]`$。参数由许多样本共享，一个样本自己的梯度变成零之后，别的样本照样可以改变它的概率，没有采到的动作也会受影响。因此实现中常常监控当前策略相对于旧策略的 KL，偏移过大就提前结束本轮更新。

## 13.7 回答级 PPO 计算

现在用数字把这个目标完整算一遍。为了简单，暂时把每条完整回答当作上下文赌博机的一个动作，不看 token 的内部结构。设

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

未裁剪的替代目标为 $`0.2`$。差别来自 $`y_C`$：它的概率已经降得够多，裁剪目标不再奖励继续降低。

替代目标提高了，真实目标呢？这个例子的回答可以全部枚举，不妨直接算。取 $`\beta=1`$，新的平均奖励为 $`1.45`$，KL 约为 $`0.032769`$，正则化目标约为 $`1.417231`$，高于旧值 $`1.25`$。所以这个候选策略确实更好。一般的 PPO 更新即使提高了替代目标，也可能降低真实目标，又没法这样逐条枚举，所以要靠重新采样来评估。

## 13.8 在 RLHF 中组合各组件

有了优势估计和裁剪目标，就可以把它们放回第 12 章的框架，组成完整的 RLHF 训练。InstructGPT 就是这样做的：先做示范训练和奖励模型训练，再用 PPO [4]。Llama 2-Chat 把 PPO 与拒绝采样微调结合起来，先挑出高奖励回答做监督更新，再用 PPO 继续改进 [5]；筛选会怎样改变数据分布，第 20 章再讲。OpenAI 介绍 o1 时也说明使用了大规模强化学习训练推理，但没有公布具体的策略优化器 [6]。

实现时最容易弄混的是几个模型的身份。下面五个角色要分清，但不必真的在内存里放五个大模型。

| 角色 | 是否在本轮内更新 | 作用 |
|---|---|---|
| 当前策略 $`\pi_\theta`$ | 是 | 计算当前对数概率并接受策略更新 |
| 旧策略 $`\pi_{\mathrm{old}}`$ | 否 | 生成轨迹并提供概率比的分母 |
| 参考策略 $`\pi_{\mathrm{ref}}`$ | 否 | 定义正则化代价 |
| 奖励模型 $`r_\psi`$ | 通常否 | 评价完整回答 |
| 价值模型 $`V_\phi`$ | 是 | 预测剩余回报并支持优势估计 |

例如旧策略，采样后把它的对数概率和当时的价值预测存成张量，后面就不必再留一份模型副本。参考策略与旧策略在第一轮可能相同，之后通常会分开。

除了策略，价值模型也要训练，损失可以取

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ is detached}.
\qquad\text{(13.19)}
```

策略一侧最小化 $`L_\pi=-L^{\mathrm{clip}}`$。熵奖励、价值裁剪、奖励归一化和辅助监督损失都不在式 (13.15) 里，用了就要单独说明。如果策略模型与价值模型共享参数，价值损失也会通过共享部分影响策略。

InstructGPT 还研究了 PPO-ptx，即在后训练中混入预训练的语言建模梯度 [4]。用本教材符号表示，目标为

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad \alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

第二项仍是预训练数据上的最大似然，只是与 RL 目标加在了一起。权重写成 $`\alpha_{\mathrm{ptx}}`$，以免与折扣因子 $`\gamma`$ 混淆。

### 算法 13.1：PPO-RLHF 的教学实现

```text
输入：初始策略 πθ，价值模型 Vφ，冻结的奖励模型 rψ，
      固定参考策略 π_ref，提示分布 D，
      系数 β、ε、λ，以及学习率。
假设：有限时域，γ = 1，采样行为等于 π_old。
目标：提高第 12 章的 KL 正则化期望奖励。

重复若干轮轨迹采样：
  1. 保存 π_old ← πθ 和 V_old ← Vφ。
  2. 采样提示，用 π_old 生成完整回答，
     记录 EOS 与任务终止位置。
  3. 在回答位置上保存旧对数概率、参考对数概率
     和旧价值预测。
  4. 为每条回答评分，用式 (13.1) 构造正则化奖励。
  5. 在每条回答内部从后向前计算 TD 残差和 GAE。
     保存 A_hat 与 V_target = A_hat + V_old；两者都停止梯度。
  6. 执行有限次小批次更新：
       a. 在保存的前缀上计算当前对数概率。
       b. ρ ← exp(logp_current - logp_old)。
       c. 用明确的掩码与聚合方式计算式 (13.15)。
       d. 最小化 Lπ = -L_clip 以更新 θ。
       e. 最小化 LV 以更新 φ。
       f. 监控相对于旧策略的 KL、裁剪比例及数值表现；
          按预设条件提前结束本轮。
  7. 丢弃旧数据，或按明确的离策略规则处理。
     为下一轮采样新的回答。

输出：训练后的策略与训练记录。
```

计算损失时，提示 token、填充位置和工具返回的观测都不是策略选择的动作，要用掩码排除。生成的 EOS 则是策略选择的停止动作，应按任务定义一致处理。不同框架在聚合、奖励和掩码上的默认约定各有差别，复现时先核对这几项。

## 13.9 问答

**问：PPO 与 RLHF 是同一回事吗？**

PPO 是策略优化算法，RLHF 是利用人类反馈构造目标并训练策略的整个过程。RLHF 可以换用别的优化器，PPO 也可以优化程序验证奖励等非人类信号。

**问：为什么 PPO 使用 critic，而 REINFORCE 可以不需要？**

critic 提供价值基线和自举估计，用额外的计算和近似误差换取可能更低的方差。裁剪公式本身只需要优势估计，不管它从哪里来。第 15 章会讨论不训练价值模型的做法。

**问：减小 $`\epsilon`$ 是否等价于增大 $`\beta`$？**

不等价。$`\epsilon`$ 控制每轮相对于旧策略走多远，$`\beta`$ 决定目标中偏离固定参考策略要付多大代价。每轮都只走一小步，走很多轮之后仍然可能离参考策略很远。

**问：为什么不在每次更新后用当前对数概率替换旧对数概率？**

那样会改变概率比的分母，使它不再对应生成这批数据的分布。用未改动的旧检查点重新计算是可以的，只是数值已经缓存时通常没有必要。需要固定的是分母代表的采样分布。

**问：奖励模型与 critic 能否从同一组权重开始？**

可以，这只是初始化的选择。之后两者各有各的目标：奖励模型评价完整回答，critic 估计当前策略下的剩余回报，后者会随策略一起变化。

## 13.10 习题与解答

### 习题 13.1：GAE 的两个端点

使用第 13.3.3 节的奖励与价值，分别计算 $`\lambda=0`$ 和 $`\lambda=1`$ 的优势，并解释差别。

**解答。** $`\lambda=0`$ 为 $`(0.3,0.3,0.2)`$；$`\lambda=1`$ 为 $`(0.8,0.5,0.2)`$。后者等于实际回报减当前价值，前者只使用一步奖励与下一状态的价值估计。

### 习题 13.2：裁剪方向

设 $`A=-3`$、$`\epsilon=0.2`$。分别求 $`\rho=0.5`$ 与 $`\rho=1.5`$ 时的裁剪目标。

**解答。** 前者为 $`\min(-1.5,-2.4)=-2.4`$，后者为 $`\min(-4.5,-3.6)=-4.5`$。差动作的概率增加时，即使超过上阈值，惩罚也不会被裁掉。

### 习题 13.3：token 比率与整段比率

一条三 token 回答的概率比分别为 $`1.1`$、$`0.9`$ 和 $`1.2`$。求精确的回答重要性权重。平均概率比能否替代它？

**解答。** 精确权重为 $`1.1\times0.9\times1.2=1.188`$，平均概率比约为 $`1.0667`$。两者是不同的量，用平均值代替，重要性采样恒等式一般就不再成立。

### 习题 13.4：替代目标在旧策略点的梯度

证明 $`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$，并据此解释式 (13.11)。

**解答。** 分母不依赖 $`\theta`$，直接求导即得。在旧参数处 $`\rho_t=1`$，于是得到优势加权的得分函数。计算时优势必须停止梯度。

### 习题 13.5：两种 KL 的职责

某模型每轮与上一轮的 KL 都很小，但与初始 SFT 模型的 KL 已经很大。这个观测与 PPO 的裁剪矛盾吗？

**解答。** 不矛盾。每轮的小变化可以累积成很大的整体变化，何况裁剪也没有给每轮 KL 设定硬上界。因此还要监控相对于固定参考策略的 KL 和独立的质量指标。

## 参考文献

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. 首次发表于 2015 年；ICLR 2016；核对版本：arXiv v6，2018 年 10 月 20 日。第 3 节：多步估计量、GAE 及其准确性条件。[论文](https://arxiv.org/html/1506.02438v6)。
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015；核对版本：arXiv v5，2017 年 4 月 20 日。第 3–6 节与附录 C：性能界、替代目标、实用约束及近似更新。[论文](https://arxiv.org/html/1502.05477v5)。
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017；核对版本：arXiv v2，2017 年 8 月 28 日。第 2–5 节、式 (6)–(9) 与算法 1。[论文](https://arxiv.org/pdf/1707.06347v2)。
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022；核对版本：arXiv v1。第 3.5 节、式 (2) 与附录 C.4：基于 PPO 的语言模型训练与 PPO-ptx。[论文](https://arxiv.org/html/2203.02155v1)。
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023；核对版本：arXiv v2。第 3.2.3 节：迭代式拒绝采样微调，以及后续与 PPO 的结合。[报告](https://arxiv.org/html/2307.09288v2)。
6. OpenAI. *Learning to reason with LLMs*. 2024 年 9 月 12 日。介绍 o1 的大规模推理 RL。[官方文章](https://openai.com/index/learning-to-reason-with-llms/)。

本章算例的数值均为教学构造。

---

[上一章：从偏好到奖励与 KL 正则化](12-reward-and-kl.md) · [目录](../README.md) · [下一章：训练流程中的直接偏好优化](14-direct-preference-optimization.md)
