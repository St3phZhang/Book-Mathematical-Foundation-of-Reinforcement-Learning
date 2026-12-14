# 第 13 章 从优势估计到 PPO 与 RLHF

> 本章接续原书第 9 章的策略梯度、第 10 章的 actor–critic，以及第 12 章的 KL 正则化奖励。学习目标是：理解 GAE 怎样估计优势；分清重要性采样与局部替代目标；推导 TRPO 的更新思想和 PPO 的裁剪目标；把这些组件组织成一轮完整的语言模型 RLHF 训练。

## 13.1 三个相互独立的问题

原书给出的策略梯度更新需要用样本估计梯度。应用到语言模型以后，一条回答可能很长，采样也可能比一次训练前向计算昂贵。我们因此面临三个问题。

1. 同一个最终奖励怎样转换成各 token 的更新信号？
2. 一批回答能否用于多次参数更新？
3. 怎样减轻一次更新过大带来的性能下降？

本章依次引入优势估计、旧策略上的替代目标、信赖域与裁剪。GAE、TRPO 和 PPO 分别处理其中不同的部分，它们也可以与其他组件组合使用。[1–3]

默认设定是有限时域、$`\gamma=1`$。语言模型生成回答时，状态为 $`s_t=(x,a_{\lt t})`$。冻结奖励模型 $`r_\psi`$ 和参考策略 $`\pi_{\mathrm{ref}}`$，使用第 12 章的正则化奖励

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

$`\pi_{\mathrm{old}}`$ 是本轮采样前保存的策略快照。本章首先假设回答确实按照它采样；温度、top-p 和异步旧版本造成的行为分布差异将在第 19 章处理。

## 13.2 回顾策略梯度与优势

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

最后一步使用完整回答的 log 概率等于 token log 概率之和。对于一般的逐步奖励，动作无法改变已经发生的奖励，取条件期望可消去过去奖励与当前 score-function 的乘积，得到 reward-to-go 形式：

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

这里没有折扣。若目标明确采用 $`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$，相应展开还要包含外层时间权重 $`\gamma^{t-1}`$；有些教材把这个权重吸收进状态访问分布。不能只在 $`G_t`$ 中加入折扣，再不加说明地使用同一个起始状态目标。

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

第 12 章已经说明 KL 奖励显含参数时的总导数。对于冻结奖励模型和参考模型，在当前策略点可以将正则化回报停止梯度后使用 score-function；本章固定旧策略奖励、再执行多次更新，是围绕该点建立的局部优化过程。

## 13.3 广义优势估计 GAE

### 13.3.1 一步与多步估计

本节的 $`r_t^{\mathrm{reg}}`$ 是式 (13.1) 已经使用冻结旧策略构造的正则化奖励。为了显式区分折扣，定义

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

设 $`V_{\phi_{\mathrm{old}}}`$ 是采样时保存的价值模型，简写为 $`V_{\mathrm{old}}`$。它估计相同奖励与折扣下的 $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$；本章主要算例使用 $`\gamma=1`$。一步 TD 残差为

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

真正终止后令 $`V_{\mathrm{old}}(s_{T+1})=0`$。如果 $`V_{\mathrm{old}}`$ 恰好等于旧策略的真实价值，$`\delta_t`$ 在给定 $`(s_t,a_t)`$ 后的条件期望就是旧策略优势。如果价值估计有误，一步估计也会带入这种误差。

一个 $`n`$ 步估计可以写成

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^n V_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

将式 (13.4) 连续相加，中间价值项抵消，得到

```math
\widehat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

较短的估计更多依赖价值模型；较长的估计使用更多实际奖励，同时暴露于更多未来随机性。GAE 用一个参数 $`\lambda\in[0,1]`$ 将不同长度的估计组合起来。[1]

### 13.3.2 从混合多步估计到递推式

设当前位置距离终止还有 $`H_t=T-t+1`$ 个动作。对 $`n\lt H_t`$ 的估计赋权 $`(1-\lambda)\lambda^{n-1}`$，最后的 $`H_t`$ 步估计赋权 $`\lambda^{H_t-1}`$。这些权重之和为 1。把式 (13.6) 代入，$`\delta_{t+l}`$ 的总系数为

```math
\gamma^l\left[(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}+\lambda^{H_t-1}\right]
=(\gamma\lambda)^l.
```

所以

```math
\boxed{
\widehat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\qquad
\widehat A_t^{\mathrm{GAE}}=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
}
\qquad\text{(13.7)}
```

第二个形式可以从后向前在线性时间内计算。在轨迹结束处令 $`\widehat A_{T+1}=0`$；跨越不同回答时必须重新置零，不能把相邻样本连成同一条轨迹。

- 当 $`\lambda=0`$，只保留一步 TD 残差。
- 当 $`\lambda=1`$，在完整终止轨迹上得到 $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$。
- 当 $`0\lt\lambda\lt1`$，不同长度估计共同参与。

通常用偏差与方差的折衷解释 $`\lambda`$，但要区分“优势数值有偏”与“策略梯度有偏”。完整终止轨迹上的 $`\lambda=1`$ 给出 $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$：即使价值估计不准确，它仍只是与当前动作无关的基线，因此按第 13.2 节所述时间权重构造的 on-policy 策略梯度估计保持无偏。$`\lambda\lt1`$ 则使用后续状态的估计值，后续状态受当前动作影响，价值误差可能进入期望策略梯度。如果价值函数准确且采样匹配，各个 $`\lambda`$ 都可给出正确的优势条件期望。不存在一个对所有任务最好的 $`\lambda`$。

---

**选读：价值误差从哪里进入 GAE？**

记 $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$，终止状态满足 $`e=0`$。将近似价值与真实价值分别代入式 (13.7)，二者差为

```math
\widehat A_t[V_{\mathrm{old}}]-\widehat A_t[V^{\pi_{\mathrm{old}}}]
=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
```

这是把相邻 TD 残差中的价值误差合并后的结果。第一项只依赖当前状态，乘上当前 score-function 后期望为零。后面各项涉及动作之后访问的状态，通常不能同样消去；当 $`\lambda=1`$ 时，它们全部消失。若轨迹只在系统边界截断且后继价值误差不为零，还需保留边界项 $`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$。这个分解说明了为何终止规则和 bootstrap 精度会改变偏差。

---

### 13.3.3 手算三个 token 的优势

考虑 `R D STOP`，本章教学奖励为最终得分 2。假设本轮 $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$，沿这条回答的 KL 奖励为零，因此逐步奖励为 $`(0,0,2)`$。设价值估计为

```math
V_{\mathrm{old}}(s_1)=1.2,\quad
V_{\mathrm{old}}(s_2)=1.5,\quad
V_{\mathrm{old}}(s_3)=1.8,\quad V_{\mathrm{old}}(s_4)=0.
```

取 $`\gamma=1`$，TD 残差为

```math
\delta_1=0.3,\qquad \delta_2=0.3,\qquad\delta_3=0.2.
```

取 $`\lambda=0.5`$，从后向前计算：

```math
\widehat A_3=0.2,
\quad\widehat A_2=0.3+0.5\times0.2=0.4,
\quad\widehat A_1=0.3+0.5\times0.4=0.5.
```

相应的价值学习目标可以取

```math
\widehat V_t=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

即 $`(1.7,1.9,2.0)`$。这里 $`\mathrm{sg}`$ 表示停止梯度，更新 critic 时将这个回归目标视为常数。若 $`\lambda=1`$，优势变成 $`(0.8,0.5,0.2)`$，三个价值目标都等于实际回报 2；若 $`\lambda=0`$，优势就是 $`(0.3,0.3,0.2)`$。

**价值误差如何改变期望更新。** 回到整棵网格前缀树，令旧回答概率为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，保持 $`\gamma=1`$、$`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$。根状态选择 `R` 的概率为 $`p=\sigma(\alpha)=0.75`$。其中，`R` 分支包含概率 0.5、奖励 2 和概率 0.25、奖励 0 的两条回答，`D` 分支包含概率 0.25、奖励 1 的回答。因此，两个后继前缀的真实价值为 $`V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3`$、$`V^\pi(D)=1`$，所以

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

现在使用 $`V_{\mathrm{old}}(s_1)=1.25`$、$`V_{\mathrm{old}}(R)=2`$、$`V_{\mathrm{old}}(D)=1`$ 的 critic。第一步选择 `R`、`D` 后的 TD 残差分别为 $`0.75`$、$`-0.25`$。把它们乘上对应的 score，再取期望，得到

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

因此，即使 rollout 数量无限增加，$`\lambda=0`$ 仍会高估这个梯度。使用完整轨迹和 $`\lambda=1`$ 时，后续价值项逐项抵消，期望恢复为 $`0.0625`$。这个例子只验证 bootstrap 偏差，没有比较两种估计器的方差。

**终止与截断。** 真正 EOS 终止之后没有未来收益，价值设为零。若系统只切断了一段仍将继续的环境轨迹，通常需要用边界价值 bootstrap。若任务明确定义“超过长度限制即终止并评分”，则必须按照这个任务定义给出终止奖励。两种情况不能使用同一个含糊的 `done` 标志代替解释。

## 13.4 为什么要保存旧策略

假设回答来自 $`\pi_{\mathrm{old}}`$，参数却已经更新为 $`\theta`$。定义 token 概率比

```math
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}.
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

这里的 $`\widehat A_t`$ 在优化过程中固定。对其求导，并在 $`\theta=\theta_{\mathrm{old}}`$ 处代入 $`\rho_t=1`$，

```math
\left.\nabla_\theta L^{\mathrm{sur}}\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\widehat A_t
\right]_{\theta_{\mathrm{old}}}.
\qquad\text{(13.11)}
```

当优势估计满足相应的准确性条件时，这就是采样点上的优势策略梯度。若 GAE 使用不准确的 bootstrap 值，式 (13.11) 会保留估计器自身的偏差；保存旧策略不能消除它。

式 (13.10) 仍沿用旧策略诱导的前缀分布。一个 token 比率只修正给定前缀下的动作概率，没有修正到达这个前缀的概率。

可以从一个精确恒等式看清这项近似。固定不依赖参数的奖励，使用准确的旧策略优势、完整有限轨迹和相同的初始状态分布，则

```math
\begin{aligned}
\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t)
&=\mathbb E_{\tau\sim\pi}\sum_t
\left[r_t+V^{\pi_{\mathrm{old}}}(s_{t+1})-V^{\pi_{\mathrm{old}}}(s_t)\right]\\
&=J(\pi)-\mathbb E_{s_1}V^{\pi_{\mathrm{old}}}(s_1)
=J(\pi)-J(\pi_{\mathrm{old}}).
\end{aligned}
```

第一步使用旧策略的 Bellman 定义与条件期望，第二步将相邻价值项抵消，并使用终止价值为零。把左边**新策略**诱导的状态访问权重近似为旧策略权重，再用单步概率比处理动作分布，便得到式 (13.10) 这类局部替代目标。这里的恒等式针对固定奖励；式 (13.1) 的旧策略 KL 奖励在本轮也固定，不能因此把它当成新策略精确的正则化目标。

因此，离开旧策略后，式 (13.10) 通常不等于真实回报，也不等于完整轨迹重要性采样。更新越大，这种局部近似越需要谨慎。

## 13.5 从信赖域到 TRPO

TRPO 的思想是在提高替代目标的同时限制策略变化。一种实用形式是

```math
\max_\theta L^{\mathrm{sur}}(\theta),
\qquad
\mathbb E_{s\sim d_{\mathrm{old}}}
D_{\mathrm{KL}}\big(\pi_{\mathrm{old}}(\cdot\mid s)\|\pi_\theta(\cdot\mid s)\big)
\le\eta_{\mathrm{KL}}.
\qquad\text{(13.12)}
```

$`d_{\mathrm{old}}`$ 是指定的旧策略状态访问分布，$`\eta_{\mathrm{KL}}`$ 是本次更新允许的平均 KL 预算。这个 KL 的分母是新策略；它与第 12 章相对于固定参考策略的目标正则项承担不同职责。[2]

在旧参数附近，令 $`\Delta=\theta-\theta_{\mathrm{old}}`$。把目标作一阶近似，把 KL 作二阶近似，得到

```math
\max_\Delta g^\top\Delta,
\qquad\tfrac12\Delta^\top F\Delta\le\eta_{\mathrm{KL}},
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

例如在一个前缀只有两个动作，令 $`p=\sigma(\theta)`$。两种动作的 score 分别为 $`1-p`$ 与 $`-p`$，所以 $`F=p(1-p)^2+(1-p)p^2=p(1-p)`$。若旧概率 $`p=1/2`$、只有第一个动作奖励为 1，则 $`g=p(1-p)=1/4`$。取 $`\eta_{\mathrm{KL}}=0.005`$，式 (13.14) 给出 $`\Delta^*=0.2`$，新概率约为 $`0.5498`$。读者可以直接计算新旧二项分布的 KL 来检查局部近似，而不必先操作大矩阵。若 $`g=0`$，这个局部线性模型没有指定的改善方向，应保持 $`\Delta=0`$，不能使用含零分母的式 (13.14)。

实际算法用矩阵向量积和共轭梯度等方法近似计算方向，并用阻尼、线搜索处理近似误差。神经网络参数存在冗余时，$`F`$ 也未必可逆，式 (13.14) 不能直接照搬为求矩阵逆的代码。

TRPO 的理论分析为限制更新提供了依据，但理想分析中的分布、最大状态偏移约束与实际算法采用的平均约束、有限样本估计和近似求解有差别。不能据此声称任意一次实际训练更新都必然提高真实回报。

## 13.6 PPO 的裁剪目标

PPO-Clip 用更简单的一阶优化目标处理过大的更新倾向。[3] 对一个样本定义

```math
\ell_t^{\mathrm{clip}}(\theta)
=\min\left(
\rho_t(\theta)\widehat A_t,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right),
\qquad\text{(13.15)}
```

并最大化这些样本项的指定加权平均。为与有限时域目标保持一致，本章默认对每个回答的 token 项求和，再对回答求平均：

```math
L^{\mathrm{clip}}(\theta)
=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}\ell_{i,t}^{\mathrm{clip}}(\theta).
\qquad\text{(13.16)}
```

归一化方式是目标的一部分。如果给每条回答除以它自己的长度，就改变了不同长度回答的相对权重。把整个批次除以总 token 数与除以回答数，在单个固定批次只是尺度差异，但跨批次尺度可能变化，也影响其他损失的相对强度。第 16 章会专门分析这个问题。

### 13.6.1 为什么要同时使用 clip 和 min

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

增加一个好动作的概率有利于目标，但超过上阈值后，该样本不再为继续增加提供收益。

当 $`A\lt0`$ 时，

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
(1-\epsilon)A,&\rho\lt1-\epsilon,\\
\rho A,&\rho\ge1-\epsilon.
\end{cases}
\qquad\text{(13.18)}
```

降低一个差动作的概率有利于目标，但低于下阈值后，该样本不再为继续降低提供收益。反过来，如果增加差动作的概率，即使超过上阈值，原始项仍会惩罚这种变化。

例如 $`\epsilon=0.2`$：

| 优势 $`A`$ | 比率 $`\rho`$ | 未裁剪项 $`\rho A`$ | 裁剪目标 | 含义 |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | 好动作概率增加过多，收益封顶 |
| 2 | 0.6 | 1.2 | 1.2 | 好动作概率被降低，保留损失 |
| -2 | 0.6 | -1.2 | -1.6 | 差动作概率降低过多，收益封顶 |
| -2 | 1.4 | -2.8 | -2.8 | 差动作概率被增加，保留惩罚 |

只使用 $`\mathrm{clip}(\rho)A`$，会同时抹掉某些不利方向上的惩罚；取 `min` 正是为了保留这些惩罚。

### 13.6.2 裁剪没有提供什么保证

式 (13.15) 保证每个裁剪样本项不高于对应的未裁剪样本项。这个“下界”针对替代目标，不能直接升级为真实回报的全局下界。

PPO 也没有将所有概率比强制投影到 $`[1-\epsilon,1+\epsilon]`$。参数由许多样本共享，一个样本自己的梯度变为零之后，其他样本的更新仍会改变它的概率。未采样动作的概率同样可能变化。因此常见实现还监控相对于旧策略的 KL，并可能在偏移过大时提前停止本轮更新。

## 13.7 一个可完整核算的回答级 PPO 例子

为直接看清目标，暂时将三个完整回答作为一个上下文 bandit 的三个动作，省略 token 内部结构。设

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
L^{\mathrm{clip}}=0.5\times0.9+0.25\times(-0.25)+0.25\times(-1)=0.1375.
```

未裁剪替代目标为 $`0.2`$。两者的差别来自 $`y_C`$：它的概率已经降低很多，裁剪目标不再鼓励这个样本继续降低。

这个例子可枚举所有动作，因此可以额外检查真正的正则化目标。取 $`\beta=1`$，新策略的期望奖励为 1.45，KL 约为 $`0.032769`$，目标值约为 $`1.417231`$，高于旧值 1.25。这个数值检查验证了本例的变化；它不证明任意神经网络 PPO 更新都有同样结果。

## 13.8 完整 RLHF 中各组件如何配合

下面的五个角色应分开理解。它们不必对应五份同时驻留显存的独立大模型。

| 角色 | 是否在本轮内更新 | 作用 |
|---|---|---|
| 当前策略 $`\pi_\theta`$ | 是 | 计算新 log 概率并接受策略更新 |
| 旧策略 $`\pi_{\mathrm{old}}`$ | 否 | 产生 rollout，提供概率比分母 |
| 参考策略 $`\pi_{\mathrm{ref}}`$ | 否 | 定义回答偏离初始行为的代价 |
| 奖励模型 $`r_\psi`$ | 通常否 | 评价完整回答 |
| 价值模型 $`V_\phi`$ | 是 | 预测剩余收益、支持优势估计 |

旧策略只需为这批数据保存相应的 log 概率；价值旧预测也可保存为张量。参考策略与旧策略即使在第一轮数值相同，后续通常也会分离。

价值损失可以使用

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ 停止梯度}.
\qquad\text{(13.19)}
```

策略损失采用最小化形式 $`L_\pi=-L^{\mathrm{clip}}`$。可选的熵奖励、价值裁剪、奖励归一化或辅助监督损失都需要单独说明；它们不是式 (13.15) 自动包含的组成部分。策略和价值网络若共享参数，价值损失也会通过共享部分影响策略。

InstructGPT 还研究了把预训练语言建模梯度混入后训练的 PPO-ptx。[4] 用本书符号表示，目标为

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad\alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

第二项仍是预训练数据上的最大似然项。它说明不同训练目标可以混合，并不意味着最大似然预训练本身变成了强化学习。这里使用 $`\alpha_{\mathrm{ptx}}`$，避免与折扣因子 $`\gamma`$ 混淆。

### 算法 13.1：教学版 PPO-RLHF

```text
输入：初始策略 π_θ、价值模型 V_φ、冻结奖励模型 r_ψ、
      固定参考策略 π_ref、提示分布 D、β、ε、λ、学习率。
假设：有限时域 γ = 1；本算法的 rollout 行为分布等于 π_old。
目标：提高第12章的 KL 正则化期望奖励。

重复若干采样轮次：
  1. 保存 π_old ← π_θ，V_old ← V_φ。
  2. 采样提示 x，并按 π_old 生成完整回答，记录 EOS/终止位置。
  3. 在回答 token 上保存旧 logp、参考 logp、旧价值预测。
  4. 计算回答奖励；按式 (13.1) 构造逐 token 正则化奖励。
  5. 从每条回答末端反向计算 TD 残差与 GAE。
     保存 A_hat 和 V_target = A_hat + V_old，全部停止梯度。
  6. 对这批数据执行有限次小批更新：
       a. 在已保存的回答前缀上计算当前策略 logp。
       b. ρ ← exp(logp_current - logp_old)。
       c. 按式 (13.15) 计算裁剪项，明确 mask 与聚合方式。
       d. 最小化 L_π = -L_clip，更新 θ。
       e. 最小化 L_V，更新 φ。
       f. 监测旧策略 KL、裁剪比例和数值异常；按预设条件停止本轮。
  7. 丢弃或按明确的离策略规则处理旧数据，重新采样下一轮。

输出：训练后的策略与训练记录。
```

提示 token、padding token 和工具返回的观测 token 不能混入这里的回答动作损失。EOS 本身是策略选择的终止动作，应按具体任务定义一致处理。

## 13.9 问题与回答

**PPO 是否就是 RLHF？** PPO 是策略优化算法；RLHF 描述从人类反馈得到目标并训练策略的过程。RLHF 可以使用其他策略优化器，PPO 也可以优化程序校验奖励等非人工信号。

**为什么 PPO 需要 critic，而 REINFORCE 可以不需要？** Critic 提供价值基线和 bootstrap 估计，用计算与拟合误差换取潜在的方差降低。PPO 的裁剪公式本身只需要优势估计，不强制优势必须来自独立 critic。第 15 章会讨论不训练 critic 的估计方法。

**调小 $`\epsilon`$ 是否等于增大参考 KL 系数 $`\beta`$？** 二者影响不同对象。$`\epsilon`$ 作用于相对于旧策略的局部更新，$`\beta`$ 定义相对于固定参考策略的训练目标。多次很小的局部更新仍可能逐渐离参考策略很远。

**为什么不能每次更新后用当前 logp 覆盖旧 logp？** 这样会改变概率比分母，使它不再代表生成这批回答的分布。使用未改变的旧检查点重新计算 logp 是合法的；已经缓存这些数值时通常无须重复计算。需要固定的是分母所代表的采样分布。

**奖励模型和 critic 能否共用初始权重？** 可以作为初始化选择，但训练目标和后续职责仍不同。把二者长期当成同一个未区分的分数，会混淆任务评价与当前策略剩余收益预测。

## 13.10 习题与解题要点

### 习题 13.1：GAE 的两个端点

使用 §13.3.3 的奖励与价值，分别计算 $`\lambda=0`$ 和 $`\lambda=1`$ 的优势，并解释差别。

**解题要点。** $`\lambda=0`$ 为 $`(0.3,0.3,0.2)`$；$`\lambda=1`$ 为 $`(0.8,0.5,0.2)`$。后者等于实际回报减当前价值，前者只使用一步奖励与下一状态的价值估计。

### 习题 13.2：裁剪方向

设 $`A=-3`$、$`\epsilon=0.2`$。分别求 $`\rho=0.5`$ 与 $`\rho=1.5`$ 时的裁剪目标。

**解题要点。** 前者 $`\min(-1.5,-2.4)=-2.4`$；后者 $`\min(-4.5,-3.6)=-4.5`$。差动作的概率增加时，惩罚不会被上端裁剪抹掉。

### 习题 13.3：token 比率与整段比率

一条三 token 回答的概率比分别为 $`1.1,0.9,1.2`$。求精确整段重要性权重，并判断平均比率是否可替代它。

**解题要点。** 精确权重为 $`1.1\times0.9\times1.2=1.188`$，平均比率为 $`1.0667`$。二者对应不同数学量，平均值不能自动继承精确重要性采样恒等式。

### 习题 13.4：替代目标在旧策略点的梯度

证明 $`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$，并据此解释式 (13.11)。

**解题要点。** 分母为常数，直接求导即可。代入旧策略点的 $`\rho_t=1`$，得到优势加权的 score-function。优势必须停止梯度。

### 习题 13.5：两种 KL 的职责

某模型每轮与上一轮的 KL 都很小，但与初始 SFT 模型的 KL 已经很大。这个观测与 PPO 的裁剪矛盾吗？

**解题要点。** 不矛盾。局部小更新可以累积为整体大变化，且裁剪本身也不保证每轮 KL 的硬上界。需要另外观察固定参考策略正则项和实际质量指标。

## 本章文献

1. Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation**，2015；本文核对 arXiv v6，2018。§3 的多步优势与 GAE。<https://arxiv.org/html/1506.02438v6>
2. Schulman et al. **Trust Region Policy Optimization**，ICML 2015；本文核对 arXiv v5，2017。§3–4、附录 C 的替代目标、约束与近似更新。<https://arxiv.org/abs/1502.05477v5>
3. Schulman et al. **Proximal Policy Optimization Algorithms**，2017，arXiv v2。§2–5、式 (6)–(9) 与 Algorithm 1。本章教学伪代码固定了有限时域、奖励构造和 mask 约定，不代表所有框架的默认配置。<https://arxiv.org/pdf/1707.06347v2>
4. Ouyang et al. **Training language models to follow instructions with human feedback**，2022，arXiv v1。§3.5、式 (2)、附录 C.4。<https://arxiv.org/html/2203.02155v1>

---

[上一章：奖励与 KL 正则化](12-reward-and-kl.md) · [目录](../README.md) · [下一章：直接偏好优化](14-direct-preference-optimization.md)
