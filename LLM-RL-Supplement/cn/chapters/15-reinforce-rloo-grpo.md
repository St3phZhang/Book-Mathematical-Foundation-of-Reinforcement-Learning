# 第 15 章 从 REINFORCE 到 RLOO 与 GRPO

> 本章接续原书第 9、10 章及本补充教材第 13 章。学习目标是：从同一个策略梯度公式出发，理解无价值网络的方法如何构造基线；推导 RLOO 与组均值之间的关系；写出 GRPO 的完整目标，并分清无偏估计、归一化和裁剪各自改变了什么。

## 15.1 动机：每个 token 都需要一个价值估计吗？

第 13 章用价值函数 $`V_\phi(s_t)`$ 估计一个回答前缀还能获得多少收益，再用 GAE 生成每个 token 的优势。在语言任务中，训练这个价值函数也要占用显存、计算和数据。如果奖励只在整个回答完成后才返回，一个自然的问题是：能否直接利用已经获得的完整回答和最终奖励更新策略？

可以。原书第 9 章的 REINFORCE 已经提供了所需工具。完整回答的对数概率可以分解成各 token 对数概率之和，因此一个整段奖励足以构造所有生成动作的策略梯度。价值网络是降低方差和估计未来收益的一种选择，策略梯度公式本身并不要求额外存在一个价值网络。

困难随之转移。若同一道题的不同回答质量差异很大，直接乘最终奖励会产生较大方差；若所有回答得到相同奖励，组内相对比较又可能不产生信号。本章依次处理这两个问题。RLOO、GRPO 和 REINFORCE++ 可以看成对基线、缩放与样本复用的不同选择。[15.1—15.4]

本章先设奖励函数 $`R(x,y)`$ 在一次采样与更新期间固定，令 $`\gamma=1`$，暂不加入 KL。讨论 KL 时会明确恢复正则项。这样的顺序可以把策略梯度的核心与正则化的附加作用分开。

## 15.2 整段回答的策略梯度

给定输入 $`x`$，策略按第 11 章的有限生成预算输出回答；样本空间同时包含正常终止和明确标记的截断结果：

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

长度 $`T`$ 只计算实际采样的动作，包含已生成的 EOS；达到预算却未生成 EOS 时，不额外补入一个动作。先固定 $`x`$，考虑目标

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

在可交换求和与求导的条件下，使用 $`\nabla p=p\nabla\log p`$ 得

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

再对 $`x\sim\mathcal D`$ 取期望，就得到整个训练分布上的策略梯度。这个公式允许我们先生成离散 token，计算奖励，再对这些 token 的对数概率求导。求导经过概率模型，不需要对离散采样操作或校验程序求导。

### 15.2.1 同一个奖励为何能用于所有 token？

假设导航回答是 `R D STOP`，最终成功奖励为 $`1`$。式 (15.3) 中的梯度是

```math
\nabla\log\pi_\theta(R\mid x)
+\nabla\log\pi_\theta(D\mid x,R)
+\nabla\log\pi_\theta(STOP\mid x,R,D).
```

三项的系数相同，各项对应的前缀和动作不同。模型增大整条成功路径的概率，就会同时影响这些条件分布。这个估计器在期望意义上成立，但单个成功样本无法告诉我们哪一步最关键。这正是终局奖励的信用分配难点。

若存在逐步奖励，利用因果关系可把整段回报替换成从当前 token 开始的收益

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

已经发生的奖励不会因后面的动作改变，因此删去这些过去奖励不改变期望梯度。只有终局任务奖励时，所有 $`G_t`$ 都等于 $`R`$；存在逐 token KL 惩罚时，各位置的收益则可能不同。

### 15.2.2 一个可以完全算出的梯度

使用贯穿教材的三个导航回答：

| 回答 | token 序列 | 概率 | 奖励 |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | $`0.50`$ | $`1`$ |
| $`y_B`$ | `D R STOP` | $`0.25`$ | $`1`$ |
| $`y_C`$ | `R STOP` | $`0.25`$ | $`0`$ |

这里只用三个整段候选的 softmax 策略做手算。令 logits 为 $`z_A,z_B,z_C`$，概率为 $`p_j=e^{z_j}/\sum_ke^{z_k}`$。当前平均奖励是

```math
J=0.5+0.25=0.75.
```

由 $`\partial\log p_i/\partial z_j=\mathbf1\lbrace i=j\rbrace -p_j`$ 可得

```math
\frac{\partial J}{\partial z_j}=p_j(R_j-J),
\qquad
\nabla_zJ=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(15.5)}
```

两个成功回答的 logit 都应增加，失败回答的 logit 应减少。后文各种估计器最终都应与这个明确的目标比较。对一次随机采样得到的梯度与式 (15.5) 不一致，不等于估计器有偏；有偏与否要比较重复采样后的期望。

## 15.3 基线的作用与限制

令 $`b(x)`$ 不依赖当前随机回答 $`y`$。因为

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0,
```

所以

```math
\mathbb E_y[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)]
=\nabla J_x.
\qquad\text{(15.6)}
```

这就是原书第 10 章基线不变性的整段版本。减去基线把“奖励有多大”转换成“奖励相对一个参照高多少”，同时保留期望梯度。

基线可以来自移动平均、同一道题的其他回答、贪心解码回答，或者价值网络。基线即使是当前参数的函数，式 (15.6) 在固定参数处依然成立；实现策略梯度估计时，要把基线作为停止梯度的系数。若直接对 $`(R-b_\theta)\log\pi_\theta`$ 的所有因子求导，会额外产生 $`-\nabla b_\theta\log\pi_\theta`$，得到另一个更新。

REINFORCE 的训练损失因此常写成

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

其中 $`\mathrm{sg}`$ 表示只保留数值、停止梯度。最小化此损失相当于沿估计的奖励梯度上升。

基线保留了均值，为什么还值得使用？沿用式 (15.5) 的三个候选，令一次采样的梯度为 $`g_b=(R-b)(e_y-p)`$。把三个可能结果分别按概率 $`0.5,0.25,0.25`$ 加权，可以计算其总方差：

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

例如第一项样本的平方范数为 $`(1-b)^2\Vert (0.5,-0.25,-0.25)\Vert ^2=0.375(1-b)^2`$；另外两项按同样方法计算。合适的基线让有限次采样的梯度更集中，过大的基线却能增加方差。因此，基线不变性证明了更新的均值正确，方差分析才回答基线是否有用。

---

**选读：奖励均值一定是方差最小的基线吗？**

固定 $`x`$，记 $`u(y)=\nabla\log\pi_\theta(y\mid x)`$。由于基线不改变梯度均值，最小化梯度估计的总方差等价于最小化

```math
\mathbb E[(R-b)^2\|u\|^2].
```

记上式为 $`F(b)`$。对 $`b`$ 求导得

```math
F'(b)=2\mathbb E[(b-R)\|u\|^2]
=2b\mathbb E\|u\|^2-2\mathbb E[R\|u\|^2].
```

当 $`\mathbb E\Vert u\Vert ^2>0`$ 时，$`F''(b)=2\mathbb E\Vert u\Vert ^2>0`$，所以令 $`F'(b)=0`$ 得到唯一的最小值：

```math
b^*(x)=\frac{\mathbb E[R\|u\|^2]}{\mathbb E[\|u\|^2]}.
\qquad\text{(15.8)}
```

当 $`R`$ 与 $`\Vert u\Vert ^2`$ 的协方差为零时，$`b^\ast`$ 等于普通平均奖励；梯度平方范数为常数就是一个充分条件。前面的数值例子给出 $`\mathbb E[R\Vert u\Vert ^2]=0.40625`$、$`\mathbb E\Vert u\Vert ^2=0.625`$，因此 $`b^\ast=0.65`$。若 $`\mathbb E\Vert u\Vert ^2=0`$，该状态下的 score 梯度几乎处处为零，所有基线都给出零梯度，无需使用分式。均值基线容易获得，通常有用，但不能由“接近平均奖励”直接推出“达到最小方差”。

---

### 15.3.1 ReMax：用贪心回答作基线

ReMax 的核心选择是：对同一输入另行生成贪心回答 $`y_{\mathrm{greedy}}`$，令

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

更新仍来自随机生成的回答，贪心回答主要用于构造基线。[15.5] 若贪心回答已经成功，其他成功回答的任务优势为零，失败回答受到负向更新；若贪心回答失败，采样到的成功回答仍获得正向更新。一次额外生成换来了一个与题目相关的基线。它不保证优于价值网络或样本均值，且不能把贪心回答同时当作未经分布修正的随机样本使用。

## 15.4 RLOO：让其他回答充当基线

对一个输入 $`x`$，独立采样 $`K\ge2`$ 个回答 $`y_1,\ldots,y_K`$，得到奖励 $`R_1,\ldots,R_K`$。对第 $`i`$ 个回答，排除它自身后计算基线：

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

RLOO 的整段梯度估计为

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

这里的 LOO 是 leave one out。排除自身的目的，是让基线在给定 $`x`$ 后独立于当前回答。记 $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$，则对于 $`j\ne i`$，

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

因此每个样本都保留正确的期望梯度，对它们求平均仍然成立。这里的结论针对同策略独立采样、固定奖励、未裁剪且未额外随机归一化的估计器。原始 RLOO 的语言模型应用由文献 [15.1] 系统讨论。

### 15.4.1 为什么不能直接宣称组均值同样无偏？

令 $`\bar R=K^{-1}\sum_iR_i`$。简单变形得

```math
R_i-b_{-i}=\frac{K}{K-1}(R_i-\bar R).
\qquad\text{(15.12)}
```

所以如果直接使用含自身的组均值而不乘 $`K/(K-1)`$，其梯度期望为

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

固定 $`K`$ 时，这只是一个统一的梯度缩放，常可吸收到学习率中。但它仍然不是数值上严格无偏的原目标梯度；若不同题目的 $`K`$ 不同，缩放也会改变题目之间的相对权重。再除以随机组标准差，会增加另一层变化，不能继续用同一个证明。

### 15.4.2 一组完整手算

从前述三候选策略采到 $`y_A,y_B,y_C,y_C`$，奖励为 $`(1,1,0,0)`$。重复出现相同回答是独立采样允许的事件。

| 样本 | $`R_i`$ | $`b_{-i}`$ | RLOO 优势 | 组中心化优势 |
|---|---:|---:|---:|---:|
| $`y_A`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| $`y_B`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| 第一个 $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |
| 第二个 $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |

四个 RLOO 优势之和为零。代入 $`\nabla_z\log p_i=e_i-p`$，共同的 $`-p`$ 项抵消，得到

```math
\widehat g_{\mathrm{LOO}}=(1/6,1/6,-1/3),
\qquad
\widehat g_{\mathrm{centered}}=(1/8,1/8,-1/4).
\qquad\text{(15.14)}
```

两者相差 $`4/3`$，与式 (15.12) 一致。它们都不同于式 (15.5) 的真实梯度；把所有可能的独立样本组按其概率平均后，前者才恢复真实梯度。

### 算法 15.1：最简同策略 RLOO

```text
输入：策略 πθ，输入分布 D，固定评分函数 R，组大小 K ≥ 2
重复：
    采样一批输入 x
    对每个 x，从当前策略独立生成 K 个完整回答
    计算 Ri，并令 bi = (sum_j Rj - Ri) / (K - 1)
    Ai = stop_gradient(Ri - bi)
    L = -对所有输入和回答平均 [Ai × sum_t log πθ(ai,t | si,t)]
    对 L 做一次梯度下降
    重新采样
```

一次生成后多次更新，已经让后续更新使用旧策略样本。此时需要声明采用哪种代理目标、重要性比率或其他修正。部分训练器把 RLOO 基线与 PPO 裁剪组合，这属于组合实现，不能把其全部性质归给算法 15.1。

## 15.5 GRPO：组相对优势与裁剪目标

GRPO 继续对同一输入生成一组回答，并用组内中心化和标准化代替价值网络。[15.2] 为了计算清楚，本章采用总体标准差约定：

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

若实现使用 $`K-1`$ 分母，数值会改变，必须与代码约定一致。对于只有终局奖励的版本，把 $`\widehat A_i`$ 赋给回答内所有生成 token。DeepSeekMath 也讨论了过程奖励版本，因此“GRPO 的优势永远在整段内恒定”只适用于此处的终局奖励设定。

冻结生成样本的快照 $`\pi_{\mathrm{old}}`$，定义

```math
\rho_{i,t}(\theta)=
\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
     {\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})},
\quad
\ell_\epsilon(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}.
\qquad\text{(15.16)}
```

原始形式的 GRPO 代理目标可写为

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

这个式子有四项选择：组内优势、token 比率、每回答平均的长度权重、对参考策略的 KL 正则。它们承担不同职责。下一章将逐项修改，理解后续算法。

### 15.5.1 标准化改变了什么？

对于奖励 $`(1,1,0,0)`$，有 $`\bar R=0.5`$、$`\sigma_R=0.5`$。忽略数值稳定项，GRPO 优势为 $`(1,1,-1,-1)`$。若先暂时忽略裁剪、KL 和 $`1/T_i`$，其样本梯度为 $`(1/4,1/4,-1/2)`$。它相对中心化估计又放大了两倍。

再考虑二元奖励组，设成功比例为 $`\hat p\in(0,1)`$，则

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

同一个成功回答，若位于成功稀少的组，会得到较大的正系数。这个性质可以有利于学习困难题，也会改变训练分布上不同题目的权重；它不自动代表更低方差或更接近原始平均奖励目标。

还应区分“每个成功样本的权重”和“一整组的总贡献”。当成功罕见时，成功样本权重大，但大部分采样组可能根本没有成功样本。只看式 (15.18) 的正项大小会遗漏这一点。

**同一道题内，标准化也能改变期望方向吗？** 保持三回答概率 $`p=(1/2,1/4,1/4)`$，本例改用第 12 章的路线偏好奖励 $`R=(2,1,0)`$。独立采样 $`K=2`$ 条回答，在采样策略处计算梯度，暂时省略长度平均、裁剪和 KL。令稳定项趋于零，并约定同奖励组的系数为零。

两个不同回答的标准化系数恒为 $`+1,-1`$，与奖励差的大小无关。因此记高奖励回答和低奖励回答的独热向量为 $`e_+`$ 和 $`e_-`$，它们平均后的 logit 梯度为 $`(e_+-e_-)/2`$。把每对回答的两种采样顺序合并，得到：

| 无序回答对 | 包含两种顺序的概率 | 标准化样本梯度 |
|---|---:|---|
| $`A,B`$ | $`1/4`$ | $`(1/2,-1/2,0)`$ |
| $`A,C`$ | $`1/4`$ | $`(1/2,0,-1/2)`$ |
| $`B,C`$ | $`1/8`$ | $`(0,1/2,-1/2)`$ |
| 两次回答相同 | $`3/8`$ | $`(0,0,0)`$ |

所以

```math
\mathbb E[\widehat g_{\mathrm{standardized}}]
=(1/4,-1/16,-3/16),\qquad
\nabla_zJ=(3/8,-1/16,-5/16).
```

第二个向量由 $`J=5/4`$ 和 $`\partial J/\partial z_j=p_j(R_j-J)`$ 得到。两个向量不平行，统一调整学习率无法使它们相等。在 $`K=2`$ 时，标准化抹去了奖励差为 1 和为 2 的区别。这个有限组算例说明，前面的 RLOO 无偏性证明不能直接穿过随机标准差分母。

### 15.5.2 原始 KL 估计与实现边界

DeepSeekMath 使用如下非负样本表达式：

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

由于 $`u-1\ge\log u`$，每个样本值非负。在固定状态、当前策略与参考策略在同一个有限动作集上严格为正、动作从当前 $`\pi_\theta`$ 采样时，

```math
\mathbb E_{a\sim\pi_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)).
\qquad\text{(15.20)}
```

证明只需注意 $`\mathbb E_{\pi_\theta}u=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1`$。但 GRPO 的旧样本通常来自 $`\pi_{\mathrm{old}}`$，多次更新之后式 (15.20) 的采样条件已不严格满足。而且“KL 数值的无偏估计”与“冻结样本后直接反向传播得到 KL 总梯度”是两个问题；后者还涉及采样分布对参数的依赖。第 12、19 章分别讨论正则目标和分布修正。

---

**选读：冻结样本直接求导，为什么不等于前向 KL 的总梯度？**

固定状态，局部记 $`p_\theta(a)=\pi_\theta(a\mid s)`$、$`q(a)=\pi_{\mathrm{ref}}(a\mid s)`$，并假定二者在相同的有限动作集上严格为正。对已采到的动作求导，$`u=q/p_\theta`$ 满足

```math
\nabla_\theta(u-\log u-1)
=(1-u)\nabla_\theta\log p_\theta(a).
```

即使动作恰好从当前 $`p_\theta`$ 采样，直接求导后的期望仍是

```math
\begin{aligned}
\mathbb E_{p_\theta}[\nabla_\theta\widehat k]
&=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]
-\mathbb E_q[\nabla_\theta\log p_\theta]\\
&=-\mathbb E_q[\nabla_\theta\log p_\theta]
=\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta).
\end{aligned}
```

它一般不同于 $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$。式 (15.20) 两边求总导数时，还需要补上采样分布的 score 项：

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

这是“一个样本表达式估计什么数值”和“实现对什么目标求导”的明确区别。若样本来自旧策略，连上面的反向 KL 等式也不能直接套用；需要从实际样本权重重新计算。

---

为了明确教学实现，可以对小词表计算精确的条件 KL；复现论文时需要核对样本 KL、停止梯度和权重方式。固定旧前缀处的精确条件 KL，也不会自动校正前缀本身的分布。

DeepSeek-V3.2 在样本 KL 外乘当前策略与行为策略的 token 概率比，再对整体求导。[15.6] 这个概率比必须参与求导。固定前缀 $`s`$，记 $`p_\theta=\pi_\theta(\cdot\mid s)`$、$`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$，并设 $`\mu`$ 为冻结的行为分布，三者在同一有限动作集上严格为正。令 $`w=p_\theta/\mu`$，则

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

第二行可先把乘积写成 $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$，再逐项求导。对冻结的 $`\mu`$ 取期望，便得到前向 KL 的梯度。若将 $`w`$ 改成 $`\mathrm{sg}(w)`$，前向数值不变，却丢失了这一梯度性质。

例如 $`p_\theta=(0.8,0.2)`$、$`q=(0.5,0.5)`$、$`\mu=(0.6,0.4)`$，令 $`p_\theta(1)=\sigma(z)`$。前向 KL 对 $`z`$ 的导数为 $`0.8(0.2)\log4\approx0.2218`$；停止概率比梯度却得到 $`0.8-0.5=0.3`$。仅检查 KL 数值无法区分这两个更新。

这项修正只处理固定前缀处的条件动作分布；前缀分布的差异见第 19 章。$`\pi_{\mathrm{old}}`$ 记录谁生成了样本，$`\pi_{\mathrm{ref}}`$ 则规定正则化的参照，两者承担不同职责。

### 算法 15.2：终局奖励 GRPO 的基本循环

```text
输入：策略 πθ，参考策略 πref，输入分布 D，组大小 K
重复：
    冻结 πold ← πθ
    对一批 x，各自从 πold 独立生成 K 个回答，保存逐 token 旧 logp
    计算每个回答 Ri；在每个输入组内计算均值、标准差和 Ai
    把 Ai、旧 logp、样本及掩码固定
    对该批数据做若干次更新：
        计算当前逐 token logp，以及 ρ = exp(logp - old_logp)
        计算带优势符号的 min 裁剪项
        加入事先声明的 KL 估计项
        仅对有效生成 token 求和，先除每条回答的 Ti，再跨回答平均
        最大化式 (15.17)
    丢弃或按明确的离策略方案处理旧数据，继续采样
```

提示词 token 和 padding 不属于这里的生成动作。实际生成的 STOP/EOS 属于动作，应计入 $`T_i`$；达到长度上限而被截断的回答没有采到 EOS，不能凭空补一个动作。截断如何计奖，将直接影响目标。

## 15.6 全组奖励相同与探索

当一组奖励全部相等时，所有 $`R_i-\bar R`$ 都为零。加上 $`\varepsilon_{\mathrm{num}}`$ 只能避免除零，不能创造任务学习信号。若目标另含 KL 或熵项，仍可能存在正则梯度，所以准确说法是“组相对任务奖励项为零”。

假定某题每次独立回答成功概率为 $`p`$，二元奖励的一组样本同时包含成功与失败的概率为

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.21)}
```

例如 $`p=0.1`$、$`K=4`$ 时，该概率为 $`1-0.0001-0.6561=0.3438`$。提高到 $`K=8`$ 后约为 $`0.5695`$，但生成量也翻倍。若 $`p=0`$，任何有限 $`K`$ 都不会产生成功样本。对完全无法探索到正确路径的题目，需要改善初始策略、任务课程、采样分布或反馈形式；只更换标准差公式不能解决问题。

全成功组也可能包含有用差异，例如不同长度和工具成本。只有当前奖励把这些差异都映射成同一个值时，它们才消失。修改奖励必须对应明确的任务要求，不能为了制造方差而随意奖励无关行为。

## 15.7 REINFORCE++：把归一化范围移到全批次

REINFORCE++ 的一个基本版本对每个输入采一个回答，不训练价值网络，利用终局奖励与从当前位置开始的 KL 惩罚构造收益，再在全批次有效 token 上标准化，配合 PPO 式裁剪。[15.4] 按本书符号，可表示为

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

它使不同输入共享批次统计量，改变了每道题重复采样与覆盖更多题目的计算分配。论文还给出 REINFORCE++-baseline 版本：保留输入内的均值基线，把标准差缩放放到全批次。读者应查看具体版本，不能把所有实现都概括为“每题永远只采一个回答”。

全批次归一化也会带来有限样本依赖；若按 token 统计，长回答贡献更多统计项。它不因为跨题计算就自动无偏，也不保证对任何奖励尺度都更稳。课程设计、组大小和归一化范围属于可以独立研究的选择。

## 15.8 本章问题与回答

**问题 1：去掉 critic 后，算法还在估计 advantage 吗？**

还在使用“相对某个基线的回报”作为更新系数。RLOO 的基线估计同一输入的整段平均回报，并不直接估计每个中间前缀的 $`V^\pi(s_t)`$。GRPO 的标准化系数与真实 token 优势也不能不加条件地画等号。

**问题 2：无 critic 一定更省总计算吗？**

它减少了价值模型的训练与推理开销，却可能需要每题多次生成。总成本还取决于回答长度、组大小、生成与评分速度和达到目标性能所需的迭代次数。只比较模型数量不足以判断端到端效率。

**问题 3：为什么组内优势之和为零，梯度却不为零？**

优势乘的是不同回答的梯度。$`\sum_iA_i=0`$ 不意味着 $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$。式 (15.14) 给出了明确的非零例子。

**问题 4：从基础模型直接开始 RL，是否说明预训练不重要？**

初始策略决定探索时能采到哪些有用回答。DeepSeek-R1-Zero 的“没有前置 SFT”指该阶段从已有基础模型直接进行 RL，基础模型的预训练仍然存在。[15.3] 第 20 章将把预训练、SFT、RL 和蒸馏放回完整流程。

## 15.9 习题及解题要点

### 习题 15.1：基线的随机性

某实现用当前回答自己的奖励作基线，即 $`b_i=R_i`$。另一实现用独立生成的第二个回答奖励作基线。哪一个满足式 (15.6) 的条件？

**解题要点：**前者的更新恒为零，一般不等于真实梯度，因为基线依赖当前随机回答。后者在固定输入下与当前回答独立，满足交叉项期望为零；它的方差是否降低仍需分析。

### 习题 15.2：有限组大小的缩放

令 $`K=2`$，两个奖励分别为 $`1`$ 和 $`0`$。计算 RLOO 优势、中心化优势和忽略数值稳定项的标准化优势。

**解答：**RLOO 为 $`(1,-1)`$，中心化为 $`(1/2,-1/2)`$，总体标准差为 $`1/2`$，标准化为 $`(1,-1)`$。这一次数值巧合不代表 RLOO 与 GRPO 对任意奖励和组大小等价，更不消除 GRPO 的长度平均和裁剪。

### 习题 15.3：有效组概率

某题成功概率为 $`0.5`$，分别计算 $`K=2`$ 和 $`K=4`$ 时二元奖励组具有非零方差的概率。

**解答：**分别为 $`1-2(1/2)^2=0.5`$ 和 $`1-2(1/2)^4=0.875`$。这项收益要与生成开销一起衡量。

### 习题 15.4：把平均概率当作序列概率

一个实现用 $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$ 替代式 (15.7) 中的 $`\log\pi_\theta(y\mid x)`$。它只是数值缩放吗？

**解题要点：**所有样本长度相同时，它是统一常数缩放；长度可变时，各回答得到不同权重。该权重一般改变优化方向与样本间相对贡献，下一章给出详细分析。

### 习题 15.5：KL 奖励依赖参数

若 $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$，式 (15.3) 是否还能直接照搬？

**解题要点：**应先写总导数 $`\nabla\mathbb E_{\pi_\theta}R_\theta=\mathbb E[R_\theta\nabla\log\pi_\theta+\nabla R_\theta]`$。这里第二项为 $`-\beta\mathbb E[\nabla\log\pi_\theta]=0`$，所以在同策略、完整支持集等条件下，得分函数项仍正确。对任意依赖参数的奖励，这个抵消并不普遍成立；对旧样本和替代 KL 形式也必须重新检查。

## 本章文献

- **[15.1]** Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*, arXiv:2402.14740v2, 2024，§2.2—2.3。RLOO 与整段 REINFORCE 的来源。<https://arxiv.org/html/2402.14740v2>
- **[15.2]** Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, arXiv:2402.03300v3, 2024，§4.1，式 (3)—(4)。原始 GRPO、KL 样本表达式及终局/过程奖励版本。<https://arxiv.org/html/2402.03300v3>
- **[15.3]** DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, arXiv:2501.12948v2, 2026-01-04，§2—3。R1-Zero 与多阶段 R1 的区别。<https://arxiv.org/html/2501.12948v2>
- **[15.4]** Hu, Liu and Wei, *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*, arXiv:2501.03262v2, 2025，§3、附录 A。注意 v1 与 v2 的题名及版本变化。<https://arxiv.org/html/2501.03262v2>
- **[15.5]** Li et al., *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*, arXiv:2310.10505v4, 2024，算法及基线设计。<https://arxiv.org/abs/2310.10505v4>

- **[15.6]** DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025，§3.1、式 (7)。使用当前/行为概率比修正样本 KL；正文另行推导其梯度与支持集条件。<https://arxiv.org/html/2512.02556v1>

本文中的四格导航、有限样本推导、数值例子和习题为独立编写；这些小规模分析不构成对大模型训练效果的复现实验。

---

[上一章：直接偏好优化](14-direct-preference-optimization.md) · [目录](../README.md) · [下一章：长回答中的优化目标与训练稳定性](16-stable-reasoning-optimization.md)
