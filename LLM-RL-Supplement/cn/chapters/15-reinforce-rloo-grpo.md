# 第 15 章 从 REINFORCE 到 RLOO 与 GRPO

> 本章接续原书第 9、10 章及本补充教材第 13 章。我们将用同一个策略梯度恒等式理解无需训练价值网络的方法，重点讨论如何构造基线、留一法估计与减去组均值有何区别，以及归一化和裁剪如何改变更新。

## 15.1 动机：每个 token 都需要价值估计吗？

第 13 章用价值函数 $`V_\phi(s_t)`$ 估计从回答前缀出发可获得的回报，再用 GAE 把这些估计转换成每个 token 的优势。训练价值函数需要内存、计算和数据。如果任务只在整个回答生成完毕后才提供奖励，一个自然的问题是：能否直接利用完整回答及其最终奖励更新策略？

原书第 9 章介绍的 REINFORCE 给出了答案。回答的对数概率等于各 token 对数概率之和，因此，回答层面的奖励可以为每个生成动作提供策略梯度估计。价值网络是估计未来回报和降低方差的一种方法，策略梯度恒等式本身并不要求使用价值网络。REINFORCE 的原始论文奠定了这一方法的基础 [6]。

去掉价值网络后，还需要回答两个问题。第一，同一提示下的回答获得差异很大的奖励时，如何降低更新的方差？第二，所有采样回答的奖励都相同时，相对比较如何提供学习信号？我们先用留一法基线说明估计原理，再讨论重要模型训练流程采用的组相对更新 [1, 2]。

GRPO 是本章的核心示例，因为 DeepSeek-R1、Qwen2.5 和初版 Qwen3 报告都明确将它列为训练方法 [3, 9, 10]。这些模型的数据、奖励组合和训练阶段各不相同，共用一个优化器名称并不能说明完整的训练方案。RLOO 也有与已部署模型训练相关的记录：Command A 报告同时使用离线 CoPG 和在线同策略 CoPG，并指出同策略情形等价于 RLOO [12]。本章保留基线推导，既说明这一联系，也帮助理解组内均值为何会改变有限样本估计。其他基线和批次归一化变体作为选读示例。

前面的推导统一假设：奖励函数 $`R(x,y)`$ 在采样和更新期间固定，$`\gamma=1`$，暂不包含 KL 项。需要时，我们会明确加入 KL 正则。回答遵循第 11 章的有限生成预算与终止约定，因此样本空间既包括正常终止的回答，也包括明确标记的截断结果。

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

### 15.3.1 选读示例：贪心回答基线

ReMax [5] 使用另行解码的贪心回答：

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

固定参数并确定性地处理并列选择时，这个基线与计算得分梯度所用的随机回答独立，因此在停止其梯度后满足式 (15.6)。若贪心回答成功，采样到的失败回答会得到负系数；若贪心回答失败，采样到的成功回答仍得到正系数。额外生成需要计算成本，也不保证降低方差。贪心回答不属于额外的同策略随机样本。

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

## 15.8 问题与回答

**问题 1：去掉 critic 后，还在估计优势吗？**

更新仍然使用相对于基线的回报。RLOO 通过其他样本估计提示层面的期望回答奖励，并不分别估计每个中间前缀处的 $`V^\pi(s_t)`$。同样，在没有额外假设时，标准化后的 GRPO 系数也不能直接等同于真实的 token 优势。

**问题 2：去掉 critic 总能降低总计算量吗？**

它免除了价值模型的训练与推理成本，但可能需要为每个提示生成多个回答。总成本还取决于回答长度、组大小、生成速度、奖励计算速度，以及达到目标性能所需的迭代次数。

**问题 3：系数之和为零，为什么梯度仍然非零？**

各系数乘的是不同的得分梯度。$`\sum_iA_i=0`$ 不意味着 $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$。式 (15.14) 就是一个直接的例子。

**问题 4：从基础模型开始 RL，意味着预训练不重要吗？**

初始策略决定了在给定采样预算内能够获得哪些有用回答。DeepSeek-R1-Zero 没有前置 SFT 阶段，指的是从已经完成预训练的基础模型开始 RL [3]。第 20 章将结合完整训练流程讨论这一选择。

## 15.9 习题与解答

### 习题 15.1：随机基线

一种实现用当前回答自身的奖励作为基线，即 $`b_i=R_i`$。另一种实现用同一提示下独立生成的第二个回答的奖励作为基线。哪一种满足式 (15.6) 所依据的条件？

**解答：**第一种实现的更新恒为零，通常不同于真实梯度，因为它的基线依赖当前采样回答。第二种基线与当前回答条件独立，因此交叉项的期望为零。它能否降低方差，还需要单独计算。

### 习题 15.2：有限组的缩放

令 $`K=2`$，两个奖励分别为 $`1`$ 和 $`0`$。忽略数值稳定项，计算 RLOO、中心化和标准化系数。

**解答：**三者分别为 $`(1,-1)`$、$`(1/2,-1/2)`$ 和 $`(1,-1)`$。总体标准差为 $`1/2`$。这次数值重合不能证明 RLOO 与 GRPO 一般等价，二者还存在长度平均和裁剪方面的差别。

### 习题 15.3：有效组的概率

某提示的成功概率为 $`0.5`$。计算 $`K=2`$ 和 $`K=4`$ 时，二元奖励组具有非零方差的概率。

**解答：**概率分别为 $`1-2(1/2)^2=0.5`$ 和 $`1-2(1/2)^4=0.875`$。需要同时考虑概率的提高与生成成本。

### 习题 15.4：对 token 对数概率取平均

某实现用 $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$ 替代式 (15.7) 中的 $`\log\pi_\theta(y\mid x)`$。这只是数值缩放吗？

**解答：**所有采样回答长度相同时，它是统一的常数缩放。长度可变时，各回答得到不同的权重，可能改变它们的相对贡献和更新方向。第 16 章将讨论这一区别。

### 习题 15.5：依赖参数的奖励

令 $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$。式 (15.3) 能否原样使用？

**解答：**先求总导数：

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

第二项为 $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$。因此，在同策略采样以及所述支持集和可微性条件下，得分函数项仍然正确。这种抵消对任意依赖参数的奖励并不成立。旧策略样本和其他 KL 表达式都需要单独分析。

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

[上一章：直接偏好优化](14-direct-preference-optimization.md) · [目录](../README.md) · [下一章：长回答的目标与稳定性](16-stable-reasoning-optimization.md)
