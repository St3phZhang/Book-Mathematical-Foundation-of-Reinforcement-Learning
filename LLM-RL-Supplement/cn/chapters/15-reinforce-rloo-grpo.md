# 第 15 章 从 REINFORCE 到 RLOO 与 GRPO

![图 15.1：本章在全书中的位置](../../examples/figures/map-15-cn.svg)

**图 15.1** 本章在全书中的位置。

本章接续原书第 9、10 章及本补充教材第 13 章。我们从同一个策略梯度恒等式出发，理解不训练价值模型的方法：基线怎样构造，留一法与减去组均值差在哪里，归一化和裁剪又怎样改变更新。

## 15.1 动机：每个 token 都需要一个价值估计吗？

第 13 章用价值函数 $`V_\phi(s_t)`$ 估计一个回答前缀还能获得多少回报，再用 GAE 算出每个 token 的优势。训练这个价值函数要占用内存、计算和数据，回答很长时它自己还不容易学准（第 13.9 节）。如果奖励只在整个回答完成后才返回，一个自然的问题是：能否直接利用完整回答和它的最终奖励更新策略？

可以。原书第 9 章的 REINFORCE 已经提供了所需工具 [6]。完整回答的对数概率等于各 token 对数概率之和，因此一个整段奖励就足以构造所有生成动作的策略梯度。价值模型（即 critic）是估计未来回报、降低方差的一种选择，策略梯度恒等式本身并不要求有它。

困难随之转移。若同一提示下的不同回答得分相差很大，直接乘最终奖励，更新的方差会很大；若所有回答得分相同，组内比较又给不出学习信号。本章先用留一法基线（RLOO）说明怎样在不改变期望梯度的前提下处理方差，再讨论组相对更新 GRPO [1, 2]，最后在第 15.6 节回到全组得分相同的情形。

两种方法都已用于大模型训练。DeepSeek-R1、Qwen2.5 和初版 Qwen3 使用 GRPO [3, 9, 10]；Command A 使用离线与在线同策略两种 CoPG，其中同策略情形等价于 RLOO [12]。

先把问题简化：奖励函数 $`R(x,y)`$ 在采样和更新期间固定，$`\gamma=1`$，暂不加入 KL，需要时再明确加回。回答遵循第 11 章的有限生成预算与终止约定，样本空间既包括正常终止的回答，也包括明确标记的截断结果。

## 15.2 整段回答的策略梯度

给定提示 $`x`$，策略生成回答

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

长度 $`T`$ 计入所有实际采样的动作，已生成的 EOS 也算在内。先固定 $`x`$，考虑目标

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

假设求导与求和可以交换，且得分函数在采样所用的支持集上有定义。本章例子的样本空间有限，softmax 概率严格为正，这两点都满足。利用 $`\nabla p=p\nabla\log p`$，得到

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

再对 $`x\sim\mathcal D`$ 取期望，就得到训练分布上的梯度。式 (15.3) 也解释了离散的生成过程为什么能用于梯度学习：先采样 token，算出奖励，再对这些 token 的对数概率求导。求导不需要穿过采样操作，也不需要穿过验证器。

### 15.2.1 为什么同一个奖励可以用于所有 token？

假设导航回答是 **R D STOP**，最终成功奖励为 $`1`$。它对式 (15.3) 的贡献是

```math
\nabla\log\pi_\theta(R\mid x)
+\nabla\log\pi_\theta(D\mid x,R)
+\nabla\log\pi_\theta(STOP\mid x,R,D).
```

三项的系数相同，动作和前缀各不相同。要提高这条成功回答的概率，三个条件分布都会受到影响。

这个估计器在期望意义上成立。但只看一条成功的回答，看不出哪一步的贡献最大，这就是终局奖励带来的信用分配难题。

如果中间步骤也有奖励，就可以利用因果关系，只取从当前动作开始的回报：

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

为什么可以去掉过去的奖励？给定 $`a_t`$ 之前的历史，过去的奖励已经确定，而 $`\nabla\log\pi_\theta(a_t\mid s_t)`$ 的条件期望为零，所以它们对期望梯度没有贡献。只有终局任务奖励时，每个 $`G_t`$ 都等于 $`R`$；若还有 token 级 KL 惩罚，各位置之后累积的惩罚一般不同。

### 15.2.2 一个可以精确计算的梯度

继续使用贯穿全书的三个导航回答：

| 回答 | token 序列 | 概率 | 奖励 |
|---|---|---:|---:|
| $`y_A`$ | **R D STOP** | $`0.50`$ | $`1`$ |
| $`y_B`$ | **D R STOP** | $`0.25`$ | $`1`$ |
| $`y_C`$ | **R STOP** | $`0.25`$ | $`0`$ |

为了能够手算，把三个完整回答看成一个 softmax 策略的三个选项，logits 为 $`z_A,z_B,z_C`$：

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

两个成功回答的 logit 都应增大，失败回答的 logit 应减小。后面的随机估计器都可以拿这个精确向量来对照。

一次随机采样算出的梯度通常不等于式 (15.5)，这还不能说明估计器有偏。有偏与否，要看在同一参数值处重复采样的期望。

## 15.3 基线改变了什么？

式 (15.3) 直接用奖励作系数。如果先从奖励里减去一个参照值 $`b(x)`$，期望梯度会不会变？

**引理 15.1（基线不变性）。** 固定 $`x`$ 与 $`\theta`$。若给定 $`x`$ 后，$`b(x)`$ 的期望有限，并且与当前随机回答 $`y`$ 独立，则

```math
\mathbb E_y[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)]
=\nabla J_x.
\qquad\text{(15.6)}
```

证明只需检查多出来的那一项。概率之和恒为一，所以得分函数的期望为零：

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0.
```

再由独立性，

```math
\mathbb E[b(x)\nabla\log\pi_\theta(y\mid x)\mid x]
=\mathbb E[b(x)\mid x]\,
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=0.
```

因此减去 $`b(x)`$ 不改变期望，剩下的正是式 (15.3) 的 $`\nabla J_x`$。$`b(x)`$ 自己也可以是随机的，第 15.4 节就会遇到这种基线。

这就是原书第 10 章基线不变性在回答层面的形式。减去基线，就是把“奖励有多大”换成“奖励比参照值高多少”，期望梯度保持不变。

基线可以取移动平均、同一提示下其他回答的奖励、贪心解码回答的奖励，或者价值模型的输出，也可以依赖当前参数。只要它不依赖当前采样到的回答，式 (15.6) 在每个固定参数值处都成立。实现时要把基线当作系数，停止它的梯度；若对 $`(R-b_\theta)\log\pi_\theta`$ 的所有因子求导，就会多出一项 $`-\nabla b_\theta\log\pi_\theta`$。

因此，训练损失常写成

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

其中 $`\mathrm{sg}`$ 表示停止梯度（见第 11 章）。最小化这个损失，就是沿估计的奖励梯度方向上升。

既然基线不改变均值，为什么还要引入它？再看三个回答的例子。把单样本的 logit 梯度写成 $`g_b=(R-b)(e_y-p)`$，其中 $`e_y`$ 是采样回答对应的独热向量。三种结果对应的平方长度为

```math
\|e_A-p\|^2=0.5^2+0.25^2+0.25^2=0.375,\qquad
\|e_B-p\|^2=\|e_C-p\|^2=0.5^2+0.75^2+0.25^2=0.875.
```

$`y_A`$ 与 $`y_B`$ 的奖励为 $`1`$，$`y_C`$ 的奖励为 $`0`$，按概率 $`0.5,0.25,0.25`$ 加权，得到

```math
\begin{aligned}
\mathbb E\|g_b\|^2
&=0.5(0.375)(1-b)^2+0.25(0.875)(1-b)^2+0.25(0.875)b^2\\
&=0.40625(1-b)^2+0.21875b^2.
\end{aligned}
```

均值与 $`b`$ 无关，由式 (15.5)，$`\Vert\mathbb E g_b\Vert ^2=0.125^2+0.0625^2+0.1875^2=0.0546875`$。两者相减：

```math
\begin{aligned}
\mathrm{tr}\,\mathrm{Cov}(g_b)
&=\mathbb E\|g_b\|^2-\|\mathbb E g_b\|^2\\
&=0.40625(1-b)^2+0.21875b^2-0.0546875\\
&=0.3515625-0.8125b+0.625b^2.
\end{aligned}
```

代入几个基线作比较：

| 基线 $`b`$ | 梯度均值 | 总方差 |
|---|---|---:|
| $`0`$ | $`(0.125,0.0625,-0.1875)`$ | $`0.3515625`$ |
| 平均奖励 $`0.75`$ | 相同 | $`0.09375`$ |
| $`0.65`$ | 相同 | $`0.0875`$ |
| $`2`$ | 相同 | $`1.2265625`$ |

![图 15.2：梯度的总方差随基线的变化](../../examples/figures/baseline-variance-cn.svg)

**图 15.2** 梯度的总方差随基线 $`b`$ 的变化，数值与上表相同。最低点在 $`b=0.65`$，离平均奖励 $`0.75`$ 不远；$`b=1.3`$ 时方差又回到不减基线的水平，再大就更差。

可见，合适的基线让有限次采样得到的梯度更集中，选得不好的基线反而会增大方差。基线不变性说的是均值；基线是否有用，还要另外计算方差。

---

**选读：平均奖励是方差最小的基线吗？**

固定 $`x`$，记 $`u(y)=\nabla\log\pi_\theta(y\mid x)`$。基线不改变梯度均值，所以最小化梯度协方差矩阵的迹，等价于最小化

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

可见，最优标量基线按得分梯度的平方范数对奖励加权。当 $`\mathrm{Cov}(R,\Vert u\Vert ^2)=0`$ 时，它就是普通平均奖励；得分梯度范数为常数是一个充分条件。

在本例中，$`\mathbb E[R\Vert u\Vert ^2]=0.40625`$，$`\mathbb E\Vert u\Vert ^2=0.625`$，因此 $`b^*=0.65`$，正是上表中方差最小的一行。若分母为零，得分梯度几乎处处为零，任何基线给出的梯度都是零。

基线降低方差的一般理论，包括平均奖励不一定最优这一点，见 Greensmith、Bartlett 和 Baxter [8]。他们研究的是持续过程，把结论用到有限长度的回答之前，要先核对假设。

---

### 15.3.1 选读：贪心回答基线

ReMax [5] 另外解码一条贪心回答，用它的奖励作基线：

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

固定参数，并按确定的规则处理概率并列，这个基线就与计算得分梯度所用的随机回答独立；停止它的梯度后，式 (15.6) 成立。贪心回答成功时，采样到的失败回答得到负系数；贪心回答失败时，采样到的成功回答得到正系数。代价是多生成一条回答，方差能否因此下降要看具体情况。贪心回答只用来构造基线，不能当作额外的同策略样本。

## 15.4 RLOO：用其他回答构造基线

如果本来就要对同一提示采样多条回答，能不能让它们互为基线？对一个提示 $`x`$，独立采样 $`K\ge2`$ 条回答 $`y_1,\ldots,y_K`$，得到奖励 $`R_1,\ldots,R_K`$。给当前回答构造基线时，把它自己排除在外：

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

由此得到梯度估计

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

LOO 是 *leave one out*（留一法）的缩写。为什么要排除自己？因为给定提示后，这样的基线与回答 $`i`$ 独立，引理 15.1 就可以用上。

**定理 15.1（RLOO 的无偏性）。** 设 $`K\ge2`$，给定 $`x`$ 后 $`y_1,\ldots,y_K`$ 独立同分布地采自当前策略 $`\pi_\theta`$，奖励函数固定，系数既不裁剪，也不再作其他随机归一化。那么式 (15.11) 满足

```math
\mathbb E[\widehat g_{\mathrm{LOO}}\mid x]=\nabla J_x.
```

证明如下。令 $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$。对于 $`j\ne i`$，$`R_j`$ 与 $`u_i`$ 独立，

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

对 $`j\ne i`$ 取平均，得 $`\mathbb E[b_{-i}u_i\mid x]=0`$，于是 $`\mathbb E[\widehat A_i^{\mathrm{LOO}}u_i\mid x]=\mathbb E[R_iu_i\mid x]=\nabla J_x`$。$`K`$ 个求和项的期望都是 $`\nabla J_x`$，它们的平均也一样。各项之间并不独立，但期望的线性性质用不着独立。

多样本基线的想法早于 LLM 对齐：Kool、van Hoof 和 Welling 在结构化预测中讨论过它 [7]，Ahmadian 等人研究了它在 LLM 中的应用 [1]。

### 15.4.1 减去组均值有什么不同？

更省事的做法是减去整组的平均奖励，其中也包含当前回答自己。它与留一法相差多少？令 $`\bar R=K^{-1}\sum_iR_i`$。其他回答的奖励之和是 $`K\bar R-R_i`$，所以

```math
\begin{aligned}
R_i-b_{-i}
&=R_i-\frac{K\bar R-R_i}{K-1}
=\frac{(K-1)R_i+R_i-K\bar R}{K-1}\\
&=\frac{K}{K-1}(R_i-\bar R).
\end{aligned}
\qquad\text{(15.12)}
```

也就是说，两种系数只差一个因子。由此立刻得到下面的结论。

**引理 15.2（含自身的组均值）。** 在定理 15.1 的条件下，减去含自身的组均值而不乘修正系数，得到

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

证明只需把式 (15.12) 写成 $`R_i-\bar R=\frac{K-1}{K}\widehat A_i^{\mathrm{LOO}}`$，再代入定理 15.1。

$`K`$ 固定时，两者只差一个共同因子，通常可以并入学习率。不过就数值而言，它对 $`\nabla J_x`$ 的估计仍然有偏。若各提示的组大小不同，这个因子还会改变提示之间的相对权重。如果再除以随机的组标准差，定理 15.1 就不适用了，第 15.5.1 节会给出一个例子。

### 15.4.2 一组完整计算

假设独立采样四次，得到 $`y_A,y_B,y_C,y_C`$，奖励为 $`(1,1,0,0)`$。独立采样允许回答重复出现。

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

两者相差 $`4/3`$ 倍，与式 (15.12) 一致。它们都不等于式 (15.5) 的精确梯度；按定理 15.1，把所有可能的采样组按概率平均，RLOO 估计才恢复该梯度。

### 算法 15.1：基本同策略 RLOO

```text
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
```

如果对同一批数据连续更新多次，从第二次起用的就是旧策略数据，这时要明确写出所用的代理目标、重要性比率或其他修正。RLOO 基线也可以与 PPO 裁剪组合，组合之后的性质需要另行分析。

## 15.5 GRPO：组相对系数与裁剪目标

算法 15.1 每更新一次就要重新采样。GRPO 仍做组内比较，同时允许一批数据多用几次：它对每个提示采样多条回答，用组内中心化和标准化代替价值模型，再套上 PPO 式裁剪 [2]。后来的方案对此有所改动，例如 DeepSeek-V3.2 只做中心化，去掉了组标准差因子 [11]。我们先把原始公式分析清楚。为使计算明确，这里采用总体标准差：

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

有的实现在方差的分母中使用 $`K-1`$，系数会随之不同，所以约定必须写明。

只有终局奖励时，回答 $`i`$ 内每个生成 token 都使用同一个 $`\widehat A_i`$，下面讨论的就是这种情形。DeepSeekMath 还描述了过程奖励版本，那时同一回答内的系数可以不同。

把用于采样的旧策略冻结为 $`\pi_{\mathrm{old}}`$，定义

```math
\rho_{i,t}(\theta)=
\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
     {\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})},
\quad
\ell_\epsilon(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}.
\qquad\text{(15.16)}
```

原始 GRPO 的代理目标可以写为

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

这个式子里有四个选择：组相对系数、token 级概率比、回答内部平均，以及向参考策略施加的正则化。第 16 章将逐项改动它们。

### 15.5.1 标准化改变了什么？

先看标准差这个分母。对于奖励 $`(1,1,0,0)`$，组均值与总体标准差都是 $`0.5`$。忽略数值稳定项，标准化系数为 $`(1,1,-1,-1)`$。若暂时省略裁剪、KL 和 $`1/T_i`$，样本 logit 梯度为 $`(1/4,1/4,-1/2)`$，是中心化估计的两倍。

再看一般的二元奖励组。设组内成功比例为 $`\hat p\in(0,1)`$，组均值就是 $`\hat p`$。成功回答比均值高 $`1-\hat p`$，失败回答比均值低 $`\hat p`$，所以方差为

```math
\sigma_R^2=\hat p(1-\hat p)^2+(1-\hat p)\hat p^2
=\hat p(1-\hat p)\left[(1-\hat p)+\hat p\right]
=\hat p(1-\hat p).
```

用这个标准差去除两种偏差，得到

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},
\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

组内成功越少，每个成功回答得到的正系数越大。这可能有助于从较难的提示中学习，同时也改变了提示和样本的权重。方差是否更低，是否更接近原始期望奖励的梯度，都要另外检验。

单个回答的系数大，也不等于这个提示的期望贡献大。成功罕见时，大部分组里可能一条成功回答都没有，所以系数要和采到这种组的概率一起看。

**只有一个提示时，标准化也会改变方向吗？** 仍取三个回答的概率 $`p=(1/2,1/4,1/4)`$，换用第 12 章的路线偏好奖励 $`R=(2,1,0)`$。独立采样 $`K=2`$ 条回答，在采样策略处计算梯度，省略长度平均、裁剪和 KL；令数值稳定项趋于零，并规定同奖励组的系数为零。

对于两个不同的回答，无论奖励差多大，标准化系数都是 $`+1,-1`$，平均后的 logit 梯度为 $`(e_{\mathrm{higher}}-e_{\mathrm{lower}})/2`$。合并每对回答的两种采样顺序，得到：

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

第二个向量由 $`J=5/4`$ 和 $`\partial J/\partial z_j=p_j(R_j-J)`$ 得到。两个向量不平行，无论怎样统一调整学习率，都不能使它们相等。原因是 $`K=2`$ 时，标准化抹去了奖励差为一与差为二的区别。这是有限组带来的效应：分母也是随机的，定理 15.1 在这里就用不上了。

### 15.5.2 样本 KL 项及其成立条件

式 (15.17) 中还有一项 KL 惩罚。DeepSeekMath 用下面的非负样本表达式估计它：

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

非负性来自不等式 $`u-1\ge\log u`$。固定一个状态，假设当前策略与参考策略具有相同的有限支持集，并在其上严格为正。若 $`a\sim\pi_\theta(\cdot\mid s)`$，则

```math
\mathbb E_{a\sim\pi_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)).
\qquad\text{(15.20)}
```

这是因为 $`\mathbb E_{\pi_\theta}u=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1`$。共同支持集的条件就用在这里：若参考策略在当前策略支持集之外还有概率，关于 $`\mathbb E u`$ 的等式便不成立。

实际训练中有两点要留意。第一，GRPO 通常复用来自 $`\pi_{\mathrm{old}}`$ 的样本，策略一变，式 (15.20) 的采样条件就不再严格成立。第二，无偏地估计 KL 的数值，与无偏地估计 KL 的梯度，是两个问题：对冻结的样本求导，会漏掉采样分布本身的导数。

---

**选读：为什么直接求导会得到不同的 KL 梯度？**

固定状态，记 $`p_\theta(a)=\pi_\theta(a\mid s)`$、$`q(a)=\pi_{\mathrm{ref}}(a\mid s)`$，并假设二者有共同的有限支持集，且在其上严格为正。对于已经采到的动作，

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

这是把两个分布对调之后的 KL 的梯度，一般不同于 $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$。要对式 (15.20) 中的期望求总导数，还须加上一个得分函数项：

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

所以，样本 KL 估计的是 $`D_{\mathrm{KL}}(p_\theta\Vert q)`$ 的数值，直接反向传播得到的却是另一个梯度。若样本来自旧策略，这里与 $`D_{\mathrm{KL}}(q\Vert p_\theta)`$ 的对应关系也要按实际采样分布重新推导。

---

词表很小时，教学实现可以精确计算条件 KL；但若前缀来自旧策略，前缀的分布仍未得到修正。复现论文时，则要核对论文实际使用的样本表达式、权重和停止梯度方式。

怎样让梯度也对得上？DeepSeek-V3.2 先给样本 KL 乘上当前策略相对于行为策略的 token 概率比，再整体求导 [11]，这个概率比必须参与求导。为说明原因，固定前缀 $`s`$，记 $`p_\theta=\pi_\theta(\cdot\mid s)`$、$`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$。令 $`\mu`$ 为冻结的行为分布，并假设三者有相同的有限支持集，且在其上严格为正。定义 $`w=p_\theta/\mu`$，则

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

第二行可以先把乘积写成 $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$，再求导得到。在冻结的 $`\mu`$ 下对它取平均，就是第一行那个 KL 的梯度。若把 $`w`$ 换成 $`\mathrm{sg}(w)`$，前向计算的数值不变，梯度却变了：剩下的是选读中分析的直接导数，只是重加权到了 $`p_\theta`$ 上。

例如，令 $`p_\theta=(0.8,0.2)`$、$`q=(0.5,0.5)`$、$`\mu=(0.6,0.4)`$，并采用参数化 $`p_\theta(1)=\sigma(z)`$。正确的 KL 导数为 $`0.8(0.2)\log4\approx0.2218`$；若停止概率比的梯度，则得到 $`0.8-0.5=0.3`$。只看 KL 的数值，发现不了这个差别。

这项修正只处理固定前缀处的条件动作分布，前缀本身的分布要另行修正，第 20 章将继续讨论。

最后区分两个容易混淆的策略：$`\pi_{\mathrm{old}}`$ 是采样时的旧策略快照，$`\pi_{\mathrm{ref}}`$ 是正则化所参照的策略。第 12、20 章对这些目标与分布修正有更详细的讨论。

### 算法 15.2：终局奖励 GRPO 的基本循环

```text
输入：策略 πθ，参考策略 πref，提示分布 D，组大小 K

重复：
    冻结 πold ← πθ。
    对每个采样提示，从 πold 独立生成 K 个回答。
    保存每个生成 token 的旧对数概率。
    计算各 Ri；计算组均值、标准差和 Ai。
    冻结 Ai、旧对数概率、采样 token 和掩码。

    使用这一批数据，执行指定次数的参数更新：
        计算当前 token 的对数概率。
        计算 ρi,t = exp(current_logp - old_logp)。
        计算裁剪项 li,t = min(ρi,t × Ai, clip(ρi,t, 1-ε, 1+ε) × Ai)，
        保留 Ai 的符号。
        按明确选定的估计式计算 KL 项 ki,t。
        J = 对提示取平均
            [(1/K) × sum_i (1/Ti) × sum_t (li,t - β × ki,t)]。
        θ ← θ + 学习率 × ∇θ J，即对式 (15.17) 做一步梯度上升。

    丢弃旧数据，或使用明确的离策略方案处理旧数据。
```

提示 token 和填充 token 不是生成动作。实际生成的 STOP/EOS 是动作，应计入 $`T_i`$；因生成预算而截断的回答没有采样到 EOS，不能额外补上。截断的回答得到多少奖励，也是目标的一部分。

### 15.5.3 多个奖励怎样归一化

到这里每条回答只有一个奖励。实际训练常常同时要求几件事，例如答案正确，而且格式合格。最省事的办法是把几个奖励加起来，再按式 (15.15) 标准化。这样做会丢掉什么？

看一组四条回答，两种奖励都取 $`0`$ 或 $`1`$。先加总时，四个总分为 $`(2,1,1,1)`$，均值为 $`1.25`$，标准差约为 $`0.433`$。分别归一化时，正确性的均值为 $`0.75`$，标准差约为 $`0.433`$；格式的均值和标准差都是 $`0.5`$。忽略数值稳定项，结果如下。

| 回答 | 正确 | 格式 | 先加总再标准化 | 正确性单独标准化 | 格式单独标准化 | 分别标准化后相加 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | $`1`$ | $`1`$ | $`1.732`$ | $`0.577`$ | $`1`$ | $`1.577`$ |
| 2 | $`1`$ | $`0`$ | $`-0.577`$ | $`0.577`$ | $`-1`$ | $`-0.423`$ |
| 3 | $`1`$ | $`0`$ | $`-0.577`$ | $`0.577`$ | $`-1`$ | $`-0.423`$ |
| 4 | $`0`$ | $`1`$ | $`-0.577`$ | $`-1.732`$ | $`1`$ | $`-0.732`$ |

第 2 条答对了但格式不合格，第 4 条格式合格但答错了。先加总时，它们的系数完全相同，更新看不出谁错在哪里。分别归一化后，两者就分开了：这一组里答错的只有一条，所以答错受到的压低更重。

组与组之间也会混淆。一组的总分为 $`(1,1,0,0)`$，前两条只在正确性上占优；另一组为 $`(2,2,0,0)`$，前两条在两种奖励上都占优。先加总再标准化，两组的系数都是 $`(1,1,-1,-1)`$，与第 15.5.1 节 $`K=2`$ 时抹去奖励差的大小是同一个原因。分别归一化，则得到 $`(1,1,-1,-1)`$ 和 $`(2,2,-2,-2)`$。

一般地，设有 $`M`$ 个奖励，$`\bar R^{(m)}`$ 与 $`\sigma_m`$ 是第 $`m`$ 个奖励的组均值和组标准差，$`w_m`$ 是权重。分别归一化再相加，就是

```math
\widehat A_i=\sum_{m=1}^{M}w_m\,
\frac{R_i^{(m)}-\bar R^{(m)}}{\sigma_m+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.21)}
```

差别来自哪一步？中心化是线性运算，

```math
\sum_{m=1}^{M}\left(R_i^{(m)}-\bar R^{(m)}\right)
=R_i-\bar R,\qquad R_i=\sum_{m=1}^{M}R_i^{(m)}.
```

所以只减均值时，先加总与后加总的结果相同。两种做法的区别全在分母：前者用总分的一个标准差，后者让每个奖励用自己的标准差。这相当于给第 $`m`$ 个奖励乘上随组变化的权重 $`w_m/\sigma_m`$。它的好处是，取值范围大的奖励不会淹没取值范围小的奖励；代价是，优化的不再是原来那个加权和。由式 (15.18)，组内越少见的成功得到的系数越大，对每个奖励分别成立。

这种做法来自 GDPO [13]。它在式 (15.21) 之后，还对整个批次的优势再标准化一次，使系数的大小不随奖励个数增长。权重也不总能表达主次：容易满足的奖励，即使权重较小，仍可能先被学会。作者建议让次要奖励以主要奖励达标为前提，例如答错的回答，长度合格也不得分。用答对与不超过 4000 个 token 两种奖励训练时，GDPO 在 AIME 上的正确率比 GRPO 高 6.3 个百分点（DeepSeek-R1-1.5B）和 2.3 个百分点（Qwen3-4B-Instruct），超长的回答也更少 [13]。

## 15.6 同奖励组与探索

第 15.1 节还留下一个问题：全组奖励都相同时怎么办？这时所有中心化奖励都为零。稳定项 $`\varepsilon_{\mathrm{num}}`$ 只能防止除以零，产生不了任务学习信号。KL 或熵项的梯度仍可能非零，所以准确地说，为零的是组相对任务奖励项。

采到有用的组，机会有多大？设某提示的每条回答独立成功，概率为 $`p`$，则二元奖励组同时包含成功与失败回答的概率为

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.22)}
```

当 $`p=0.1`$、$`K=4`$ 时，该概率为 $`0.3438`$。将 $`K`$ 增大到 $`8`$，概率升到约 $`0.5695`$，生成的回答数量也翻倍。若 $`p=0`$，组再大也采不到成功回答，这时可能需要改进初始策略、任务课程、采样分布或反馈，第 18 章再专门讨论。

全部成功的组里，回答的长度或工具成本仍可能有差别，只是当前奖励把它们映射成了同一个数值。如果要加入新的奖励成分来区分它们，这个成分应对应明确的任务要求。

## 15.7 批次层面的归一化

---

**选读：REINFORCE++ 与归一化范围的选择**

前面的归一化都在同一提示的组内进行，也可以把范围扩大到整个批次。REINFORCE++ 的一个基本版本 [4] 先构造回报，再在全局批次的有效 token 上标准化：

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.23)}
```

它使用 PPO 式裁剪代理目标，无需 critic；baseline 变体还会在提示内部对奖励做中心化。批次统计量使不同提示相互耦合，按 token 统计时，较长的回答又占更多统计项，两者都可能带来偏差。使用这类方法时，应写明归一化所用的总体和采样预算。

---

## 15.8 小结

本章介绍了不训练价值模型的策略梯度方法，它们用同一提示下的多条回答互相比较，以此代替价值估计。主要内容总结如下。

- 第 15.1、15.2 节从原书的 REINFORCE 出发，得到整段回答的策略梯度。回答的对数概率是各 token 对数概率之和，所以一个终局奖励就能更新所有 token，求导也不必穿过采样和验证器。困难在于方差可能很大，也看不出哪一步的贡献最大。
- 第 15.3 节说明了基线的作用。引理 15.1 说明，只要基线不依赖当前采样到的回答，期望梯度就不变，变的是方差。平均奖励不一定是最好的基线，选得不好的基线还会增大方差。
- 第 15.4 节介绍了 RLOO。它用其他回答的平均奖励作基线，在同策略独立采样下给出无偏估计（定理 15.1），这是本章最重要的理论结果。直接减去整组的平均奖励，只相差一个由组大小决定的因子。
- 第 15.5 节介绍了 GRPO。它用组内中心化和标准化代替价值模型，再用裁剪目标多次利用同一批数据。组标准差是随机的，除以它之后，定理 15.1 不再适用，期望更新的方向也可能改变。
- 第 15.5.2 节分析了 GRPO 中的样本 KL。KL 的数值估计得对，它的梯度不一定对。要让两者都对得上，概率比也必须参与求导。
- 第 15.5.3 节讨论了多个奖励。先加总再标准化，会把不同的奖励组合混在一起；分别归一化再相加可以把它们分开，代价是每个奖励的实际权重随组变化。
- 第 15.6 节讨论了全组奖励相同的情形，这时组相对任务信号为零。增大组能提高采到有效组的概率，但如果成功概率为零，组再大也采不到成功的回答。
- 第 15.7 节选读了批次层面的归一化。扩大归一化的范围会使不同提示相互耦合，所以范围要写清楚。

本章的工具来自原书第 9、10 章的策略梯度与基线不变性，裁剪则来自第 13 章。GRPO 的公式里有几个可以分开的选择，下一章将逐项改动它们，看长回答的训练会受到什么影响。

## 15.9 问答

**问：去掉 critic 后，还在估计优势吗？**

仍在使用相对于基线的回报。RLOO 通过其他样本估计提示层面的期望奖励，并不逐个估计中间前缀处的 $`V^\pi(s_t)`$。同样，没有额外假设时，标准化后的 GRPO 系数也不能等同于真实的 token 优势。

**问：去掉 critic 总能降低总计算量吗？**

不一定。价值模型的训练与推理成本省掉了，但每个提示可能要生成多条回答。总成本还取决于回答长度、组大小、生成速度、奖励计算速度，以及达到目标性能所需的迭代次数。

**问：系数之和为零，为什么梯度仍然非零？**

因为各系数乘的是不同的得分梯度。由 $`\sum_iA_i=0`$ 推不出 $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$，式 (15.14) 就是一个直接的例子。

**问：几个奖励分别归一化以后，还需要设权重吗？**

需要。归一化只是把各个奖励放到相近的尺度上，哪一个更重要仍由权重 $`w_m`$ 决定。还要留意，实际起作用的权重是 $`w_m/\sigma_m`$：组内几乎人人满足的奖励，偶尔一次不满足就会得到很大的负系数。

**问：从基础模型直接开始 RL，是否说明预训练不重要？**

不能这样理解。初始策略决定了在给定采样预算内能采到哪些有用的回答。DeepSeek-R1-Zero 没有前置 SFT 阶段，指的是从已经完成预训练的基础模型开始 RL [3]。第 21 章将结合完整训练流程讨论这一选择。

## 15.10 习题与解答

### 习题 15.1：随机基线

某实现用当前回答自身的奖励作基线，即 $`b_i=R_i`$。另一实现用同一提示下独立生成的第二条回答的奖励作基线。哪一种满足式 (15.6) 的条件？

**解答。** 第二种。第一种实现的更新恒为零，一般不等于真实梯度，因为它的基线依赖当前采样回答。第二种基线与当前回答条件独立，交叉项的期望为零；它能否降低方差，还需要单独计算。

### 习题 15.2：有限组的缩放

令 $`K=2`$，两个奖励分别为 $`1`$ 和 $`0`$。忽略数值稳定项，计算 RLOO、中心化和标准化系数。

**解答。** 三者分别为 $`(1,-1)`$、$`(1/2,-1/2)`$ 和 $`(1,-1)`$，总体标准差为 $`1/2`$。这里 RLOO 与标准化系数相同，只是因为奖励差恰好为一；一般情况下两者不同，GRPO 还另有长度平均和裁剪。

### 习题 15.3：有效组的概率

某提示的成功概率为 $`0.5`$。计算 $`K=2`$ 和 $`K=4`$ 时，二元奖励组具有非零方差的概率。

**解答。** 概率分别为 $`1-2(1/2)^2=0.5`$ 和 $`1-2(1/2)^4=0.875`$。概率提高的同时，生成成本也在增加，两者要一起权衡。

### 习题 15.4：对 token 对数概率取平均

某实现用 $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$ 替代式 (15.7) 中的 $`\log\pi_\theta(y\mid x)`$。这只是数值缩放吗？

**解答。** 所有采样回答长度相同时，它只是统一的常数缩放。长度不同时，各回答的权重不同，相对贡献和更新方向都可能改变。第 16 章将讨论这一区别。

### 习题 15.5：依赖参数的奖励

令 $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$。式 (15.3) 能否原样使用？

**解答。** 先求总导数：

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

第二项为 $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$。因此，在同策略采样以及前述支持集和可微性条件下，只用得分函数项仍然正确。任意依赖参数的奖励没有这种抵消，旧策略样本和其他 KL 表达式也需要单独分析。

### 习题 15.6：尺度不同的两个奖励

一组四条回答的正确性奖励为 $`(1,0,1,0)`$，另有一个 $`0`$ 到 $`10`$ 分的文风评分 $`(2,8,4,6)`$，两者权重都取 $`1`$。分别用“先加总再标准化”和式 (15.21) 计算系数，忽略数值稳定项。两条正确回答各得到什么信号？

**解答。** 总分为 $`(3,8,5,6)`$，均值为 $`5.5`$，标准差为 $`\sqrt{3.25}\approx1.803`$，系数约为 $`(-1.387,1.387,-0.277,0.277)`$：两条正确回答都被压低，因为文风评分的取值范围大，几乎独自决定了总分。分别归一化时，正确性给出 $`(1,-1,1,-1)`$，文风的标准差为 $`\sqrt5\approx2.236`$，给出约 $`(-1.342,1.342,-0.447,0.447)`$，相加得 $`(-0.342,0.342,0.553,-0.553)`$。第三条回答改为得到鼓励；第一条的文风分最低，仍略受压低。如果正确性更重要，就要增大它的权重，或者规定答错时文风不得分。

## 参考文献

1. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024，第 2.2—2.3 节。回答层面 REINFORCE 和 RLOO 在 LLM 中的应用。[已发表论文](https://aclanthology.org/2024.acl-long.662/)。
2. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300v3，2024 年 4 月 27 日，第 4.1 节，尤其是式 (3)—(4)。GRPO 及其结果奖励、过程奖励版本的来源。[指定版本论文](https://arxiv.org/html/2402.03300v3)。
3. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature，2025。“DeepSeek-R1”与 Methods 中的“GRPO”部分介绍了 R1-Zero 和多阶段训练流程。[已发表论文](https://www.nature.com/articles/s41586-025-09422-z)。
4. Hu, Liu, and Wei. *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. arXiv:2501.03262v2，2025 年 4 月 3 日，第 3 节及附录 A。该版本区分基本变体与 baseline 变体，标题和内容均与 v1 不同。[指定版本论文](https://arxiv.org/html/2501.03262v2)。
5. Li et al. *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. arXiv:2310.10505v4，2024 年 5 月 16 日，第 4.2 节。贪心回答基线的来源。[指定版本论文](https://arxiv.org/html/2310.10505v4)。
6. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning **8**，229–256，1992。原始 REINFORCE 算法。[出版方页面与 DOI](https://doi.org/10.1007/BF00992696)。
7. Kool, W., van Hoof, H., and Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop on Deep Reinforcement Learning Meets Structured Prediction，2019 年 5 月。较早的多样本基线研究。[作者论文页面](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/)。
8. Greensmith, E., Bartlett, P. L., and Baxter, J. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*. Journal of Machine Learning Research **5**，1471–1530，2004。关于基线与方差降低的基础分析。[期刊论文](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf)。
9. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115v1，2024，第 4.1—4.3 节。SFT、离线 DPO 和在线 GRPO 流程。[官方技术报告](https://arxiv.org/html/2412.15115v1)。
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1，2025，第 4.2 节。初始推理阶段使用 GRPO。[官方技术报告](https://arxiv.org/html/2505.09388v1)。
11. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1，2025，第 3.1 节。分别说明组中心化与重要性修正后的 KL 估计器。[官方技术报告](https://arxiv.org/html/2512.02556v1)。
12. Cohere. *Command A: An Enterprise-Ready Large Language Model*. arXiv:2504.00698，2025，第 3.2.2.2 节。报告了离线 CoPG、在线同策略 CoPG，以及同策略情形与 RLOO 的等价关系。[官方技术报告](https://arxiv.org/pdf/2504.00698)。
13. Liu et al. *GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization*. arXiv:2601.05242v1，2026 年 1 月 8 日，第 2—3 节，式 (4)—(8)，以及第 4.2 节。各奖励分别归一化、批次归一化与有条件的奖励。[指定版本论文](https://arxiv.org/html/2601.05242v1)。

本章的算例、习题和 KL 求导均为教学构造。

---

[上一章：训练流程中的直接偏好优化](14-direct-preference-optimization.md) · [目录](../README.md) · [下一章：长回答的目标与稳定性](16-stable-reasoning-optimization.md)
