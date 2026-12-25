# 附录 F：选读——DPO 之外的偏好目标

第 14 章的 DPO 建立在几个前提上：偏好服从 Bradley–Terry 模型，数据是同一输入下的回答对，分数是相对于参考策略的完整回答对数比。这些前提都可以换。本附录看几种换法：先推导 IPO，它改变了偏好的目标；再比较 KTO、ORPO 和 SimPO，它们改变了反馈类型或回答分数。符号沿用第 14 章式 (14.4) 的 $`u_\theta`$ 与 $`h_\theta`$。

## F.1 IPO：有限的目标间隔

DPO 的 logistic 似然有一个特点：如果某个回答对的偏好方向是确定的，间隔越大，损失越小，训练总在鼓励间隔继续变大。能不能让目标间隔是有限的？Identity Preference Optimization（IPO）换了一个出发点：不再拟合标量奖励差，而是优化一个回答与行为分布 $`\mu`$ 产生的回答相比时的平均获胜概率 [1]。

对固定输入，定义

```math
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\qquad\text{(F.1)}
```

它是概率的平均，所以总在 0 和 1 之间。对这个有界的分数做带参考正则化的优化：

```math
\max_\pi\left\{\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\right\},
\qquad \tau_{\mathrm{IPO}}>0.
\qquad\text{(F.2)}
```

这与第 12 章的问题形式相同，只是奖励换成了 $`g`$。代入那里的闭式解，得到最优对数比之差

```math
\log\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}
{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\qquad\text{(F.3)}
```

$`g`$ 有界，右边也就有界，目标间隔自然是有限的。

剩下的问题是，$`g`$ 不能直接观测，手里只有一次次比较的胜负。假设两个候选回答独立采自同一个 $`\mu`$，且交换顺序后偏好概率互补，那么总体拟合问题给出

```math
L_{\mathrm{IPO}}(\theta)
=\mathbb E\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
\qquad\text{(F.4)}
```

$`1/2`$ 是从哪里来的？记 $`\tau=\tau_{\mathrm{IPO}}`$，把一次观测到的比较和它的反向比较放在一起：标签分别为 1 和 0，对数比之差分别为 $`h`$ 和 $`-h`$，于是 $`\tfrac12[(h-1/\tau)^2+(-h)^2]=(h-1/(2\tau))^2+1/(4\tau^2)`$。最后一项是常数，不影响最优点。

还要说明，用胜负标签代替 $`g`$ 的差值，为什么仍能拟合式 (F.3)。令 $`f(y)=u_\theta(x,y)`$，因此 $`h(y,y')=f(y)-f(y')`$；再令 $`I`$ 表示 $`y`$ 是否获胜。当 $`y,y'\overset{\mathrm{iid}}\sim\mu`$ 且比较概率互补时，

```math
\mathbb E[hI]
=2\,\mathrm{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
```

分别以 $`I/\tau_{\mathrm{IPO}}`$ 和 $`(g(y)-g(y'))/\tau_{\mathrm{IPO}}`$ 为目标，写出两个平方损失并展开。由上式，二者依赖参数的交叉项相同，其余的差别与策略无关，所以最优解一样。注意这是对候选回答对取平均之后的结论，就单个回答对而言，两个目标通常并不相等。

要由此恢复完整的理想策略，还需要 $`\mu`$ 与 $`\pi_{\mathrm{ref}}`$ 的支持集相同，模型能表示目标策略，并且优化充分。如果事先按某种规则筛选过回答对，独立采样的前提就可能被破坏，上面的总体论证也要重新检查 [1]。

最后看一个数值。设只有两个回答，参考分布均匀，$`\tau_{\mathrm{IPO}}=0.5`$，偏好方向确定。DPO 会一直把间隔拉大，而式 (F.4) 在间隔为 1 时达到最小，偏好回答的概率为 $`\sigma(1)\approx0.7311`$。受到控制的只是这个回答对的间隔；如果还有其他回答没有参与比较，它们的概率仍像第 14.3.1 节那样不受直接约束。

## F.2 KTO、ORPO、SimPO 与长度归一化

三种方法各改动 DPO 的一个或几个前提。KTO 不要求同一输入下的回答对，只要对单个回答标明认可或不认可。ORPO 去掉参考策略，把监督学习与回答分数的比较合成一个目标。SimPO 也去掉参考策略，改为比较平均 token 对数概率，并要求二者之间有一个目标间隔 [2–4]。

| 方法 | 改变的问题 | 需要检查的主要限制 |
|---|---|---|
| KTO | 能否在没有同输入回答对的情况下，对单个回答给出认可或不认可？ | 类别失衡、饱和及参考点估计 |
| ORPO | 能否将监督学习与基于归一化回答分数的比较结合？ | 分数的含义与监督 token 掩码 |
| SimPO | 能否在没有参考策略的情况下，以目标间隔比较归一化对数概率？ | 长度加权、分数尺度及残余长度效应 |

再看它们的分数和损失。KTO 使用有界的 sigmoid 效用，与 DPO 的对数似然不同，因此极端样本的梯度会饱和，参考点怎样估计、两类标签是否平衡也都会影响结果。ORPO 一边拟合偏好回答，一边比较两个归一化分数的几率。SimPO 则直接比较平均 token 对数概率。具体损失见各篇原论文 [2–4]。

ORPO 和 SimPO 都用到了长度归一化，它会带来什么变化？定义 $`\overline\ell(y)=T^{-1}\log\pi_\theta(y\mid x)`$，它的指数是各 token 概率的几何平均，在所有回答上加起来一般不等于 1，所以不是回答的概率分布。

算一个例子。一条三 token 回答的总对数概率为 $`-3`$，一条两 token 回答的总对数概率为 $`-2.4`$。按总概率，较短的回答更高；按平均值 $`-1`$ 与 $`-1.2`$，较长的回答反而更高。排序反了过来。可见改变回答分数，就改变了优化目标，第 14.2 节从完整回答概率出发的推导不能直接搬过来。

## F.3 问答

**问：删除 DPO 的参考项能得到 SimPO 吗？**

还不够。SimPO 同时把对数概率之和换成了平均值，并加入了目标间隔，这两个选择都要另外规定。

## F.4 习题与解答

### 习题 F.1：有限间隔

两个回答的参考概率均为 $`1/2`$。令 $`\tau_{\mathrm{IPO}}=1`$，考虑一个确定的偏好方向。求使样本平方损失最小的偏好回答概率。

**解答。** 最优间隔为 $`h=1/2`$，因此 $`\pi_w/\pi_l=e^{1/2}`$，$`\pi_w=\sigma(1/2)\approx0.6225`$。

## 参考文献

1. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. 首次发表于 2023 年；AISTATS 2024；核对版本：arXiv v2，2023 年 11 月 22 日。第 4–5 节、定理 2、命题 3 与式 (8)–(17)：IPO 的目标、支持集假设与采样平方损失。[论文](https://arxiv.org/html/2310.12036v2)。
2. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024；核对版本：arXiv v3，2024 年 9 月 3 日。第 4.1 节、式 (8) 与“KL Estimate”：不成对反馈、停止梯度的参考点及其有偏批次近似。[论文](https://arxiv.org/html/2402.01306v3)。
3. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024。组合似然目标与偏好目标。[会议论文](https://aclanthology.org/2024.emnlp-main.626/) · [核对的 arXiv v2 版本](https://arxiv.org/html/2403.07691v2)。
4. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024。长度归一化评分与目标间隔。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) · [核对的 arXiv v2 版本](https://arxiv.org/html/2405.14734v2)。

---

[目录](../README.md) · [返回第 14 章](../chapters/14-direct-preference-optimization.md)
