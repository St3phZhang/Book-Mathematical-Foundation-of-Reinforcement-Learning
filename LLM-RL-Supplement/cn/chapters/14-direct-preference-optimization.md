# 第 14 章 直接偏好优化及其扩展

> 本章接续第 12 章的偏好奖励与 KL 正则化，以及第 13 章的 RLHF 流程。学习目标是：从一个明确的优化问题推导 DPO；理解离线偏好损失与在线策略梯度的关系；理解实际训练配方怎样结合 DPO、监督拟合和数据刷新；判断在线采样究竟改变了什么。IPO、KTO、ORPO、SimPO 留作对照不同假设与分数定义的选读内容。

## 14.1 能否直接从比较数据更新策略

上一章的训练链路先拟合奖励，再生成新回答，最后根据奖励更新策略。我们现在考虑一个更具体的问题：已经有一份比较数据

```math
D_{\mathrm{pref}}=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^{N},
```

能否只利用这些比较，直接调整策略的回答概率？

这个问题需要两个步骤。首先，从奖励函数确定它对应的理想策略；其次，把奖励模型的拟合问题改写成策略参数的拟合问题。第 12 章已经给出了第一个步骤所需的闭式关系。DPO 将这个关系代入偏好似然，从而得到一个直接作用于语言模型的训练损失。[1]

本章的必读主线是第 14.2—14.4 节的 DPO 推导与实现，以及第 14.8 节的数据刷新和 Llama 3 实例。第 14.5—14.7 节按“有限间隔、不成对反馈、去掉参考模型”三个问题组织选读方法；首次阅读可跳过，遇到相应数据条件时再推导具体损失。这些方法说明目标设计的差别，本章不据此声称它们都已成为重要模型的核心训练配方。

本章首先讨论固定数据集、固定参考策略的原始 DPO。训练损失只需要对已给定回答计算 log 概率。生成候选和收集比较仍然有成本，只是这些步骤可以在这轮优化开始前完成。

## 14.2 从正则化最优策略推导 DPO

### 14.2.1 奖励与最优策略之间的关系

固定输入 $`x`$、奖励 $`R`$、参考策略 $`\pi_{\mathrm{ref}}`$ 和 $`\beta>0`$。第 12 章的目标是

```math
\max_\pi\left\{
\mathbb E_{y\sim\pi}[R(x,y)]
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)
\right\}.
\qquad\text{(14.1)}
```

在有限支持、参考概率严格为正等条件下，最优策略为

```math
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}}{Z(x)}.
```

两边取对数，再解出奖励，

```math
R(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
\qquad\text{(14.2)}
```

对于同一个输入的两个回答，减法消去 $`\beta\log Z(x)`$：

```math
R(x,y_w)-R(x,y_l)
=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
\qquad\text{(14.3)}
```

关键是两个回答共享同一个输入。若把不同输入的回答随意配成一对，分区函数一般不同，不能使用同样的抵消。

### 14.2.2 将奖励差代入偏好似然

令待训练策略为 $`\pi_\theta`$，定义

```math
u_\theta(x,y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h_\theta(x,y_w,y_l)=u_\theta(x,y_w)-u_\theta(x,y_l).
\qquad\text{(14.4)}
```

这里不是先假定当前模型已经等于未知最优策略。我们把 $`\beta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ 当作一族待拟合的奖励分数：每个严格正概率策略都定义一个有限分数函数，每个有限奖励又通过式 (14.2) 对应一个最优策略，允许相差一个只依赖输入的常数。训练要从比较数据中选择这族分数中的合适成员。

因此，用 $`\pi_\theta`$ 参数化式 (14.3) 的奖励差，Bradley–Terry 模型的比较概率就变成 $`\sigma(\beta h_\theta)`$。对数据取负对数似然，得到

```math
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\big(\beta h_\theta(x,y_w,y_l)\big)\right].
}
\qquad\text{(14.5)}
```

式 (14.5) 不需要显式计算 $`Z(x)`$，也不需要训练一个独立的 $`r_\psi`$。如果一定要写一个与当前策略对应的隐式奖励，可以取

```math
\widehat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\qquad\text{(14.6)}
```

对这个奖励，$`\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{\widehat r_\theta(x,y)/\beta}=1`$，所以相应的最优分布恰好是 $`\pi_\theta`$。这是一种参数化关系，不能据此把当前隐式奖励视为已经准确恢复的真实人类效用。

### 14.2.3 “等价”需要哪些条件

上面的推导给出了一个连接，不能把所有有限样本训练过程都称为等价。要从总体偏好拟合推出理想的正则化最优策略，至少需要考虑以下条件。

- 偏好分布确实可以由相应的标量奖励差和 Bradley–Terry 模型表示。
- 参考策略覆盖需要学习的回答，相关概率比有定义。
- 比较数据足以识别所需的奖励差；有限候选集的比较图应有足够连通性。
- 策略模型能够表示相应的最优分布，并且优化达到所需解。
- 讨论的是总体分布或具有适当统计控制的估计，不能忽略有限样本噪声。

可以直接检查这些条件如何导出所需策略。固定回答对 $`y_1,y_2`$，设真实偏好概率为 $`q\in(0,1)`$，并记 $`h=u_\theta(x,y_1)-u_\theta(x,y_2)`$。对两种可能的标签取平均，得到

```math
C(h)=-q\log\sigma(\beta h)
-(1-q)\log(1-\sigma(\beta h)),\qquad
C'(h)=\beta[\sigma(\beta h)-q].
```

最小点满足 $`\beta h=\log(q/(1-q))`$。在 Bradley–Terry 假设下，右边就是 $`R(x,y_1)-R(x,y_2)`$。如果比较图连通，这些差值沿边传递，得到所有回答都满足 $`\beta u_\theta(x,y)=R(x,y)+c(x)`$；将对应概率归一化，就恢复式 (12.7)。比较图不连通时，每个连通分量仍有独立的未定偏移。这说明覆盖条件为什么必要，同时不要求每一种回答对都被观察到。

在这些理想条件下，DPO 的总体比较目标可以恢复与式 (14.1) 相应的策略。实际 DPO 与“先训练一个神经网络奖励模型，再运行有限轮 PPO”的参数化、数据分布、拟合误差和优化轨迹都不同。两个训练损失的数值也不是同一个函数。

## 14.3 DPO 梯度究竟推动什么

对单个偏好对，令 $`z=\beta h_\theta`$，则

```math
\ell_{\mathrm{DPO}}=-\log\sigma(z),
\qquad \frac{d\ell}{dz}=-\sigma(-z).
```

由于参考策略冻结，

```math
\nabla_\theta\ell_{\mathrm{DPO}}
=-\beta\sigma(-\beta h_\theta)
\left[
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right].
\qquad\text{(14.7)}
```

一个尚未被正确排序的比较得到较大的权重；一个已经有很大正间隔的比较得到较小权重。这里增加的是相对于参考模型的获胜回答与失败回答的 log 比率差。

完整回答的 log 概率仍然使用求和，

```math
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(14.8)}
```

在原始 DPO 推导中，不能不加说明地把它替换为平均 token log 概率。后面介绍的部分算法会显式做长度归一化，那属于目标设计的变化。

### 14.3.1 一个可手算的偏好对

仍使用参考概率 $`(0.5,0.25,0.25)`$。训练样本表示 $`y_A\succ y_C`$。当策略等于参考策略时，$`h_\theta=0`$，损失为 $`\log2\approx0.693147`$。

现在考虑新策略 $`(0.6,0.25,0.15)`$，取 $`\beta=1`$，有

```math
h_\theta=\log\frac{0.6}{0.5}-\log\frac{0.15}{0.25}
=\log2.
```

模型为该比较给出的概率是 $`\sigma(\log2)=2/3`$，损失为

```math
-\log(2/3)\approx0.405465.
```

对两个回答 log 概率的偏导分别为 $`-1/3`$ 和 $`+1/3`$。梯度下降会沿参数允许的方向推动相对间隔增大。

**相对间隔不能替代绝对概率检查。** 再考虑策略 $`(0.4,0.5,0.1)`$。它同样满足

```math
\log\frac{0.4}{0.5}-\log\frac{0.1}{0.25}=\log2,
```

因而对这一个偏好对的损失相同，但获胜回答 $`y_A`$ 的概率已经从 0.5 降到 0.4。另一个没有出现在该偏好对中的回答得到更多概率。

这个例子证明单个偏好间隔不能唯一确定完整生成分布，并不声称任意一次 DPO 梯度更新都会沿这个具体轨迹移动。共享神经网络参数、多输入训练、未比较回答与数据覆盖共同决定最终行为。

### 14.3.2 $`\beta`$ 的两层作用

在理想闭式关系中，$`\beta`$ 是奖励相对参考 KL 的权衡系数。在有限样本训练中，它还进入 sigmoid 和梯度尺度。增大 $`\beta`$ 会改变样本何时进入饱和区，也会改变局部梯度大小。不能仅凭某一步梯度前面有 $`\beta`$，就断言更大的 $`\beta`$ 总使最终模型偏离参考更远或更近。

可以用两个候选路线直接计算。令参考策略均匀，重复比较中第一条路线获胜的概率为 $`q=0.8`$。用 $`p=\sigma(\theta)`$ 表示选择它的概率，则 log 比率差为 $`h=\theta`$。第 14.2.3 节的总体损失满足

```math
\theta^*=\frac{\log4}{\beta},\qquad
p^*=\sigma\!\left(\frac{\log4}{\beta}\right),\qquad
-C'(0)=0.3\beta.
```

| $`\beta`$ | 初始下降方向 $`-C'(0)`$ | 最优第一路线概率 $`p^*`$ |
|---:|---:|---:|
| 0.5 | 0.15 | $`16/17\approx0.9412`$ |
| 1 | 0.30 | $`0.8`$ |
| 2 | 0.60 | $`2/3\approx0.6667`$ |

从参考策略出发、保持学习率相同时，较大的系数给出较大的第一步更新，其总体最优点却更接近均匀参考策略。某一点的梯度大小与最优点的位置是两个不同问题。

## 14.4 算法与实现边界

```text
算法 14.1  固定数据集上的原始 DPO

输入：偏好数据 D_pref、待训练策略 π_θ、冻结参考策略 π_ref、β > 0。
目标：最小化式 (14.5) 的经验偏好损失。

1. 可预先计算每个回答的参考 log 概率，保留相同分词与模板。
2. 重复若干训练批次：
     a. 读取 (x, y_w, y_l)。
     b. 用 teacher forcing 计算当前策略的两个条件回答 log 概率。
        只对回答 token 求和，按统一规则包含 EOS，排除 padding。
     c. u_w ← logπ_θ(y_w|x) - logπ_ref(y_w|x)。
        u_l ← logπ_θ(y_l|x) - logπ_ref(y_l|x)。
     d. L ← mean(softplus(-β (u_w - u_l)))。
     e. θ ← θ - α ∇_θ L；参考模型与数据均不接受梯度。
3. 用独立生成与评价检查点选择，不能只根据训练偏好准确率选择。
```

这里的 teacher forcing 表示在给定回答前缀上计算下一个 token 的概率。它不要求模型在训练时重新生成这个回答。若聊天模板、截断方式或 EOS 处理改变，即使文本相同，概率计算所对应的事件也可能改变。

直接偏好损失既有统计建模限制，也有优化限制。循环偏好违背标量 BT 假设；确定性的可分比较可能推动 log 比率持续增大；固定离线数据难以直接评价后来出现的新回答；偏好分类指标也不能代替实际生成质量评估。[2,8]

## 14.5 选读：IPO 的有限目标间隔

IPO 的全称是 Identity Preference Optimization。它从一个与 DPO 不同的偏好目标出发，而非只对 DPO 公式随意换一个损失。[2]

### 14.5.1 对行为分布的获胜概率

固定 $`x`$，令 $`\mu`$ 表示产生比较候选的行为分布，定义

```math
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\qquad\text{(14.9)}
```

这个数在 $`[0,1]`$ 中，表示回答与行为分布中随机候选比较时的平均获胜概率。IPO 考虑

```math
\max_\pi\left\{\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\right\},
\qquad\tau_{\mathrm{IPO}}>0.
\qquad\text{(14.10)}
```

这里另用 $`\tau_{\mathrm{IPO}}`$ 表示该目标的正则系数，避免把不同算法配置中的同名超参数直接当成可比较的数值。

依据第 12 章的结果，最优策略满足

```math
\log\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\qquad\text{(14.11)}
```

将左侧写成 $`h_\theta(y,y')`$，可以用平方损失拟合这些关系。原论文在候选独立采自同一 $`\mu`$、比较方向具有相应对称性等假设下，将总体目标转换为样本偏好损失：

```math
\boxed{
L_{\mathrm{IPO}}(\theta)
=\mathbb E_{(x,y_w,y_l)}
\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
}
\qquad\text{(14.12)}
```

若进一步要求式 (14.12) 的总体最优解唯一恢复式 (14.10) 的完整策略，还需候选行为分布与参考策略具有相同支持集，即 $`\mathrm{Supp}(\mu)=\mathrm{Supp}(\pi_{\mathrm{ref}})`$，并在该支持集上优化具有相同支持的策略；使用参数网络时还需能表示这个解。[2，定理 2] 独立采样与比较对称性本身，只能保证相应平方损失在 $`\mu`$ 覆盖的回答对上相差一个与参数无关的常数。未被覆盖的回答概率仍可能缺少约束。

这里的 $`h_\theta`$ 仍使用完整回答 log 概率差。某个实现若对它做长度平均，应该另行说明修改，不能直接援引原始完整分布推导。

---

**选读：为什么样本目标里出现二分之一**

固定一个无序回答对，令 $`h=h_\theta(y_w,y_l)`$，则交换顺序后为 $`-h`$。把偏好标签写成 Bernoulli 变量 $`I\in\lbrace 0,1\rbrace`$，在两种展示方向上平均平方残差，得到

```math
\frac12\left[(h-\tau_{\mathrm{IPO}}^{-1})^2+(-h-0)^2\right]
=\left(h-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2
+\frac{1}{4\tau_{\mathrm{IPO}}^2}.
```

最后一项不影响参数最优点。这说明样本目标中的二分之一来自有序比较的对称处理。

还需说明这个样本平方损失与式 (14.11) 的关系。令 $`h(y,y')=f(y)-f(y')`$，$`y,y'\overset{\mathrm{iid}}\sim\mu`$，并假设反向比较概率互补，则 $`\mathbb E_\mu g=1/2`$，而

```math
\mathbb E[hI]=2\,\mathrm{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
```

展开两个平方损失后，含参数的交叉项相同，其余差别与参数无关。这是在候选对上取总体期望后的恒等式，并不意味着每一对的标签 $`I`$ 等于 $`g(y)-g(y')`$。独立同分布采样与对称性正是这个转换的重要条件；不能对任意配对机制省略它们。

---

### 14.5.2 与 DPO 的直接比较

对一个总是标注为获胜的偏好对，DPO 的单样本损失随 $`h\to+\infty`$ 逐渐趋近零；IPO 的单样本损失在 $`h=1/(2\tau_{\mathrm{IPO}})`$ 处达到最小。

例如只有两个候选、参考概率均为 $`1/2`$，且 $`\tau_{\mathrm{IPO}}=0.5`$。目标间隔为 1，所以

```math
\frac{\pi(y_w)}{\pi(y_l)}=e,
\qquad\pi(y_w)=\frac{e}{1+e}\approx0.7311.
```

这个有限间隔抑制了该比较上的无限分离。它仍不能单独约束所有未观察回答的概率，也不提供任意神经网络训练的通用 KL 上界。

## 14.6 选读：KTO 与单个回答的好坏标签

DPO 与 IPO 都要求同一输入下的回答比较。另一类数据只有 $`(x,y,c)`$，其中 $`c=+1`$ 表示满意、$`c=-1`$ 表示不满意。KTO 利用这种不成对的二元反馈。[3]

保留 $`u_\theta(x,y)=\log(\pi_\theta/\pi_{\mathrm{ref}})`$。理论定义中的参考点为

```math
z_0(x)=\mathbb E_{y'\sim\pi_\theta}[u_\theta(x,y')]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)).
```

原论文的默认损失可以统一写为

```math
\boxed{
L_{\mathrm{KTO}}
=\mathbb E_{(x,y,c)}\left[
\lambda_c\left(1-\sigma\big(\beta_{\mathrm{KTO}}c[u_\theta(x,y)-\mathrm{sg}(z_0)]\big)\right)
\right].
}
\qquad\text{(14.13)}
```

$`\lambda_{+},\lambda_{-}>0`$ 控制两类样本的权重，$`\beta_{\mathrm{KTO}}>0`$ 控制饱和速度。这里没有对 sigmoid 再取负对数，这一点与 DPO 不同。该损失表达了相对于参考点的满意与不满意，而不是拟合某一个同输入回答对的 BT 比较概率。

**例 14.1。** 设 $`u=0.8`$、$`z_0=0.3`$、$`\beta_{\mathrm{KTO}}=2`$、类别权重为 1。对满意样本，损失为 $`1-\sigma(1)\approx0.2689`$；对相同概率比的不满意样本，损失为 $`1-\sigma(-1)\approx0.7311`$。两种标签产生相反更新方向。

实际训练若要精确估计 $`z_0(x)`$，需要从当前策略生成更多回答。原论文使用批内输入与其他样本回答错配等方式构造共享参考点，例如

```math
\widehat z_0=\max\left(0,\frac1B\sum_i
\log\frac{\pi_\theta(y_{j(i)}\mid x_i)}{\pi_{\mathrm{ref}}(y_{j(i)}\mid x_i)}\right),
\qquad j(i)\ne i,
\qquad\text{(14.14)}
```

并停止参考点梯度。因为错配回答来自离线数据，这个量一般是有偏的参考点近似，不能当作严格无偏的当前策略 KL 估计。

```text
算法 14.2  教学版 KTO 批次更新

1. 读取不成对数据 (x_i, y_i, c_i)，计算当前/参考回答 log 比率 u_i。
2. 按明确的批内错配规则构造式 (14.14) 的 z_hat，停止其梯度。
3. 根据满意或不满意标签选择 c_i 与类别权重 λ_c。
4. 计算 λ_c [1 - sigmoid(β_KTO c_i (u_i - z_hat))] 的平均。
5. 对策略求梯度；参考模型、标签和 z_hat 均不接受梯度。
```

由于 sigmoid 损失有界，极端样本可能进入梯度很小的区域，这种稳健性与饱和也有代价。类别失衡、反馈准则和参考点估计都会影响训练。KTO 的理论动机与认知效用有关，使用它不需要先假设语言模型已经准确模拟了人类心理过程。

## 14.7 选读：ORPO 与 SimPO 的无独立参考模型目标

原始 DPO 的参考模型负责定义概率变化的基准。去掉参考模型以后，必须重新说明优化目标。ORPO 和 SimPO 给出了两种具体设计。[4,5]

### 14.7.1 先区分总 log 概率与平均 log 概率

定义

```math
\overline\ell_\theta(x,y)=\frac1{T}\log\pi_\theta(y\mid x)
=\frac1T\sum_t\log\pi_\theta(a_t\mid s_t).
\qquad\text{(14.15)}
```

令 $`\widetilde p_\theta(x,y)=e^{\overline\ell_\theta(x,y)}`$。它是 token 概率的几何平均，位于 $`(0,1)`$，但在所有完整回答上一般不归一化。因此不能把它直接解释为模型生成整条回答的概率。

例如回答 A 有 3 个 token，总 log 概率为 -3；回答 C 有 2 个 token，总 log 概率为 -2.4。按完整回答概率，C 更大；按平均 log 概率，A 的 -1 高于 C 的 -1.2。长度归一化改变了比较准则。

### 14.7.2 ORPO：监督项加 odds 比较项

ORPO 对式 (14.15) 的几何平均分数构造 odds，

```math
o_\theta(x,y)=\frac{\widetilde p_\theta(x,y)}{1-\widetilde p_\theta(x,y)},
\qquad v_\theta(x,y)=\log o_\theta(x,y).
```

采用回答 token 平均负对数似然作为本节的监督项，目标为

```math
\boxed{
L_{\mathrm{ORPO}}
=\mathbb E\left[
-\overline\ell_\theta(x,y_w)
-\alpha_{\mathrm{OR}}\log\sigma\big(v_\theta(x,y_w)-v_\theta(x,y_l)\big)
\right],\quad\alpha_{\mathrm{OR}}>0.
}
\qquad\text{(14.16)}
```

第一个部分直接提高获胜回答的似然，第二个部分加入对拒绝回答的显式比较。原论文也将二者结合用于单阶段微调。[4] 本节统一采用条件回答 mask，具体复现需要核对原实现的模板与监督 token 范围。

为什么还要加入比较项？监督学习只看获胜答案时，模型可以学会某种一般写作形式，同时提升同类但较差回答的概率。需要注意，普通 softmax 交叉熵已经会通过归一化影响非目标 token 的 logit；不能说它对其他 token 的梯度全为零。ORPO 增加的是针对整条拒绝回答的显式相对训练信号。

设两个几何平均分数为 $`0.4`$ 和 $`0.2`$，则 odds 分别为 $`2/3`$ 和 $`1/4`$，比值为 $`8/3`$，比较项的损失为

```math
-\log\sigma(\log(8/3))=-\log(8/11)\approx0.3185.
```

这与直接拿完整回答概率作 odds 的算法不同。实现时应稳定计算 $`\log(1-e^{\overline\ell})`$，避免靠近 0 时的数值消减。

### 14.7.3 SimPO：平均 log 概率加目标间隔

SimPO 用平均 log 概率定义分数，并要求获胜回答与失败回答之间有一个正间隔：[5]

```math
\boxed{
L_{\mathrm{SimPO}}
=-\mathbb E\log\sigma\left(
\beta_{\mathrm{SimPO}}[
\overline\ell_\theta(x,y_w)-\overline\ell_\theta(x,y_l)]-m
\right),\qquad m>0.
}
\qquad\text{(14.17)}
```

这里 $`\beta_{\mathrm{SimPO}}`$ 是分数尺度，$`m`$ 是目标间隔，均不应与 DPO 的固定参考 KL 系数机械对应。

对前面的长度例子，平均 log 概率差为 $`0.2`$。若 $`\beta_{\mathrm{SimPO}}=2`$、$`m=0.3`$，sigmoid 的输入为 $`0.1`$，损失约为 $`0.6444`$。若间隔增大到 $`m=0.6`$，输入变成 $`-0.2`$，同样一对回答产生更强的改善需求。

平均 log 概率是一种明确的训练分数，不等同于所有采样或解码算法采用的完整序列概率准则。加入长度归一化也不能自动消除所有长度偏好；仍应在控制长度与不控制长度的评价中分别检查实际表现。

### 14.7.4 用统一计算步骤看这些变体

```text
算法 14.3  成对直接偏好目标的统一教学模板

读取 (x, y_w, y_l)，计算完整回答 logp_w、logp_l 和回答长度。

若使用 DPO 或 IPO：
  读取固定参考 logp，构造完整回答 log 比率差 h。
  DPO: loss ← softplus(-β h)。
  IPO: loss ← (h - 1/(2τ_IPO))²。

若使用 ORPO 或 SimPO：
  lbar_w ← logp_w / T_w；lbar_l ← logp_l / T_l。
  ORPO: 构造两个 log-odds；
        loss ← -lbar_w + α_OR softplus(-(v_w-v_l))。
  SimPO: loss ← softplus(-(β_SimPO(lbar_w-lbar_l)-m))。

对批次损失求平均，更新策略；明确学习率、mask 和超参数。
```

这个模板仅统一数据流。四个算法的统计目标、长度处理和正则机制保持各自定义。

## 14.8 在线与迭代偏好优化

固定数据集可能缺少当前模型新产生的回答。一个自然的扩展是交替执行以下步骤：用当前策略生成候选，获得比较，把比较用于直接偏好更新。Online AI Feedback（OAIF）明确研究了这类流程；Self-Rewarding Language Models 还让模型参与评价自身产生的候选。[6,7]

```text
算法 14.4  固定参考策略的在线 DPO 教学流程

固定 π_ref，选择独立比较器 Judge，初始化 π_θ。
重复：
  1. 采样输入 x，并按当前策略快照生成两个或更多回答。
  2. 由 Judge 比较回答，产生 (x, y_w, y_l)；处理并列/无效结果。
  3. 固定这批回答与标签，使用算法14.1执行规定数量的更新。
  4. 在独立评价集检查真实生成质量，并继续采样新回答。
```

比较器可以是人、另一个语言模型、奖励模型，也可以包含程序校验。更换反馈来源并不自动改变 DPO 损失。在线生成也不保证反馈可靠，更不保证模型能够探索到所有有价值的回答。

### 14.8.1 在线采样不等于策略梯度

设 $`\ell_\theta`$ 是一个偏好损失。若定义

```math
F(\theta)=\mathbb E_{y_1,y_2\sim\pi_\theta}[\ell_\theta(y_1,y_2)],
```

则其完整梯度一般同时包含

```math
\nabla F
=\mathbb E\left[
\nabla_\theta\ell_\theta
+\ell_\theta\big(\nabla_\theta\log\pi_\theta(y_1)
+\nabla_\theta\log\pi_\theta(y_2)\big)
\right],
\qquad\text{(14.18)}
```

这里省略了输入，并假设比较器在给定回答后固定。实际在线 DPO 常把采样和标注停止梯度，只保留 $`\nabla_\theta\ell_\theta`$。OAIF 的原文明确说明了这种处理。[6] 因此它是“重新采样，再拟合当轮偏好”的迭代程序，不能直接称为式 (14.18) 的无偏梯度，也不能仅凭在线采样就把它等同于 REINFORCE。

这种迭代程序需要用自身的目标和分析解释。把采样分布、训练损失与梯度路径分开记录，才能正确比较算法。

### 14.8.2 固定参考与更新参考

如果每轮都相对于同一个 $`\pi_{\mathrm{ref}}`$ 训练，参考正则的含义保持固定。如果每轮把参考模型更新为上一轮策略，就变成相对于局部检查点的连续优化步骤。每一步偏移很小，累计偏移仍可能很大。这两种方案应使用不同实验配置名称，不能统称为“迭代 DPO”后省略差异。

如果反馈模型也由自己更新，还需要区分策略质量提高与评价标准漂移。使用独立留出评价、外部可验证任务和固定基准比较器，有助于识别这种变化。不能只用同一个不断更新的模型给自己评分来证明持续提升。

### 14.8.3 实际采用：Llama 3 中的 DPO、监督项与数据刷新

Llama 3 的技术报告给出了一个具体配方：反复进行奖励排序后的回答选择、SFT 和 DPO，并在六轮迭代中刷新数据。其 DPO 训练会屏蔽特殊格式 token，并对获选回答加入系数为 $`0.2`$ 的负对数似然项。[9] 奖励模型在数据筛选中仍有作用，而 DPO 的参数更新可以直接使用比较数据。

为何加入监督项？第 14.3.1 节的两个策略 $`(0.6,0.25,0.15)`$ 和 $`(0.4,0.5,0.1)`$ 对 $`y_A\succ y_C`$ 的 DPO 损失相同，但前者赋给获选回答更大的概率。用完整回答概率构造教学目标

```math
L_{\mathrm{pair+anchor}}
=L_{\mathrm{DPO}}-\alpha\log\pi_\theta(y_w\mid x),
\qquad \alpha>0.
\qquad\text{(14.19)}
```

取 $`\alpha=0.2`$，二者增加的损失分别为 $`-0.2\log0.6\approx0.1022`$ 与 $`-0.2\log0.4\approx0.1833`$。这个监督项在相同偏好间隔之外，又奖励对获选回答的拟合。这是两个固定分布的比较；共享参数上的梯度更新仍不保证每条获选回答的概率都上升。

式 (14.19) 使用完整回答概率以便手算，实际复现还应分别记录 DPO 和 NLL 的 mask 与 token 聚合方式。若屏蔽生成的格式或终止 token，剩余分数 $`\sum_t M_t\log\pi_\theta(a_t\mid s_t)`$ 通常不再等于原完整回答事件的 log 概率，不能直接把式 (14.2) 的精确等价证明套用到该分数。报告也未证明两个损失使用完全相同的 mask 和归一化。原始目标、额外监督项和工程处理需要分别说明。

## 14.9 如何选择要学习和实现的目标

| 方法 | 核心数据 | 独立固定参考模型 | 本章目标的主要变化 | 需要特别检查的条件 |
|---|---|---|---|---|
| DPO | 同输入偏好对 | 需要 | 用策略 log 比率参数化 BT 奖励差 | BT 假设、支持集、完整回答 logp |
| IPO | 同输入偏好对 | 需要 | 对行为分布获胜率建立有限间隔平方目标 | 配对分布假设、间隔与未观察回答 |
| KTO | 不成对满意/不满意标签 | 默认需要 | 相对于参考点的有界效用 | 类别权重、参考点偏差、饱和 |
| ORPO | 同输入偏好对 | 不需要 | 获胜回答监督项加几何平均 odds 比较 | 平均概率的含义、监督 mask |
| SimPO | 同输入偏好对 | 不需要 | 平均 logp 差加目标间隔 | 长度效应、间隔和尺度 |
| 在线 DPO | 反复生成并标注的偏好对 | 本章版本固定 | 更新数据分布，沿用 DPO 损失 | 采样停止梯度、比较器误差、参考更新规则 |

这张表按可用信息和目标区分方法，没有给出跨任务的统一性能排名。若任务已经有廉价准确的程序奖励，可以直接研究下一章的在线策略梯度；若反馈是固定的人类比较数据，DPO 及其变体提供了另一条明确的训练路径。

## 14.10 问题与回答

**DPO 是否属于强化学习？** 它与 KL 正则化奖励最大化具有明确的数学联系，常被放在广义 RLHF 或偏好对齐体系中。原始训练算法是固定比较数据上的直接偏好优化，没有在线 rollout 的 REINFORCE/PPO 更新环路。说明目标、数据和更新方式比只给一个分类标签更准确。

**DPO 没有独立奖励模型，是否没有奖励过度优化？** 隐式奖励和偏好损失同样可能被有限样本误差、分布变化和错误标签影响。取消一个独立网络并未取消偏好建模假设。

**能否删除 DPO 的参考项，就得到 SimPO？** 不能。SimPO 还显式使用平均 token log 概率和目标间隔；这些变化共同定义式 (14.17)。

**有了在线 DPO，是否不需要 PPO 或 GRPO？** 不同方法利用的反馈形式和更新机制不同。可验证奖励、昂贵偏好标注、多轮环境和采样预算会影响选择，没有从这些公式直接推出的普适替代关系。

**SFT 与偏好优化能否混合？** 可以。Llama 3 在 DPO 中加入获选回答 NLL。[9] 式 (14.19) 展示了这个监督项怎样补充单个相对间隔缺少的信息。选读的 ORPO 也包含监督项。应报告总目标、mask 和归一化，避免把混合配方的效果全部归因于原始 DPO。

## 14.11 习题与解题要点

### 习题 14.1：验证分区函数抵消

令 $`R(y_A)=2`$、$`R(y_B)=1`$，$`\beta=1`$。使用第 12 章的最优策略，求

```math
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
```

**解题要点。** 两项分别为 $`2-\log Z`$ 和 $`1-\log Z`$，差为 1。相应比较概率为 $`\sigma(1)`$。不需要枚举或计算其他回答的 $`Z`$ 才能求出这个差。

### 习题 14.2：偏好排序与完整分布

参考概率为 $`(0.5,0.25,0.25)`$。说明为什么 $`(0.6,0.25,0.15)`$ 与 $`(0.4,0.5,0.1)`$ 对单个 $`y_A\succ y_C`$ 样本具有相同 DPO 损失。

**解题要点。** 二者的 $`\pi(y_A)/\pi(y_C)`$ 都等于 4；参考比率等于 2，所以 $`h=\log2`$。一个相对比率不能确定三维分布，未比较回答的概率仍有自由度。

### 习题 14.3：有限间隔

两个回答的参考概率均为 $`1/2`$。IPO 的 $`\tau_{\mathrm{IPO}}=1`$，且只有一个确定偏好方向。求单样本平方损失最小时的获胜回答概率。

**解题要点。** $`h=1/2`$，因此 $`\pi_w/\pi_l=e^{1/2}`$，$`\pi_w=\sigma(1/2)\approx0.6225`$。

### 习题 14.4：KTO 的损失类型

设满意样本的标准化间隔为 $`v=\beta_{\mathrm{KTO}}(u-z_0)`$。分别写出 KTO 单样本损失 $`1-\sigma(v)`$ 与负 log-sigmoid 损失对 $`v`$ 的导数。它们在 $`v\to-\infty`$ 时有什么不同？

**解题要点。** 前者导数为 $`-\sigma(v)(1-\sigma(v))`$，趋于 0；后者为 $`-\sigma(-v)`$，趋于 -1。两个目标对极端错误样本的梯度处理不同。

### 习题 14.5：完整概率与几何平均

两个长度分别为 2、4 的回答，其每个 token 条件概率都为 0.5。求完整回答概率和几何平均概率。它们用于 ORPO 时应如何解释？

**解题要点。** 完整回答概率为 $`0.25`$ 与 $`0.0625`$，几何平均均为 $`0.5`$。ORPO 使用的是经过长度归一化的分数及其 odds，不能解释为两条完整回答发生事件的真实几率。

### 习题 14.6：在线采样的梯度

解释为什么“回答来自当前策略”不足以证明只反向传播偏好损失得到 $`\nabla F`$。

**解题要点。** $`F`$ 的期望分布也依赖参数，完整导数包含式 (14.18) 的分布导数项。采样后停止梯度的迭代优化使用了不同的更新规则，需要单独分析。

### 习题 14.7：获选回答的监督项

对习题 14.2 中的两个策略，在相同 DPO 损失上加入 $`-\alpha\log\pi_\theta(y_A\mid x)`$。当 $`\alpha>0`$ 时哪个策略损失更小？若监督项屏蔽了一个生成 token，还能直接使用完整回答概率计算吗？

**解题要点。** 赋给 $`y_A`$ 概率 $`0.6`$ 的策略损失更小。屏蔽后应按对应 token 的 log 概率和计算；完整回答概率包含全部生成决策，一般不能替代被屏蔽后的分数。

## 本章文献

1. Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model**，2023；本文核对 arXiv v3，2024。§3–5、附录 A.1–A.4；式 (4)–(7) 给出奖励重参数化、DPO 目标和梯度。<https://arxiv.org/html/2305.18290v3>
2. Azar et al. **A General Theoretical Paradigm to Understand Learning from Human Preferences**，2023，arXiv v2；AISTATS 2024。§4–5、式 (8)–(17) 给出 IPO 的目标、采样条件和平方损失。<https://arxiv.org/html/2310.12036v2>
3. Ethayarajh et al. **KTO: Model Alignment as Prospect Theoretic Optimization**，2024，arXiv v3。§4.1、式 (8)、KL Estimate 小节；本章保留不成对反馈、停止参考点梯度和有偏批次近似的区别。<https://arxiv.org/html/2402.01306v3>
4. Hong et al. **ORPO: Monolithic Preference Optimization without Reference Model**，2024，arXiv v2。§4.1–4.3、式 (3)–(7)。<https://arxiv.org/html/2403.07691v2>；作者代码：<https://github.com/xfactlab/orpo>
5. Meng et al. **SimPO: Simple Preference Optimization with a Reference-Free Reward**，2024，arXiv v2。§2、式 (4)–(6)。<https://arxiv.org/html/2405.14734v2>；作者代码：<https://github.com/princeton-nlp/SimPO>
6. Guo et al. **Direct Language Model Alignment from Online AI Feedback**，2024，arXiv v2。§3、Algorithm 1，明确说明对采样与标注步骤停止梯度。<https://arxiv.org/html/2402.04792v2>
7. Yuan et al. **Self-Rewarding Language Models**，2024；本文核对 arXiv v3，2025。§2.2–2.4 的反馈生成和迭代训练。<https://arxiv.org/html/2401.10020v3>
8. Tang et al. **Understanding the performance gap between online and offline alignment algorithms**，2024，arXiv v1。§5–7 的判别与生成表现、采样分布分析。本文只用其支持需要分别评价这两类指标，不把论文特定实验排序当作普遍定理。<https://arxiv.org/html/2405.08448v1>

9. Grattafiori et al. **The Llama 3 Herd of Models**，2024，arXiv v3。§4.1.2–4.1.6 记录奖励排序筛选、SFT、DPO 格式 mask、获选回答 NLL 和六轮迭代。<https://arxiv.org/html/2407.21783v3>

---

[上一章：PPO 与 RLHF](13-ppo-rlhf.md) · [目录](../README.md) · [下一章：REINFORCE、RLOO 与 GRPO](15-reinforce-rloo-grpo.md)
