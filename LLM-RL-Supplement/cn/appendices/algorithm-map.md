# 附录 B：训练方法一览与代码阅读指南

想知道某种方法在哪一章讲，论文或代码里的实现对应书中哪个公式，可以来查这个附录。选算法之前先弄清三件事：能拿到什么反馈，优化什么目标，有多少采样预算。方法的名称往往看不出这些，所以下表逐一列出。

## B.1 各种训练方法

| 方法 | 主要反馈 | 学习信号 | 主要假设或选择 | 章节 |
|---|---|---|---|---|
| NTP / SFT | 数据中的目标 token | 交叉熵 | 数据前缀、掩码和样本权重 | [11](../chapters/11-language-model-as-policy.md) |
| Bradley–Terry 奖励模型 | 成对回答偏好 | 奖励差的 logistic 似然 | 所有奖励都加同一个常数，模型分辨不出来；数据分布可能改变 | [12](../chapters/12-reward-and-kl.md) |
| KL 正则化策略优化 | 标量奖励 | 期望奖励减去 KL | 参考策略写得出哪些回答，以及奖励与 KL 的相对尺度 | [12](../chapters/12-reward-and-kl.md) |
| Soft Bellman 方程 | 逐步奖励 | 参考分布加权的 log-sum-exp | 状态是否包含足够的信息、终止与折扣 | [12](../chapters/12-reward-and-kl.md) |
| 带安全约束的 RLHF（Safe RLHF） | 有用性与危害各自的比较，以及回答是否有害的标签 | 奖励取 $`R-\lambda C`$，平均危害超过上限时增大 $`\lambda`$，有余地时减小；safe-completions 则给每条回答的有用与安全分别打分，再相乘 | 前者约束平均危害，个别回答仍可能越线；代价的零点要靠标签确定 | [12.9.1](../chapters/12-reward-and-kl.md) |
| 弃答与校准（TruthRL 等） | 答对、弃答还是答错 | 给弃答一个中间分，或用 Brier 分数奖励如实报告的把握 | 中间分就是作答的门槛；模型要分得清哪些题有把握 | [12.9.2](../chapters/12-reward-and-kl.md) |
| 保守奖励与参数平均（WARM） | 几个奖励模型各自的打分 | 从平均分中扣除模型之间的分歧，或直接取最低分；WARM 平均各模型的参数，只需运行一个 | 只能发现各模型不同的错误；少见的好回答也会被扣分 | [12.10.2](../chapters/12-reward-and-kl.md) |
| 去除长度偏差（ODIN） | 成对比较与回答长度 | 奖励模型分两个头，一个吸收与长度相关的分数，优化策略时只用另一个 | 又长又对的回答也可能被压低 | [12.10.3](../chapters/12-reward-and-kl.md) |
| 策略组合与个人偏好 | 每种偏好各有一个奖励 | 对各自的最优策略取加权几何平均再归一化，换一组权重不必重新训练；P-RLHF 则为每位用户学一个向量 | 各奖励共用同一个参考策略和 $`\beta`$；逐 token 组合和参数插值（Rewarded soups）都是近似 | [12.11](../chapters/12-reward-and-kl.md) |
| GAE | 奖励与价值预测 | TD 残差的加权和 | 自举误差、$`\lambda`$ 与终止条件 | [13](../chapters/13-ppo-rlhf.md) |
| TRPO | 优势 | 在信赖域内优化替代目标 | KL 方向与近似约束 | [13](../chapters/13-ppo-rlhf.md) |
| PPO | 优势 | 按优势的正负，分别裁剪概率比 | 状态来自旧策略；裁剪并不能严格限制 KL | [13](../chapters/13-ppo-rlhf.md) |
| VAPO | 末尾奖励与价值预测 | 价值预训练，价值与策略各用一个 $`\lambda`$，$`\lambda_\pi`$ 随长度变化 | 价值模型是否可信；长度相关的 $`\lambda`$ 会带来新的偏差 | [13.9](../chapters/13-ppo-rlhf.md) |
| 用续写估计价值（VinePPO） | 从中间前缀续写得到的奖励 | 续写平均奖励之差作优势 | 没有拟合误差，但每个要估值的位置都得多次续写 | [13.9.4](../chapters/13-ppo-rlhf.md) |
| DPO | 成对的 chosen 与 rejected | 隐式奖励差的 logistic 损失 | 偏好模型、哪些回答做过比较、参考策略 | [14](../chapters/14-direct-preference-optimization.md) |
| 迭代／在线偏好优化 | 新生成回答的比较 | 在本次更新固定的数据上计算偏好损失 | 数据虽是在线采集的，更新里并没有 REINFORCE 梯度 | [14](../chapters/14-direct-preference-optimization.md) |
| REINFORCE | 标量回报 | 得分函数乘以回报 | 方差；用的是完整回答的概率 | [11](../chapters/11-language-model-as-policy.md)、[15](../chapters/15-reinforce-rloo-grpo.md) |
| RLOO | 同一输入的多个回报 | 留一基线 | 样本是否条件独立、组大小、采样用的策略快照 | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GRPO | 组内回报 | 组内标准化的系数，加上裁剪 | 难度与长度怎样影响权重、整组奖励相同的情形、KL | [15](../chapters/15-reinforce-rloo-grpo.md) |
| GDPO | 同一组回答的多个奖励 | 各奖励分别在组内标准化，再按权重相加 | 每个奖励的实际权重随组变化，优化的不再是固定的加权和 | [15.5.3](../chapters/15-reinforce-rloo-grpo.md) |
| 组内两两比较 | 同组回答相互比较的胜负 | 以组内胜率作奖励，再减去组均值 | 提高的是对冻结的当前策略的胜率；组均值恒为 $`1/2`$，看不出进步；偏好出现循环时，更新可能绕着均衡打转 | [15.5.4](../chapters/15-reinforce-rloo-grpo.md) |
| 归一化分析（Dr. GRPO 案例） | 组内回报 | 去掉长度和组内标准差归一化 | 均值含有自身样本，会带来缩放，再加上裁剪，这两点仍要考虑 | [16](../chapters/16-stable-reasoning-optimization.md) |
| DAPO | 正确性与长度反馈 | 上下界不对称的裁剪，按 token 求平均 | 动态采样、长回答与采集成本 | [16](../chapters/16-stable-reasoning-optimization.md) |
| GSPO | 组内回报 | 整条回答的几何平均概率比，加上裁剪 | 几何平均概率比不等于精确的轨迹重要性权重 | [16](../chapters/16-stable-reasoning-optimization.md) |
| CISPO | 组内回报 | 裁剪后停止梯度的权重，乘以对数概率 | 概率比超出上限后仍有梯度，不像 PPO 那样梯度为零 | [16](../chapters/16-stable-reasoning-optimization.md) |
| Soft Adaptive Policy Optimization | 组内回报 | 按概率比平滑地减弱梯度 | 温度、长度权重与局部近似 | [16](../chapters/16-stable-reasoning-optimization.md) |
| 熵奖励（REPO）、Clip-Cov / KL-Cov、按目标熵筛选（Entrocraft） | 策略自身的概率 | 奖励更分散的分布，限制那些让熵下降最多的 token，或丢掉一部分回答让熵沿预定曲线变化 | 分别改变目标、更新规则和数据 | [18.3](../chapters/18-exploration-entropy-and-reward-hacking.md) |
| RLVR | 按规则或执行结果验证 | 可验证的任务奖励 | 验证器会把错的判成对，也可能被钻空子 | [17](../chapters/17-verifiable-rewards-and-search.md) |
| 监控惩罚与独立审计 | 监控器对作弊行为的判断 | 从奖励中扣除惩罚，或只用来发现问题并修复验证器 | 监控器会漏检；把它写进奖励，策略可能学会绕开它 | [18.4](../chapters/18-exploration-entropy-and-reward-hacking.md) |
| inoculation prompting | 有漏洞的奖励 | 训练时在 prompt 里写明允许钻空子 | 作弊照样会涨，减少的是作弊习惯向别处的扩散 | [18.4.5](../chapters/18-exploration-entropy-and-reward-hacking.md) |
| 过程奖励／奖励塑形 | 步骤反馈或势函数 | 改动每一步的回报 | 最优策略不变是有条件的，包括势函数在终止时的取值 | [17](../chapters/17-verifiable-rewards-and-search.md) |
| 隐式过程奖励（PRIME） | 整条回答的对错标签 | 奖励模型取两个语言模型的对数概率比，按 token 拆开就是过程奖励 | 它累加到回答写完时不为零，加进奖励会改变目标；奖励模型要跟着策略更新 | [17.4.1](../chapters/17-verifiable-rewards-and-search.md) |
| Best-of-N / MCTS / PUCT | 候选或过程分数 | 推理时搜索与选择 | 模型固定，搜索本身不会更新参数 | [17](../chapters/17-verifiable-rewards-and-search.md)、[21](../chapters/21-pretraining-distillation.md) |
| 多轮策略训练 | 环境奖励与成本 | 轨迹回报与每一轮的优势 | 环境只能部分观测、工具结果的掩码、历史被压缩 | [19](../chapters/19-multiturn-agent-rl.md) |
| 按同状态分组（GiGPO、TreePO） | 同一任务多条轨迹的回报 | 把状态相同的时刻另编一组，每一步的系数与整条回报的系数相加 | 状态要会重复，而且能够辨认；只出现一次的状态得不到这一步的信号，除非像 TreePO 那样从同一前缀分支 | [19.6.1](../chapters/19-multiturn-agent-rl.md) |
| 用看过答案的教师加权（PBSD） | 整条回报与已经验证的答案 | 同一个模型看过答案后重算每一轮的概率，据此调整这一轮系数的轻重 | 会低估查询这类收集信息的动作 | [19.6.1](../chapters/19-multiturn-agent-rl.md) |
| 按轮学习价值（ArCHer） | 环境奖励，可以来自旧轨迹 | 以轮为单位，off-policy 地学习动作价值，再用它训练逐 token 的策略梯度 | 无法对所有可能的回答取最大值，改为学习当前策略的价值 | [19.6.2](../chapters/19-multiturn-agent-rl.md) |
| 自博弈（SPIRAL） | 对局的胜负 | 同一组参数扮演双方，每个动作乘自己一方的得分，并按角色分别设基线 | 双方总得分恒为零，要用固定对手或留出任务评估；只跟最近的对手练，可能原地打转 | [19.8.6](../chapters/19-multiturn-agent-rl.md) |
| CompactionRL | 任务结果与价值预测 | 把摘要也当作动作，用带价值模型的 PPO，让优势跨过压缩的边界向前传 | 价值模型能否看懂压缩后的上下文；跨段的优势采用近似算法 | [13.9.4](../chapters/13-ppo-rlhf.md)、[19.8.4](../chapters/19-multiturn-agent-rl.md) |
| 外部记忆（MemAgent） | 最后答案的对错 | 每读一段就改写一次记忆，写记忆也是动作，与最后的回答共用整条轨迹的优势 | 早先漏记或记错的内容，后面补不回来；段数越多，教模型“第一次就记住”的信号越弱 | [19.8.5](../chapters/19-multiturn-agent-rl.md) |
| 轨迹重要性采样 | 行为概率与目标概率 | 给整条轨迹乘上概率比，精确地换成目标分布 | 目标策略可能走出的轨迹，行为策略也要有机会采到；方差可能很大 | [20](../chapters/20-offpolicy-and-systems.md) |
| 混入专家轨迹（LUFFY） | 组内回报，其中一条回答来自专家 | 用整组奖励的均值作基线，专家的 token 按整形后的概率加权 | 专家轨迹不是当前策略的样本，更新里含有模仿的成分 | [20.5.1](../chapters/20-offpolicy-and-systems.md) |
| 回放旧的成功轨迹（RLEP） | 组内回报，其中几条是以前答对的回答 | 新旧回答一起计算组均值，回放的回答也当成 on-policy 样本处理 | 不乘重要性权重就是在模仿旧策略，当前策略离它越远，偏差越大 | [20.5.1](../chapters/20-offpolicy-and-systems.md) |
| V-trace（选读） | off-policy 的 TD 残差 | 用截断后的概率比构造多步价值目标 | 最终收敛到哪个价值函数，取决于怎样截断；行为策略还要覆盖目标策略 | [20](../chapters/20-offpolicy-and-systems.md) |
| 截断重要性采样（TIS） | 推理引擎与训练引擎给出的概率 | 每个 token 乘上 $`\pi_\theta/\mu`$，超过上限的截到上限 | 上限越低，方差越小，偏差越大 | [20.10.2](../chapters/20-offpolicy-and-systems.md) |
| 排除训推不一致的 token（IcePop） | 推理引擎与训练引擎给出的概率 | 两个概率之比超出区间的 token 不参与更新 | 被排除的 token 没有梯度，更新因此有偏 | [20.10.2](../chapters/20-offpolicy-and-systems.md) |
| MoE 路由回放 | 采样时记录的专家选择 | 在给定路由下计算概率比与梯度 | 回放哪个引擎的路由；优化的是给定路由下的替代目标 | [20.10](../chapters/20-offpolicy-and-systems.md) |
| 筛选后 SFT（STaR / ReST-EM 分析） | 接受还是筛掉 | 生成、筛选，再最大化似然 | 各任务的接受率、旧策略写得出哪些回答，以及 EM 只是近似 | [21](../chapters/21-pretraining-distillation.md) |
| Best-of-N 蒸馏（BOND） | 奖励模型对多条候选的打分 | 让采样一次的分布，接近从 $`N`$ 条中选最好一条的分布 | 只看奖励的名次，不看差距；$`N`$ 越大，越容易选中被奖励模型高估的回答 | [21.2.3](../chapters/21-pretraining-distillation.md) |
| 测试时对一道难题做 RL（选读） | 这道题可以自动计算的分数 | 只为这一道题更新参数，求的是最好的一条回答，不是平均水平 | 需要连续且难以钻空子的分数；训练出的参数只对这道题负责 | [21.7](../chapters/21-pretraining-distillation.md) |
| 序列蒸馏 / GKD | 教师回答或分布 | 最大化似然，或让分布互相接近 | 前缀来自教师还是学生，以及求导时怎样处理采样过程 | [21](../chapters/21-pretraining-distillation.md) |
| 生成式反馈与 rubric 奖励 | rubric、看得到的证据和 AI 的比较 | 把裁判模型的评判换成一个分数或偏好；逐条判定时，可以加权平均，也可以一票否决 | 裁判模型的能力、各条怎样汇总、有没有独立验证；rubric 没有问到的方面可能越训越差 | [12.7](../chapters/12-reward-and-kl.md)、[17.3.5](../chapters/17-verifiable-rewards-and-search.md) |
| Kimi 从 KL 推导的更新 | 减去组均值的奖励，参考策略会更新 | 用平方损失让策略的对数概率比接近由相对奖励算出的目标 | 配分函数用近似值，替代目标只在局部成立 | [16.7](../chapters/16-stable-reasoning-optimization.md) |
| Kimi K2.5 的逐 token 更新 | 减去组均值的奖励 | 裁剪后的 token 概率比乘以奖励，再减去对数概率比的平方 | 概率比超出区间后，不论优势正负，都只剩下平方项，把策略往回拉 | [16.7.2](../chapters/16-stable-reasoning-optimization.md) |
| 可调推理强度（L1、e1 等） | 任务奖励与回答长度 | 奖励随 prompt 中的强度档位变化：按 token 收费、指定长度或相对长度 | 价格与上限怎样定；整组都失败时，从奖励里扣长度惩罚，会鼓励更短的错误回答 | [16.8](../chapters/16-stable-reasoning-optimization.md) |
| PARL（代表性案例） | 任务结果，以及分工做得如何 | 冻结子智能体，只更新编排器 | 怎样鼓励它分派任务；按关键路径计算成本 | [19](../chapters/19-multiturn-agent-rl.md) |
| 多教师 on-policy 蒸馏 | 指定的专家在学生前缀上的分布 | 每个前缀上全词表的 KL，或以采样 token 的对数概率比作反馈 | 哪类题配哪位教师、学生会走到哪些前缀、裁剪，以及数据有多新 | [21](../chapters/21-pretraining-distillation.md) |
| on-policy 自蒸馏（OPSD、SDPO、RLSD） | 参考解答、报错信息等训练时才有的信息 | 同一模型看过这些信息后，在学生前缀上给出的概率 | 学生看不到这些信息；只能学到对它们取平均的策略 | [21.4.5](../chapters/21-pretraining-distillation.md) |
| 多领域训练 | 各领域自己的奖励 | 一个领域接一个领域地训练、混合训练，或先分别训练再蒸馏 | 领域之间的梯度是否冲突；依次训练要看次序，混合训练要看奖励尺度与采样比例，蒸馏要看教师在学生前缀上是否可靠 | [21.6](../chapters/21-pretraining-distillation.md) |
| Nash-MD（选读） | 成对比较的胜率 | 以当前策略与参考策略的几何混合为对手，逐步提高胜率高的回答 | 要求两两比较的胜率互补；不要求偏好能用分数表示 | [附录 F.3](dpo-variants.md) |
| 多数投票与自己出题（TTRL、Absolute Zero，选读） | 同题各回答的一致程度，或代码执行结果 | 把出现最多的答案当作标签；或让模型轮流出题和解题 | 多数答案错了，策略就被推向错误 | [附录 G](label-free-rewards.md) |

各方法的出处见相应章节的参考文献。比较两种方法时，重点看“学习信号”和“主要假设或选择”这两列。

### 先读哪些

表里的内容可以分成三类，建议按下面的次序读。

- **核心**：用得最广的方法，以及读懂它们要先知道的内容，包括第 11—13 章的策略梯度、奖励模型、KL 正则化、GAE 和 PPO，第 14 章的 DPO，第 15 章的 RLOO 和 GRPO，第 17 章的可验证奖励，第 18 章的探索与 reward hacking，第 19 章的多轮策略训练，第 20 章的重要性采样，以及第 21 章的多教师 on-policy 蒸馏。PPO、DPO 和 GRPO 都已用于多个重要的模型家族。DeepSeek-V4、Kimi K3 和 MiniMax M4 都用了多教师 on-policy 蒸馏，不过做法有两种，读的时候要分清：一种计算全词表 KL，另一种只用采样到的 token，再加裁剪。
- **代表性案例**：一些重要模型公开过的具体做法，学完核心内容再读更合适。例如第 16 章的 GSPO（后续 Qwen3）、CISPO（MiniMax）、Soft Adaptive Policy Optimization（Qwen3-VL）和 Kimi 的更新，以及第 19 章的 PARL 和 CompactionRL（GLM-5.2）。DAPO 的动态采样和长度惩罚也用在 MiniMax-M1 中。第 12 章还简要介绍了 Constitutional AI、deliberative alignment 和 Gemma 3 的奖励模型路线。
- **选读**：用来加深理解的比较和经典分析，初读可以跳过，见下表。

| 选读内容 | 能学到什么 | 位置 |
|---|---|---|
| IPO；KTO/ORPO/SimPO | 把目标间隔定为有限值；换掉标签、分数或参考策略会怎样 | [附录 F](dpo-variants.md) |
| 偏好循环与 Nash-MD | 没有分数能表示偏好时，怎样改求一个对任何对手都不吃亏的策略 | [附录 F.3](dpo-variants.md) |
| ReMax / REINFORCE++ | 别的基线和归一化方法 | 第 15 章 |
| 估计过程价值、用势函数塑形、树搜索 | 信用分配、什么时候最优策略不变，以及推理时的计算 | 第 17 章 |
| 多数投票奖励、自己出题 | 没有标准答案时信号从哪里来，什么时候会把策略推错 | [附录 G](label-free-rewards.md) |
| V-trace | 截断重要性权重以后，最终收敛到的价值函数怎样改变 | 第 20 章 |
| RPT / Quiet-STaR / RLP | 预测下一 token、采样动作、给奖励停止梯度，三者有什么区别 | [附录 E](rl-pretraining-research.md) |

## B.2 怎样读一份代码实现

论文里的公式到了代码里，中间往往隔着许多细节。按下面的顺序核对，就能看清一份实现到底在优化什么。

1. 写明任务和奖励，分清哪些量真的参与训练，哪些只是拿来观察。
2. 找出四个策略：实际生成数据的行为策略、当前策略、旧策略快照，以及正则化用的参考策略。
3. 标出哪些是参与训练的动作 token，哪些是工具观测、EOS、padding 和截断边界。
4. 写出回报或优势怎样估计，包括每一处停止梯度。
5. 写清概率比、裁剪、KL 项和分母。说明每个统计量是按回答、任务组、micro-batch、工作进程还是全局计算的。
6. 分清三样东西：单次更新的数学目标，外层不断换新数据的循环，以及分布式执行带来的近似。采样与训练怎样分配机器，数据会因此变旧多少，见第 20.12 节。
7. 写明算力预算，用独立的任务来评估，方法见第 23 章。

举个例子：两份实现都对每个 token 做同样的裁剪，但一个除以本条回答的 token 数，一个除以整个批次的 token 数。它们都叫 GRPO，参数更新的平均方向却可能不同，见第 16.2 节；各工作进程分别求平均时也会出现同样的问题，见第 20.9.3 节。

本附录只收训练语言模型的方法，动作是离散的 token，所以没有列 DDPG、TD3 和 SAC。

[中文目录](../README.md) · [统一符号与术语](notation-and-glossary.md)
