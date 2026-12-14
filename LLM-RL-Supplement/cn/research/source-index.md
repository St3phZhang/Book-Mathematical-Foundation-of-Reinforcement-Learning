# 一手来源索引

> 历史资料：本文件记录较早中文版的设计、来源或验证状态。当前中文版已按英文基线同步；请以[中文目录](../README.md)、[附录 C](../appendices/source-guide.md)、[附录 D](../appendices/validation-and-reproducibility.md)和[本次同步报告](../../review/chinese-sync-2026-12-14/README.md)为准。

**资料快照：2026-12-13。** 本索引整理第 11—21 章章末文献，以及 [原书核查记录](book-audit-notes.md)、[RLHF 与偏好来源记录](rlhf-sources.md)、[推理强化学习来源记录](reasoning-sources.md)。它用于追溯本补充教材的算法定义、推导依据和实现核对位置。

去重后共 **58 项一手来源**：**50 项论文或书籍、7 项作者或机构官方实现、1 项作者课程页面**。同一论文的摘要页、HTML、PDF，以及重复出现在不同章节的引用合并为一项；同一原书的仓库、章节 PDF 与出版页面也合并为一项。代码实现与论文分别计数。

版本采用以下规则：

- 章节已经给出 arXiv 版本号时，保留该明确版本。同一论文在另一个章节使用未带版本号的入口时，索引合并到已经明确采用的版本。
- STaR、Hinton 等人的知识蒸馏论文、Snell 等人的测试时计算论文，现有章末文献仅给出未带版本号的 arXiv 入口。本索引保留原链接并标明“未固定版本”，不补写推测的版本号。
- 官方代码页面若未固定提交，明确标记为可变页面。论文版本负责定义本书讲授的算法；代码链接供定位实现，不作为已经锁定的复现实验环境。
- “对应章节”列记录章末直接引用的位置；仅出现在研究记录中的材料单独注明。来源提供的研究结论与本书原创推导、四格导航算例分别理解。本索引不宣称覆盖快照日期以前的全部研究。

## 一、原书与课程入口

| 编号 | 名称与提供者 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S01 | Shiyu Zhao，Mathematical Foundations of Reinforcement Learning | [上游仓库固定提交 05c6c971818c1bb44ad9638b22bab12a35a976c3](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)；[Springer 出版页面](https://link.springer.com/book/10.1007/978-981-97-3944-8)；同一提交的[第 9 章 PDF](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/05c6c971818c1bb44ad9638b22bab12a35a976c3/3%20-%20Chapter%209%20Policy%20Gradient%20Methods.pdf)与[第 10 章 PDF](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/05c6c971818c1bb44ad9638b22bab12a35a976c3/3%20-%20Chapter%2010%20Actor-Critic%20Methods.pdf) | 18 章文献；11—21 章的前置知识与覆盖核查 | 核对十章结构、策略梯度、基线、重要性采样，以及 PPO/TRPO 在原书中仅作为进阶主题提及的范围 |
| S02 | Shiyu Zhao，作者公开课程主页 | [课程页面](https://www.shiyuzhao.net/opencourse)，未固定页面版本 | 研究记录：原书核查 | 作者课程与原书学习入口；不作为新增算法的定义来源 |

## 二、基础、训练流程与 RLHF

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S03 | Williams，Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning；REINFORCE | [DOI: 10.1007/BF00992696](https://doi.org/10.1007/BF00992696) | 11 | score-function 策略梯度与 REINFORCE 的原始来源 |
| S04 | Grattafiori et al.，The Llama 3 Herd of Models | [arXiv:2407.21783v3](https://arxiv.org/html/2407.21783v3) | 11、20 | 预训练与后训练阶段；拒绝采样、监督微调与偏好训练在流程中的位置 |
| S05 | Ouyang et al.，Training language models to follow instructions with human feedback；InstructGPT | [arXiv:2203.02155v1](https://arxiv.org/html/2203.02155v1) | 11、12、13 | SFT、比较奖励模型、PPO-RLHF 与混入预训练梯度的 PPO-ptx |
| S06 | Schulman et al.，High-Dimensional Continuous Control Using Generalized Advantage Estimation；GAE | [arXiv:1506.02438v6](https://arxiv.org/html/1506.02438v6) | 13、21 | 多步优势、TD 残差的指数加权，以及偏差与方差条件 |
| S07 | Schulman et al.，Trust Region Policy Optimization；TRPO | [arXiv:1502.05477v5](https://arxiv.org/abs/1502.05477v5) | 13 | 局部替代目标、KL 信赖域、Fisher 近似与理论条件和实用算法的区别 |
| S08 | Schulman et al.，Proximal Policy Optimization Algorithms；PPO | [arXiv:1707.06347v2 PDF](https://arxiv.org/pdf/1707.06347v2) | 13、19 | clip 与 min 的目标、多个小批次更新、局部代理目标的适用范围 |
| S09 | Xie et al.，Exploratory Preference Optimization: Harnessing Implicit Q*-Approximation for Sample-Efficient RLHF；XPO | [arXiv:2405.21046v1](https://arxiv.org/html/2405.21046v1) | 12 | KL 正则化 MDP 与 soft Bellman 关系；本书引用其数学设定，未扩写完整 XPO 算法 |
| S10 | Bai et al.，Constitutional AI: Harmlessness from AI Feedback | [arXiv:2212.08073v1](https://arxiv.org/html/2212.08073v1) | 12 | AI 批评与修订、监督阶段和 AI 偏好强化学习阶段 |
| S11 | Lee et al.，RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback | [arXiv:2309.00267v3](https://arxiv.org/html/2309.00267v3) | 12 | canonical RLAIF 与 direct-RLAIF；反馈来源与策略优化器的区分 |

## 三、直接偏好优化与在线偏好反馈

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S12 | Rafailov et al.，Direct Preference Optimization: Your Language Model is Secretly a Reward Model；DPO | [arXiv:2305.18290v3](https://arxiv.org/html/2305.18290v3) | 12、14、21 | BT 偏好、KL 正则最优策略、奖励重参数化、DPO 目标与梯度 |
| S13 | Azar et al.，A General Theoretical Paradigm to Understand Learning from Human Preferences；IPO | [arXiv:2310.12036v2](https://arxiv.org/html/2310.12036v2) | 14 | 行为分布上的获胜率目标、有限间隔平方损失、配对对称性与支持集条件 |
| S14 | Ethayarajh et al.，KTO: Model Alignment as Prospect Theoretic Optimization | [arXiv:2402.01306v3](https://arxiv.org/html/2402.01306v3) | 14 | 不成对满意标签、有界 sigmoid 效用、停止梯度参考点及有偏批内估计 |
| S15 | Hong et al.，ORPO: Monolithic Preference Optimization without Reference Model | [arXiv:2403.07691v2](https://arxiv.org/html/2403.07691v2) | 14 | 获胜回答监督项与 odds 比较；平均 token log 概率所构造的几何平均分数 |
| S16 | Meng et al.，SimPO: Simple Preference Optimization with a Reference-Free Reward | [arXiv:2405.14734v2](https://arxiv.org/html/2405.14734v2) | 14 | 平均 log 概率、分数尺度、目标间隔和无独立参考模型的目标设计 |
| S17 | Guo et al.，Direct Language Model Alignment from Online AI Feedback；OAIF | [arXiv:2402.04792v2](https://arxiv.org/html/2402.04792v2) | 14 | 在线采样、AI 比较、直接偏好更新，以及对采样和标注停止梯度 |
| S18 | Yuan et al.，Self-Rewarding Language Models | [arXiv:2401.10020v3](https://arxiv.org/html/2401.10020v3) | 14 | 模型参与反馈生成和迭代训练的实例；区分策略改进与评价标准变化 |
| S19 | Tang et al.，Understanding the performance gap between online and offline alignment algorithms | [arXiv:2405.08448v1](https://arxiv.org/html/2405.08448v1) | 14 | 分别评价偏好判别与实际生成表现；考察采样分布的作用 |

## 四、推理强化学习与策略优化变体

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S20 | Ahmadian et al.，Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs；RLOO | [arXiv:2402.14740v2](https://arxiv.org/html/2402.14740v2) | 15 | 整段 REINFORCE、leave-one-out 基线与同题独立样本条件 |
| S21 | Shao et al.，DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models；GRPO | [arXiv:2402.03300v3](https://arxiv.org/html/2402.03300v3) | 15 | 原始 GRPO、组内标准化、KL 样本表达式、终局与过程奖励版本 |
| S22 | DeepSeek-AI，DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | [arXiv:2501.12948v2](https://arxiv.org/html/2501.12948v2) | 11、15、17、20 | R1-Zero 与多阶段 R1、规则奖励、未成功尝试与奖励失真、推理能力蒸馏 |
| S23 | Hu, Liu and Wei，REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models | [arXiv:2501.03262v2](https://arxiv.org/html/2501.03262v2) | 15 | 回报与批次归一化、基线变体；采用 v2 的题名和定义 |
| S24 | Li et al.，ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models | [arXiv:2310.10505v4](https://arxiv.org/abs/2310.10505v4) | 15 | 贪心生成回报基线，以及采样策略与基线生成策略的职责 |
| S25 | Liu et al.，Understanding R1-Zero-Like Training: A Critical Perspective；Dr. GRPO | [arXiv:2503.20783v2](https://arxiv.org/html/2503.20783v2) | 16 | 去除组标准差与实际长度归一化、固定长度常数和权重偏移 |
| S26 | Yu et al.，DAPO: An Open-Source LLM Reinforcement Learning System at Scale | [arXiv:2503.14476v1](https://arxiv.org/html/2503.14476v1) | 16 | 不对称裁剪、动态采样、token 聚合与超长奖励 |
| S27 | Zheng et al.，Group Sequence Policy Optimization；GSPO | [arXiv:2507.18071v1](https://arxiv.org/html/2507.18071v1) | 16 | 长度归一化的序列比率、共享门控及 GSPO-token；与精确轨迹重要性权重区分 |
| S28 | MiniMax，MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention；CISPO | [arXiv:2506.13585v1](https://arxiv.org/html/2506.13585v1) | 16 | 对停止梯度的重要性权重裁剪，再乘 log 概率的目标 |
| S29 | Gao et al.，Soft Adaptive Policy Optimization；SAPO | [arXiv:2511.20347v1](https://arxiv.org/html/2511.20347v1) | 16 | sigmoid 软门控及正负优势温度；正文梯度从目标自行推导并保留优势因子 |

## 五、可验证奖励、探索、搜索与评价

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S30 | Lightman et al.，Let's Verify Step by Step | [arXiv:2305.20050v1](https://arxiv.org/html/2305.20050v1) | 17 | 结果监督与过程监督；固定生成器和候选选择的研究范围 |
| S31 | Wang et al.，Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations | [arXiv:2312.08935v2](https://arxiv.org/html/2312.08935v2) | 17 | 多次补全构造软/硬过程标签、候选排序与过程奖励 PPO |
| S32 | Ng, Harada and Russell，Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping | [作者公开论文 PDF](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf)，ICML 1999 论文 | 17 | 势函数差分与策略不变性；本书另用有限时域终止条件推导 |
| S33 | Silver et al.，Mastering the Game of Go without Human Knowledge；AlphaGo Zero | [DOI: 10.1038/nature24270](https://doi.org/10.1038/nature24270)；[同一原始论文的公开 PDF 副本](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf) | 17 | PUCT 选择、访问统计与回传；本书改写为单智能体文本前缀搜索 |
| S34 | Chen et al.，Evaluating Large Language Models Trained on Code；pass@k | [arXiv:2107.03374v2](https://arxiv.org/html/2107.03374v2) | 17、21 | 至少一个成功候选的含义，以及有限样本 pass@k 估计 |
| S35 | Gao, Schulman and Hilton，Scaling Laws for Reward Model Overoptimization | [arXiv:2210.10760v1](https://arxiv.org/html/2210.10760v1) | 17 | 代理奖励与金标准奖励模型的受控比较；PPO 与 best-of-N 的过度优化 |
| S36 | Yue et al.，Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? | [arXiv:2504.13837v4](https://arxiv.org/html/2504.13837v4) | 17 | 不同采样预算下的正确答案覆盖经验研究；保留其模型、任务和预算边界 |
| S37 | Snell et al.，Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)，章末来源未固定版本 | 21 | 测试时计算预算、搜索与模型规模比较的实验设置 |

## 六、多轮智能体、行为策略与分布式采样

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S38 | Jin et al.，Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning | [arXiv:2503.09516v4](https://arxiv.org/html/2503.09516v4) | 18 | 检索交互、多轮轨迹与工具返回 token 的策略损失掩码 |
| S39 | Luo et al.，Agent Lightning: Train ANY AI Agents with Reinforcement Learning | [arXiv:2508.03680v1](https://arxiv.org/html/2508.03680v1) | 18 | POMDP 中的状态、观测、整轮动作与信用分配 |
| S40 | Li et al.，Improving Search Agent with One Line of Code；Search Agent Policy Optimization | [arXiv:2603.10069v1](https://arxiv.org/abs/2603.10069v1) | 18；推理来源记录的缩写核查 | 多轮搜索代理的条件 KL 约束；与 S29 的 Soft Adaptive Policy Optimization 区分 |
| S41 | Liang et al.，SAPO: Single-Rollout Autoregressive Policy Optimization for Agentic Reinforcement Learning | [arXiv:2608.19842v4](https://arxiv.org/abs/2608.19842v4) | 18；推理来源记录的缩写核查 | 共享模型动作与价值估计、轮级 GAE 与 SARSA 辅助目标；单独标明 SAPO 全称 |
| S42 | Espeholt et al.，IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures；V-trace | [PMLR 80 论文页面](https://proceedings.mlr.press/v80/espeholt18a.html)；[正式论文 PDF](https://proceedings.mlr.press/v80/espeholt18a/espeholt18a.pdf) | 19、21 | 截断比率的不同作用、V-trace 递推、actor 优势与理想固定点 |
| S43 | Piché et al.，PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation | [arXiv:2509.19128v1](https://arxiv.org/html/2509.19128v1) | 19 | 重要性加权 REINFORCE、流水线、在途权重更新与旧 KV cache；与 V-trace 分开讲授 |
| S44 | Holtzman et al.，The Curious Case of Neural Text Degeneration；nucleus sampling | [arXiv:1904.09751v2](https://arxiv.org/abs/1904.09751v2) | 19 | top-p 候选集合截断与重新归一化；实际行为概率和支持集变化 |

## 七、预训练、生成筛选与知识蒸馏

| 编号 | 名称与方法 | 精确来源与版本 | 对应章节 | 用途 |
|---|---|---|---|---|
| S45 | Zelikman et al.，STaR: Bootstrapping Reasoning With Reasoning | [arXiv:2203.14465](https://arxiv.org/abs/2203.14465)，章末来源未固定版本 | 20 | 生成、rationalization、筛选与监督微调循环 |
| S46 | Singh et al.，Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models；ReST-EM | [arXiv:2312.06585v4](https://arxiv.org/html/2312.06585v4) | 20 | 生成筛选与 EM 解释；条件归一化、跨任务权重和 M 步目标的边界 |
| S47 | Dong et al.，Reinforcement Pre-Training；RPT | [arXiv:2506.08007v1](https://arxiv.org/html/2506.08007v1) | 11、20 | 用推理轨迹改善后续文本预测的目标、字节前缀匹配与研究范围 |
| S48 | Zelikman et al.，Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking | [arXiv:2403.09629v2](https://arxiv.org/html/2403.09629v2) | 20 | 内部思考采样、后续文本预测与奖励信号 |
| S49 | Hatamizadeh et al.，RLP: Reinforcement as a Pretraining Objective | [arXiv:2510.01265v2](https://arxiv.org/html/2510.01265v2) | 20 | 共享模型的思考策略和评分、组内优势及训练目标；总导数与共享基准抵消由正文另行分析 |
| S50 | Hinton, Vinyals and Dean，Distilling the Knowledge in a Neural Network | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)，章末来源未固定版本 | 20 | 教师软分布、温度与知识蒸馏的基础目标 |
| S51 | Agarwal et al.，On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes；GKD | [arXiv:2306.13649v3](https://arxiv.org/html/2306.13649v3) | 20 | 学生生成前缀、教师分布监督、散度与混合数据；对学生采样路径停止梯度 |

第 20 章还直接使用 S04 的 Llama 3 流程和 S22 的 DeepSeek-R1 蒸馏信息；第 21 章还直接使用 S06、S12、S34、S42 的数学与实验定义。这些条目已经在前表合并，不重复计数。

## 八、作者与机构官方实现

下列页面均未在现有章节中固定代码提交。它们用于实现定位或数学核对，不能据此声称本次工作完成了这些仓库中的大模型训练复现。

| 编号 | 官方实现 | 精确页面与版本状态 | 对应章节 | 用途 |
|---|---|---|---|---|
| S52 | xfactlab / ORPO | [作者仓库](https://github.com/xfactlab/orpo)，未固定提交 | 14 | 定位 ORPO 的实际监督 mask、概率聚合与模板设置；论文见 S15 |
| S53 | Princeton NLP / SimPO | [作者仓库](https://github.com/princeton-nlp/SimPO)，未固定提交 | 14 | 定位 SimPO 的长度归一化、尺度、间隔与训练配置；论文见 S16 |
| S54 | Search-R1 | [作者仓库](https://github.com/PeterGriffinJin/Search-R1)，未固定提交 | 18 | 工具交互和检索结果 mask 的实现入口；论文见 S38 |
| S55 | Microsoft / Agent Lightning | [官方仓库](https://github.com/microsoft/agent-lightning)，未固定提交 | 18 | 多轮代理训练与信用分配的实现入口；论文见 S39 |
| S56 | ServiceNow / PipelineRL | [官方仓库](https://github.com/ServiceNow/PipelineRL)，未固定提交 | 19 | 流水线采样与学习端的数据流入口；论文见 S43 |
| S57 | Google DeepMind / RLax | [V-trace 源码](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/vtrace.py)，main 分支可变页面 | 19 | 核对 V-trace 误差、下一步自举值、策略优势与停止梯度的区分 |
| S58 | Google DeepMind / OpenSpiel | [MCTS 源码](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py)，master 分支可变页面 | 研究记录：17 章 PUCT 核对 | 核对 SearchNode.puct_value 中的 prior、访问计数与平均回报；正文算法依据见 S33 |

## 九、阅读与复核路径

- 需要核查原书覆盖边界时，先读 [book-audit-notes.md](book-audit-notes.md) 与 S01；其中给出印刷页码与“已经讲授、仅提及、需要新增”的区别。
- 需要复核第 12—14 章时，结合 [rlhf-sources.md](rlhf-sources.md) 查看每篇论文所用小节、公式和条件。
- 需要复核第 15—17 章时，结合 [reasoning-sources.md](reasoning-sources.md) 查看基线偏差、KL 样本值与梯度、长度权重及搜索边界。
- 独立数学审阅和数值核对另见 [review-agentic.md](review-agentic.md) 与 [review-preference.md](review-preference.md)。它们属于本项目研究记录，不计入上述外部一手来源数量。

[返回补充教材目录](../README.md)
