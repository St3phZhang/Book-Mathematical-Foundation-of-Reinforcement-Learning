# 独立复审：训练流程、蒸馏与评估

## 复审范围与结论

本复审由未参与本轮正文编辑的独立 reviewer 完成。基线为 `7648a555538a8f60c07734e14244b797d001ee46`，检查对象为工作区中的英文第 20、21 章、附录 A—E、新 coverage audit 和 model-training-evidence。日期为 2026-12-14（Australia/Sydney）。本文件记录初次复审时发现的问题；作者后续修正应在整合记录中单独闭环。

**结论：本范围内的课程选择、主要数学推导和新增评估内容基本成立；提交前应修正两项事实/公式归属问题，并清理一处失效交叉引用。** 没有发现需要新增算法专节或重新扩大论文清单的缺口。

## 需要修正的问题

### P2-1：R1 蒸馏行没有准确交代数据来源和学生初始化

位置：`en/chapters/20-pretraining-distillation.md`，20.6 的阶段表，复审时第 319 行。

当前写法为 “Selected R1-generated responses and smaller base models”。它会让读者把该行理解为最终 R1 checkpoint 重新生成全部蒸馏数据，且全部学生都从未后训练的 base checkpoint 开始。这两点均不符合该章所引用版本的具体披露。

[DeepSeek-R1 v2](https://arxiv.org/html/2501.12948v2) 的 B.4.3 明确复用 B.3.3 的约 800k 监督数据。B.3.3 将其分为约 600k 推理样本和约 200k 非推理样本：前者来自第一阶段 RL checkpoint 的筛选，后者包含 DeepSeek-V3 SFT 数据复用及 V3 生成。B.4.3 的 Table 6 还明确列出 `Llama-3.3-70B-Instruct`，因此 “smaller base models” 不能作为所有学生初始化的概括。

建议只做局部精确化：写明蒸馏复用上述混合监督数据，并将初始化改称指定的 Qwen/Llama checkpoints，注明 70B 学生从 Instruct checkpoint 开始。无需把六个学生的全部超参数放入正文。20.6 第三行所写“用 RL checkpoint 收集数据、再从 DeepSeek-V3-Base 做第二次 SFT”正确；B.4.2 对此提供直接支持，应保留。

该问题直接影响本节要教的“数据生产者与接受更新的 checkpoint 可以不同”，应在发布前修正。

### P2-2：证据表把 K3 与 M4 的 OPD 分母写成了同一份实际配方

位置：`review/model-training-evidence-2026-12-14.md`，`Exact objective interfaces for chapter authors / MOPD`，复审时第 141—145 行。

该段同时引用 K3 Eq. 15 与 Forge V2，却统一写成 `log π_teacher − log π_roll`，并统一断言行为概率在更新中冻结。两份原文的披露精度不同：

| 原始来源 | 原文明确给出的接口 | 证据边界 |
|---|---|---|
| [Kimi K3 v2，4.1.3，Eq. 15](https://arxiv.org/html/2607.24653v2) | `sg[log π_teacher^(d,e) − log π_θ]`，对称裁剪；学生分布带 effort 条件 | 原文使用学生 `π_θ` 符号；仅凭此式不能断言它等于跨迭代 partial rollout 中每个 token 的已记录行为概率，也不能擅自指定 scorer 的计算时点 |
| [Forge V2，MOPD Consolidation](https://www.minimax.io/blog/forge-v2) | 教师与 `π_roll` 的 log-probability 差，可使用不对称上下限；明确替换 CISPO 的 advantage | M4 的行为概率分母及 CISPO 接口有直接披露 |

建议分别保留两条原文接口，或将统一式明确标为理想化教学模板，并对 K3 的概率记录/评分时点保留未披露边界。停止梯度说明的是微分路径，不能单独确定异步系统中该概率属于哪个 checkpoint。

正文 20.23—20.26 已写成独立的固定前缀推导，并明确要求 sampling snapshot、无裁剪等条件；本问题集中在证据表的“exact”归属，不要求撤回正文的数学分析。

### P3-1：术语表仍指向已从第 18 章移除的 SAPO 内容

位置：`en/appendices/notation-and-glossary.md`，A.4，复审时第 119 行。

该句仍把 “Single-Rollout Autoregressive Policy Optimization” 定位到 Chapter 18。当前第 18 章已没有 SAPO、Search Agent Policy Optimization 或 Single-Rollout 的对应内容。删除失效章节归属，或将该术语说明缩至第 16 章实际使用的 Soft Adaptive Policy Optimization 即可。没有必要为保持旧术语表而恢复研究方法目录。

## 已独立核验通过的关键内容

### 第 20 章的推导与生产配方边界

| 项目 | 独立核验结果 |
|---|---|
| 20.23 局部反向 KL | 固定前缀、冻结教师且支持满足条件时，额外的 `+1` 项由概率归一化消去。式子正确 |
| 20.24 detached coefficient | 在采样 snapshot 处，按学生分布抽样并进行无裁剪更新，其期望等于局部 KL 的负梯度；不能直接延伸到多轮陈旧数据更新 |
| 20.25 数值例 | 两个系数为 `0.4700036292`、`−0.9162907319`；binary-logit 上升方向为 `0.3465735903` |
| 20.4 的裁剪练习 | 裁剪到 `[-0.5,0.5]` 后为 `0.2425009073`，确实改变梯度 |
| 20.26 教师路由 | 按任务领域及 effort 指派教师，与在同一前缀上平均多个反向 KL 是不同目标。后者的自由分布最优解是归一化几何组合，正文表述正确 |
| 完整序列梯度边界 | 20.4.3、20.24 后的说明、20.26 及练习 20.5 均明确固定前缀/状态访问分布处理，没有冒充完整 sequence-KL 梯度 |
| 20.27 混合目标 | 明确标为教学目标，并区分采样动作奖励与数据目标的似然项；没有伪称完整生产目标 |
| 20.28 流程算例 | 平均奖励为 `14/15`，两个 softmax-logit 分量为 `±2/45`。计算正确；可加一句“with respect to the two softmax logits”使参数化更加明确 |

我使用独立 Python 标量计算核对了上述数值，并在 binary logit 为 `−1.2, 0, 0.7` 三处比较局部 KL 的中心差分与解析 score-function 更新，最大绝对误差约 `8.8e−11`。这些检查仅核对教材数学，不验证生产实现。

[GKD 原文 3.1](https://arxiv.org/html/2306.13649v3) 明确不对学生采样过程反向传播，支持正文对“on-policy 数据来源”与“完整导数”的区分。当前正文对这一边界的解释比只写“最小化学生轨迹上的 KL”更完整，应保留。

三家模型的实现区别也有原始资料支持。DeepSeek-V4 的 5.1.2、5.2.2 明确采用 full-vocabulary reverse KL；K3 的 4.1.3 给出 sampled-token 的 clipped log-ratio；Forge V2 的 MOPD 小节明确用学生采样 token 的教师评分替换 CISPO 系数。V4 的 5.1 还明确说 OPD 替代 V3.2 的 mixed-RL 整合阶段。正文没有把“替代最终整合阶段”扩大为“取消专家 RL”。

### 第 21 章的评估解释

| 项目 | 独立核验结果 |
|---|---|
| 平局计半的胜率 | `(55 + 20/2)/100 = 0.65` 正确；正文把它限定为给定 rubric 和 tie convention 下的偏好分数 |
| 多裁判与不确定性 | 保留 prompt 为 cluster，要求声明裁判聚合方式，避免把同一 prompt 的多个判断当成独立任务 |
| RM 三层评估 | 静态反馈预测、固定候选选择、策略优化后的独立结果被分开；固定起点、生成预算和选择规则有明确说明 |
| all-k 与 pass@k | iid 条件下 `p^k` 和 `1−(1−p)^k` 正确；`p=0.8,k=5` 得到 `0.32768` 和 `0.99968` |
| 异质任务与相关尝试 | 说明逐任务计算再平均，并指出共享缓存、适应性重试和变化服务会破坏简单 iid 模型 |
| 评测/训练边界 | validation 用于选择、final test 用于冻结后的评估；训练 partial rollout 与评估时真终止分开处理 |

[RewardBench 2 的 ICLR 原文入口](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html) 确实研究静态准确率与 best-of-N、PPO 下游表现的关系。正文将三层表标为可测试的评估方案，没有声称静态指标能保证优化表现。

[MT-Bench/Chatbot Arena 原始论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) 支持位置、冗长与 self-enhancement 偏差的陈述。两份 Anthropic 官方研究也支持奖励利用/测量完整性案例；正文正确限制了从研究干预到全部发布模型的外推：[2025 研究](https://www.anthropic.com/research/emergent-misalignment-reward-hacking)、[2026 研究](https://alignment.anthropic.com/2026/reward-seeker/)。

## 五项标准与篇幅判断

| 用户标准 | 本范围内的判断 |
|---|---|
| 实际采用的核心机制 | 通过。接受分布、filtered SFT、教师数据蒸馏、学生前缀监督、专家整合和完整流程依赖已覆盖；MOPD 的跨厂商机制有依据 |
| 低影响内容占比 | 通过。RPT/Quiet-STaR/RLP 的详细分析已退出主线；正文只保留必要入口。STaR/ReST 主要承担接受分布与 EM 权重的教学任务，没有扩成研究路线目录 |
| 原理、适用条件和局限 | 通过，需完成两项来源精确化。局部梯度、裁剪偏差、教师能力、state visitation、成本及独立评估均有实质说明 |
| 篇幅、重复与章节边界 | 基本通过。第 20 章负责训练操作之间的关系，第 21 章负责评价结论；系统 staleness/mask 仅作为蒸馏实现接口回指，未另起系统章节。术语表有一处残留引用需清理 |
| 官方原始来源 | 基本通过。重点模型/评估来源可访问并直接支持关键陈述；证据表仍需区分 K3 与 M4 原文符号及披露边界 |

按空白分词计，第 20 章从基线约 4,171 词变为 4,624 词；其中 20.2 接受分布约 439 词、20.3 STaR/ReST/EM 约 592 词、20.4 蒸馏约 1,215 词。附录 E 约 1,431 词，标题、开篇、README 和算法地图均明确其选读地位。因正文增加了真实流程和多教师蒸馏，当前篇幅变化与课程重心一致，不能仅依据总字数增加判为删减失败。

我另读了附录 E 对应的三份原文：[RPT v1，3.3](https://arxiv.org/html/2506.08007v1)、[Quiet-STaR v2，4.4.3](https://arxiv.org/html/2403.09629v2)、[RLP v2，2.4 与 Algorithm 1](https://arxiv.org/html/2510.01265v2)。初始化、预测损失和停止梯度的关键限定与原文相符。将这些工作定为研究选读，不等于声称它们从未被任何模型采用；audit 与正文目前保留了这一限定。

附录 B 将 MOPD 的机制列为核心、将 full-vocabulary 与 sampled-token 实现分开，符合证据。仅因三份报告都使用 OPD 名称，不能认定它们采用同一个 exact gradient；本报告的 P2-2 正是为保持这一区分。

## 复审边界

本轮没有修改正文、没有 commit/push，也没有复现任何大模型训练或厂商性能宣称。独立数值检查覆盖本报告列出的局部推导与新增评估算例；原有 33 项数值检查和完整文档构建由整合阶段负责。以上结论不把 audit 自身的分类当成独立证据，也不据未披露信息推断优化器。

## 修正闭环复核

2026-12-14（Australia/Sydney），按作者请求仅重读上述三项对应的最新工作区位置，未扩大复审范围。

| 问题 | 已核实的修改 | 状态 |
|---|---|---|
| P2-1：R1 蒸馏数据与初始化 | 20.6 已明确复用约 800k 推理/非推理混合监督数据，区分第一阶段 RL 与 DeepSeek-V3 数据来源，并点明 70B 学生从 `Llama-3.3-70B-Instruct` 初始化；参考文献 8 同时列出 Nature 正式发表入口与用于附录细节核对的 arXiv v2 | 关闭 |
| P2-2：K3/M4 OPD 分母混同 | 证据表已分别保留 K3 的停止梯度内 `π_θ`、对称阈值，以及 M4 的 `π_roll`、可不对称阈值与 CISPO 接口；明确 K3 的 scorer 时点不能从披露中推定 | 关闭 |
| P3-1：SAPO 失效章节指向 | A.4 已仅将本版 SAPO 定位到第 16 章 Soft Adaptive Policy Optimization，删除第 18 章的失效归属 | 关闭 |

三项均已关闭。本复审范围内没有剩余的必须修正项；原报告中的初次发现保留作为审阅历史。本次只追加本复审记录，没有修改正文、commit 或 push。
