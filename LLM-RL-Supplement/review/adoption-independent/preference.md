# 偏好学习与反馈章节独立复审

## 结论与范围

**结论：本次抽查未发现 P0、P1 或 P2 问题。第 11—14 章符合以重要模型实际训练采用决定课程权重的要求，可以继续整合。** 下文保留一项 P3 表述建议，不要求新增算法或延长章节。

- 复审者：未参与本轮正文编辑的独立 reviewer。
- 基线：`main`，`7648a555538a8f60c07734e14244b797d001ee46`。
- 对象：该基线上的当前 working tree；主读英文第 11—14 章，抽查第 15—16 章的采用、目标和跨章边界；同时阅读 `coverage-and-literature-audit-2026-12-14.md` 与 `model-training-evidence-2026-12-14.md`。
- 时间口径：2026-12-14，Australia/Sydney，与本轮审计保持一致。
- 方法：阅读正文及 diff，独立打开厂商报告、正式论文和官方文章，重算新例子并核对推导。两份审计报告仅作为待核查的陈述，不充当采用证据。
- 边界：没有复现厂商训练或性能；没有逐条重新审计证据清单中所有 2026 年最新入口。第 15—16 章为定向抽查，不代替其主 reviewer 的完整复审。

## 按优先级的发现

### P3：把 DPO 与 chosen-NLL 的 mask 关系再明确一句

**位置：** `en/chapters/14-direct-preference-optimization.md`，§14.7，式（14.13）前后，复审时第 271—286 行。

正文准确指出 Llama 3 在 DPO 中遮罩格式/终止 token，并加入系数为 0.2 的 chosen-response NLL。[Llama 3 原报告 §4.1.4](https://arxiv.org/html/2407.21783v3#S4.SS1.SSS4) 分别介绍了这两项措施，但没有在该段给出两项完全相同的 token mask 和 reduction。式（14.13）为了教学，对 DPO 与 anchor 共用一个 $M$。正文已写明这是 illustrative objective，后面也讨论了 mask 与 reduction，因而这里不构成错误的复现声明。

**建议：** 在公式前后补一句：DPO 与 NLL 可以使用分别声明的 mask；本例令二者相同，仅为简化表示，并不主张这是 Llama 3 的完整实现。也可将 anchor 改写成 $-\alpha\ell_{M^{\mathrm{NLL}}}(y_w)$，保持两个 mask 独立。无须改变现有数值例、重做 DPO 推导或展开新的算法。

**理由：** 该节紧接真实配方，读者容易把公式里的共同 mask 当成官方披露。特别是 generated termination token，DPO 屏蔽它与 NLL 是否训练它是不同选择。一句限定足以避免混淆。

## 五项标准的判断

| 标准 | 判断 | 正文与证据依据 |
|---|---|---|
| 重要模型核心 post-training 是否覆盖 | 通过，限本复审范围 | 11.6 交代 SFT、RM、DPO、在线 RL 和 selected-data SFT 的组合；12.7 介绍 CAI、deliberative alignment、rubric/generative feedback；13.8 给 PPO 的 InstructGPT/Llama 2 采用背景；14.7 解释 Llama 3 的实际修改与数据迭代。15 的 Qwen2.5 例子进一步说明 DPO 与 GRPO 能出现在同一流程。 |
| 低影响算法是否仍占过多篇幅 | 通过 | 14.5 的 IPO 被限定为有限 margin 的理论对照；14.6 的 KTO/ORPO/SimPO 只保留信息与 score 差别。二节合计约 496 个空白分词单位。15 的 ReMax/REINFORCE++ 已明确选读。13 的 GAE/TRPO 服务于 PPO 推导，未被包装成所有模型的实际求解器。 |
| 新内容是否解释原理、条件与局限 | 通过 | 12.13 给评审输出的边缘化概率；12.14 给 execution/judge 混合及范围保护；14.13 给绝对 chosen 拟合与相对 margin 的差别；14.14 区分采样分布的导数与冻结样本的拟合导数。mask、support、comparison graph、参数共享和未披露细节都有条件说明。 |
| 篇幅、重复和章节边界是否合适 | 通过 | 第 14 章从 651 行降至 459 行；按统一空白分词计，从 4437 降至 3919。第 12 章增加的是反馈接口，第 13 章保留局部更新，第 14 章说明直接偏好拟合，第 15—16 章处理基线、归一化和更新几何。11.6 的流程表没有提前复述推导。14.7/14.8 的两个教学 loop 有相邻内容，但分别服务于阶段组合和在线目标导数，现有重复不影响阅读。 |
| 官方、原始或正式来源是否支持判断 | 通过，保留披露边界 | 下表列出本 reviewer 实际打开的关键来源与定位。采用事实与教学公式分开，不能从 o1/Llama 4 的“RL”披露推断 PPO/GRPO；Gemma 的改进方法不能据此当成完整复现配方。 |

以上字数是同一脚本对 Markdown 使用 `\S+` 的机械计数，含公式、表格与参考文献，只用于相对篇幅核对。

## 独立采用来源抽查

| 待核查陈述 | 独立阅读的一手来源与定位 | 结果与边界 |
|---|---|---|
| Llama 3 的 DPO、chosen NLL、格式 mask 与六轮新数据 | [Llama 3 report v3](https://arxiv.org/html/2407.21783v3)，§4.1.3—4.1.6、§4.2.2 | 明确披露 DPO 遮罩 header/termination；chosen NLL 系数 0.2；六轮收集新偏好及 SFT 数据；RM 选择 SFT 候选。支持 11.6、14.7；mask 关系见 P3。 |
| Llama 2 结合 rejection-sampling SFT 与 PPO | [Llama 2 report v2](https://arxiv.org/html/2307.09288v2)，§3.2.3，RLHF-V4 附近及 Rejection Sampling 段 | 后期在筛选所得 checkpoint 上执行 PPO，之后重新采样。13.8 的阶段描述正确，没有把整个配方简称为 PPO。 |
| Claude 实际使用 CAI，原始 CAI 保留人类 helpfulness 数据 | [CAI v1](https://arxiv.org/html/2212.08073v1)，§1.2、§4.2；[Claude’s constitution](https://www.anthropic.com/news/claudes-constitution)，开头及 “What is Constitutional AI?” | 原文区分 critique/revision SFT 与 AI 比较训练偏好模型后的 RL；§4.2 确认 helpfulness 人类比较。官方文章明确连接 Claude。12.7 没有把无人工 harmlessness 标签扩大成无任何人工参与。 |
| Deliberative alignment 用合成 SFT 与 specification-aware RM 指导 RL | [OpenAI 官方方法说明](https://openai.com/index/deliberative-alignment/)，Method 与 Figure 3 | 明确连接 o-series，说明先生成含规范推理的监督样本，再用可见规范的 RM 给予 RL 奖励。正文只讲机制，未指定未公开 optimizer。 |
| Gemini 2.5 的生成式奖励与 rubric Critic | [Gemini 2.5 v1](https://arxiv.org/html/2507.06261v1)，§2.4—2.5、§5.3 | 来源明确列 verifiable/model-based generative rewards；RL*F 使用 human-preference DRM 与 prompted rubric Critic。支持反馈接口；不支持某一具体标量混合公式、价值 critic 或 PPO/GRPO 归属。正文保留了这些边界。 |
| Gemma 3 受 BOND/WARM/WARP 影响 | [Gemma 3 v1](https://arxiv.org/html/2503.19786v1)，§3；[WARM 正式论文](https://proceedings.mlr.press/v235/rame24a.html)；[WARP 原论文](https://arxiv.org/abs/2406.16768) | Gemma 明确写改进版本的三种方法及 human/code/math 反馈。WARM 平均 RM 权重，WARP 平均策略权重；都不能等同 verdict 平均。12.7 保留短案例并声明修改未全公开，权重合适。 |
| Llama 4 的 SFT → online RL → DPO | [Meta 官方文章](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)，Post-training our new models | 支持阶段顺序和数据难度筛选；没有给出可归类为 PPO/GRPO 的更新公式。11.6、14.9 维持未披露边界。 |
| o1 的 reasoning RL 未识别 optimizer | [OpenAI o1 官方说明](https://openai.com/index/learning-to-reason-with-llms/)，开头及 Chain of Thought | 介绍大规模 reasoning RL，但不能据此还原 optimizer。13.8 的提醒正确。 |
| Qwen2.5 将 DPO 与在线 GRPO 组合 | [Qwen2.5 v1](https://arxiv.org/html/2412.15115v1)，§4.2—4.3 | 明确区分 offline DPO 和 online GRPO，含 RM、每题八个响应与按评分方差处理 query。审计与 15.1 的采用陈述成立。 |
| RLOO 与 Command A 的实际训练关系 | [Command A report](https://arxiv.org/pdf/2504.00698)，§3.2.2.2，印刷页 7 | 报告明确主要使用 offline 和 online on-policy CoPG，并把纯 on-policy 情形描述为 RLOO 等价。15.1 没有把全部 Command A 训练重命名成 RLOO，表述适当。 |
| DeepSeek-V3.2 的组中心化和 IS-KL | [DeepSeek-V3.2 v1](https://arxiv.org/html/2512.02556v1)，§3.1、式（7） | 明确 $R_i-\operatorname{mean}(R)$，以及 current/old 比率乘 K3 表达式。15.5.2 正确区分固定前缀的 action 分布修正与 prefix 分布，16.3 未把它等同整套 Dr. GRPO。 |
| Kimi 的局部 KL 改进关系与回归 surrogate | [Kimi k1.5 v1](https://arxiv.org/html/2501.12599v1)，§2.3.2；[Kimi K2 v1](https://arxiv.org/html/2507.20534v1)，§3.2.3 | 支持 moving reference、响应概率 log-ratio、平方误差和 K2 的组均值 reward target。16 的短框把精确 log-partition 与实际 mean approximation 分开，没有归成 PPO/GRPO。 |

## 数学复核记录

### 1. DPO 重参数化、梯度与 chosen anchor

独立对照 [DPO v3 §4 与 Appendix A.1—A.2](https://arxiv.org/html/2305.18290v3)，并直接微分 $-\log\sigma(\beta h)$。正文式（14.2）—（14.7）的正负号正确。v3 Appendix A.4 确有与 §4 目标不一致的符号，正文采用直接微分而不照抄附录是正确处理。

以参考 $(0.5,0.25,0.25)$、当前分布 $(0.6,0.25,0.15)$ 与 $(0.4,0.5,0.1)$、比较 $A\succ C$ 重算，两者均有 $h=\log2$、DPO loss $0.4054651081$。$\alpha=0.2$ 的 chosen anchor 分别是 $0.1021651248$、$0.1832581464$，合计 loss 分别是 $0.5076302329$、$0.5887232545$。正文没有把两个固定分布的比较扩大成共享参数梯度步的逐样本单调保证。

删除 generated EOS 的 log probability 后，剩余 token 项通常只是评分函数，不能作为同一个完整响应事件的 log probability 原样代入（14.2）。14.7 与练习 14.4 的概率解释正确。

### 2. 生成式 judge 的接口

式（12.13）是对潜在 assessment $c$ 使用全概率公式，前提是 $q_\psi(c\mid x,y,e,u)$ 为已定义的概率分布。它衡量 evaluator 输出 yes 的概率，不自动等于真实正确概率。对 conditional yes probability 求样本平均，或对 sampled verdict 求平均，均为该量的 Monte Carlo 估计；正文正确保留系统误差无法靠重复采样消除的限制。

式（12.14）的三个数值独立重算为 $1.20,1.15,0.225$。由于 $p_\psi\in[0,1]$，失败响应最多得 $0.25$，成功响应至少得 $1$。因此本例的解释分数不能逆转 execution success 的排序；正文没有将这个人工权重设计归为 Gemini 配方。

### 3. 在线采样的导数

独立对照 [OAIF v2 §3](https://arxiv.org/html/2402.04792v2)，该文明确停止采样与 annotation 梯度。正文式（14.14）另行推导 full derivative，条件写明候选独立、comparator 分布固定，是正确区分。

另作有限三响应数值检查：采用 $\pi=(0.6,0.25,0.15)$、同上 reference、$\beta=0.7$、固定次序 $A\succ B\succ C$，枚举两个独立候选，比较相同候选时 loss 为常数 $\log2$。softmax logits 上的 fit-only 梯度为 $(-0.14631782,0.07670260,0.06961522)$；sampling 项为 $(0.02605132,0.00383613,-0.02988745)$。两者之和与中心有限差分的最大误差约 $1.2\times10^{-10}$。这支持正文所强调的梯度差别。

### 4. 其余抽查

- §14.5 的 IPO 有限 margin 与 [IPO 原论文 §5、Proposition 3](https://arxiv.org/html/2310.12036v2) 一致；同一 $\mu$ 独立抽样、反向互补偏好与 support 限制没有丢失。
- §12.4—12.6 的有限 support KL 最优解、链式法则、参数依赖 sampled reward 的消项成立；这些属于保留的经典主干。
- §13 的 GAE 误差与 PPO local surrogate 讨论没有把 clipping 当作 true-return 下界或硬 trust region；旧 KL reward 冻结后的局部性质写清楚。
- §15.5.2 对 K3 数值估计与梯度估计的区分成立；V3.2 的 ratio 修正只支持声明过的固定 prefix 条件。
- §16 的 Kimi box 中 $\log((e+1)/2)\approx0.6201145$，不同于均值 $0.5$；从 KL 最优关系到 mean-centered 回归明确是一项近似。

## 对两份审计报告的判断

这两份报告在本复审覆盖的模型与章节上，与实际正文及抽查原文一致。A/B/C/未披露的区分有实际作用：Gemma 的三方法没有因早期研究论文形态被误降为纯研究，IPO 等也没有因有正式论文就获得与 DPO 相同的课程权重。Command A 的 on-policy 等价子情形被准确限定。报告没有要求为每个厂商建立新的算法专章。

本次没有发现必须再补入的偏好优化主线算法。现有教材已把反馈来源、样本分布、目标函数和 optimizer 分开，后续修订宜保持这一结构。

## 修正闭环

**P3 已关闭。** 独立 reviewer 仅复核了 §14.7 式（14.13）后的新增说明：DPO 与 NLL 的 mask 可以分别声明；公式共用 mask 仅为教学简化；Llama 3 报告未确立两项使用完全相同的 mask 与 reduction。补充准确回应本报告唯一建议，并保留原算例及概率解释。本轮复审没有未关闭发现。
