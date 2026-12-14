# LLM-RL-Supplement：基于重要模型实际训练采用情况的覆盖复审

## 一、本报告的地位与结论

**本文件完整替代同路径上一版 coverage audit 的修订优先级与“必须补充”清单。** 上一版保留在 [7648a55 的历史版本](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/7648a555538a8f60c07734e14244b797d001ee46/LLM-RL-Supplement/review/coverage-and-literature-audit-2026-12-14.md)。本轮从该 main 提交开始，实际修改英文第 11—21 章及相关附录；中文保留历史版本，不宣称双语已经同步。

保留第 11—21 章结构和已有数学主干。原报告对优化器篇幅偏重、真实流程连接不足、开放回答评估不足的判断成立；它把若干研究论文提出的新机制直接提升为必修内容，采用证据不足。本次改用“重要模型实际采用或明确影响其训练配方”决定课程权重，再以数学必要性决定少量经典内容的保留。

核心变化：

1. 以实际配方讲清偏好学习、可验证和生成式反馈、任务课程、环境交互、异步采样及专家蒸馏。方法名称服务于这些问题。
2. 压缩 IPO/KTO/ORPO/SimPO、ReMax/REINFORCE++ 等缺少本轮重要模型采用依据的独立篇幅；把 RPT/Quiet-STaR/RLP 的详细分析移到选读附录 E。
3. 纠正对实际采用方法的过度降级：GSPO、CISPO、SAPO 有明确重要模型依据；多教师 on-policy distillation 已有跨厂商采用，应成为第 20 章主线之一。

## 二、基线、分工和证据规则

- **日期：** 2026-12-14，Australia/Sydney；只收执行时可取得的一手公开资料。
- **代码与文本基线：** main / 7648a555538a8f60c07734e14244b797d001ee46。原报告审查的更早正文基线为 32fb42656104a6d4f125723cf67e7af7c9f4bb3c。
- **独立研究：** 三路 subagents 分别调研 OpenAI/Anthropic/Google DeepMind/Meta、DeepSeek/Qwen、Kimi/MiniMax；先形成采用证据，再对照旧报告和正文。主 agent 决定课程层级、跨章边界，并负责第 20—21 章和附录。
- **详细证据：** [模型—阶段—方法—官方位置—披露边界清单](model-training-evidence-2026-12-14.md)。正文中的教学算例和独立推导，与模型报告的事实分开表述。
- **独立复审：** 第一轮编辑之后，另启不参与编辑的新 reviewer 检查五项用户标准；结果与修正闭环见本报告末尾。

| 分类 | 含义 | 课程处理 |
|---|---|---|
| A：跨重要模型反复采用的机制 | 多个重要模型/家族的公开训练依据；单厂商连续版本不能独自证明跨厂商共识 | 主线讲目标、数据、推导、算例、算法接口和局限 |
| B：有代表性的具体配方 | 少数重要模型实际采用，或报告明确说明其组件影响 | 短节或案例承载独特数学选择，避免与核心方法等篇幅 |
| C：本轮仅有研究采用证据 | 研究论文、局部实验、基于重要 base model 的实验；未找到进入所审重要模型实际配方的证据 | 选读、压缩或暂缓；不作“从未有人采用”的全称断言 |
| 经典必要基础 | 如 score function、基线、GAE、信赖域、重要性采样 | 按理解当前方法所需深度保留，不声称闭源模型使用了具体实现 |
| 未披露 | 官方仅说 RL、post-training 或沿用上代路线 | 记录边界，不推断 PPO/GRPO/SAPO 等归属 |

正式发表、引用数量和发布时间不足以单独确立 A/B。训练框架支持某算法、论文以某模型作实验、模型具有某种行为，也不足以证明官方训练采用了它。原报告的“新信息流值得研究”与本轮的“值得成为必修配方”是不同判断。

## 三、实际训练的主干

下表给出决定课程结构的证据摘要。完整版本定位与最新披露边界在证据清单；正文不重复列出整个模型目录。

| 模型线索 | 可确证的方法或机制 | 课程结论 |
|---|---|---|
| [InstructGPT](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html)、[Llama 2](https://arxiv.org/html/2307.09288v2) | SFT、比较奖励、KL/PPO；筛选后 SFT 与迭代数据；PPO-ptx 是具体保持能力的混合目标 | PPO/RLHF 属核心；保留 critic/GAE 与参考约束 |
| [Llama 3](https://arxiv.org/html/2407.21783v3)、[Qwen2.5](https://arxiv.org/abs/2412.15115) | DPO、筛选与新数据迭代；Llama 3 的 chosen NLL 和格式 mask；Qwen2.5 的 offline DPO/online GRPO | DPO 属核心，需讲真实配方怎样改变理想目标 |
| [Claude CAI](https://arxiv.org/abs/2212.08073)、[Claude constitution](https://www.anthropic.com/news/claudes-constitution) | 监督 critique/revision、AI 比较与后续 RL | AI 反馈属核心；少人工标签不等于没有人类规范设计 |
| [Deliberative alignment](https://openai.com/index/deliberative-alignment/)、[o3/o4-mini](https://openai.com/index/o3-o4-mini-system-card/) | 规则相关合成监督与 RL；推理及工具环境学习 | 代表性实际用法；未公开的 optimizer 保持未披露 |
| [Gemini 2.5](https://arxiv.org/html/2507.06261v1) | 多步/工具环境 RL；人类反馈奖励与 rubric Critic | 生成式反馈接口进入主线；不把某篇 GenRM 论文设为唯一必修代表 |
| [Gemma 3](https://arxiv.org/html/2503.19786v1) | 蒸馏、改进 BOND/WARM/WARP 路线、混合奖励 | B 类短案例；改进细节未完整公开，不展开三套独立算法 |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300)、[DeepSeek-R1](https://arxiv.org/html/2501.12948v2)、[Qwen3 初版](https://arxiv.org/html/2505.09388v1) | GRPO；冷启动、可验证奖励、任务选择与后续综合训练 | GRPO、RLVR 与训练依赖属核心；R1-Zero 不能等同完整 R1 |
| [GSPO](https://arxiv.org/abs/2507.18071)、[SAPO](https://arxiv.org/html/2511.20347v2) | 后续 Qwen3 的 GSPO；Qwen3-VL 的 SAPO | B 类重要实例；不能回填到初版 Qwen3 或全部后续 Qwen |
| [MiniMax-M1](https://arxiv.org/html/2506.13585v1)、[M4 Forge V2](https://www.minimax.io/blog/forge-v2) | CISPO；DAPO 部件；执行/生成式反馈；partial rollout 与 MOPD | CISPO 保留代表推导；跨代采用仍属于一个厂商谱系 |
| [Kimi K1.5](https://arxiv.org/html/2501.12599v1)、[K2](https://arxiv.org/html/2507.20534v1) | KL/mirror-descent 导出的局部回归目标；agent 数据、self-critic 与预算控制 | 不归成 PPO/GRPO；短框解释不同更新形式 |
| [Kimi K2.5](https://arxiv.org/html/2602.02276v1) | 冻结 worker、训练 orchestrator 的 PARL | B 类新方向；以信用分配与关键路径算例说明 |
| [DeepSeek-V4](https://arxiv.org/html/2606.19348v1)、[Kimi K3](https://arxiv.org/html/2607.24653v2)、[MiniMax M4](https://www.minimax.io/blog/forge-v2) | 领域专家 RL 后，经学生自身轨迹上的教师监督整合；full-vocabulary 与 sampled-token OPD 不同 | OPD 机制列 A，具体实现列 B；第 20 章实质推导 |
| [Codex](https://openai.com/index/o3-o4-mini-codex-system-card-addendum/)、Kimi、MiniMax 的训练披露 | 执行环境、可训练行动、工具观测、任务生成与系统采样 | agent RL 的环境与数据流属核心，不以框架名称代替机制 |

预训练与 SFT 的主流目标仍由实际报告中的似然训练、数据构造和监督阶段说明。Muon/MuonClip、注意力结构和低精度策略会影响可行性，但与 RL 目标处于不同层面；本轮不将其计为新的 RL 算法。

### 当前披露的时间边界

研究也检查了 GPT-6.3 Astra、Gemini 4、Gemma 4、Claude 2026 资料、DeepSeek-V4.1-Flash、Qwen3.5/3.6、Kimi K3.1 Pro 和 MiniMax M4 的可用官方入口。部分材料只披露广义 RL，部分最新 PDF 未能完整提取。证据清单保留这些限制。具体公式依据明确给出方法的版本；本轮不为更新模型猜测 optimizer。覆盖结论限于公开披露，并不声称还原闭源配方。

## 四、对旧报告建议的逐项复议

| 旧判断/建议 | 本轮结论 | 已执行处理 |
|---|---|---|
| 保留 11—21 的结构与数学 | 维持 | 延续动机、推导、网格算例、算法、问答与局限 |
| 优化器细节相对过多 | 维持，并实际减篇幅 | 14 删除近邻损失长推导；15—16 按基线、权重、更新粒度组织 |
| GenRM 必须补成模块 | 修改 | 必须解释生成式/rubric 反馈；以实际采用接口为据，不强制特定论文 |
| SDPO 是第 20 章必须补的关键方法 | 降级 | 未确立旗舰采用，暂不新增专节；优先补跨厂商实际 OPD/MOPD |
| RLVE 必须承担课程模块 | 修改 | 实讲课程、有效组概率和环境供给，以真实模型设计支撑；不强制 RLVE |
| PAV 必须讲过程进展方法 | 降级 | 保留优势/过程信号必要概念，不新增特定必修算法模块 |
| WebRL/RAGEN/SCoRe 必须新增 | 降级 | 用实际环境、任务和训练记录填补机制；内部修订与外部观测的区别仍说明 |
| CISPO/SAPO 保持选读即可 | 纠正 | 有重要模型采用依据，保留机制推导；不赋予行业默认地位 |
| 第 20 章以 RPT/RLP 为主干，再加 PretrainZero/TRIP | 纠正优先级 | 研究推导移附录 E，暂不扩算法清单 |
| 必须有完整公开训练案例 | 维持需求、替换案例 | 以 R1 的 checkpoint/数据依赖贯穿，不强制 Olmo 3；其他流程短比较 |
| 第 19 章需要现代系统数据流 | 维持 | partial rollout、评分、队列、更新、发布及其概率记录 |
| 第 21 章需要开放回答与奖励评估闭环 | 维持 | 偏好胜率、rubric、RM 静态/选样/训练三层、重复 agent 可靠性 |
| 中英文同步是本轮必须完成 | 调整范围 | 本轮先修英文，中文不改，入口明确不同步 |

经典内容同样受篇幅约束。TRPO/GAE/REINFORCE/IS 保留以解释当前估计器；V-trace 放折叠选读，并明确未证明所审旗舰采用它。RLOO 兼有基线教学必要性和 Command A 报告中 online on-policy CoPG 等价子情形的证据，不能列为毫无实际关联。

## 五、实际修改及章节边界

| 章节 | 本轮实质修改 | 边界 |
|---|---|---|
| 11 | 真实阶段比较，传统预训练与研究扩展区别，R1 案例入口 | 不提前复述后文算法 |
| 12 | CAI、deliberative alignment、生成式/rubric 反馈与数值例；Gemma 3 简例 | 负责反馈产生，17 负责使用与误差 |
| 13 | PPO 采用依据与未披露边界，保留 GAE/TRPO/PPO | 不推断当前闭源 optimizer |
| 14 | chosen NLL、格式 mask、迭代新数据；压缩 IPO/KTO/ORPO/SimPO | 部分变体公式删除，练习和算法围绕核心重写 |
| 15 | REINFORCE/RLOO/GRPO、采用与 KL 边界；ReMax/REINFORCE++ 选读 | 主讲基线和组估计 |
| 16 | 归一化、采样、更新粒度；GSPO/CISPO/SAPO 与 Kimi 目标 | 按机制分配篇幅 |
| 17 | 实际奖励、生成式验证、课程、三档网格难度与采样预算 | 过程监督/MCTS 不写成旗舰通用配方 |
| 18 | 环境构造、mask、上下文管理、PARL 梯度与时延例 | 不重复 16 的损失或 20 的蒸馏 |
| 19 | partial rollout、概率记录、队列偏差、系统图；V-trace 选读 | 系统控制与无偏修正分开 |
| 20 | R1 流程；接受分布、KD/GKD、multi-teacher OPD、局部梯度与教师选择 | RL预训练推导移 E；固定前缀匹配不冒充完整序列梯度 |
| 21 | 开放回答、judge、RM 三层、独立结果与重复可靠性 | 评测主讲放本章，固定预算和数据角色 |
| 附录/入口 | 核心/代表/选读分级；来源、术语、验证和 BOOK.md 同步 | 证据目录放 review，正文保持连续教材结构 |

新增内容包含实质机制：12 有评分到奖励接口，14 有 chosen-NLL 算例，17 有课程概率与预算算法，18 有 orchestrator 梯度与关键路径，19 有队列选择，20 有反向 KL 局部梯度、裁剪反例和真实流程，21 有胜率、rubric 聚合与重复可靠性计算。

## 六、复审标准与执行记录

独立复审回答五项：核心公开采用机制是否覆盖；是否仍有低影响力而篇幅偏大的算法；是否讲清原理与条件；篇幅/重复/边界是否合适；官方和原始来源是否支持判断。

**最终状态：** 英文 11 章、附录与连续版已完成修订。三路全新独立 reviewer 分别审查偏好与反馈、reasoning/agent/系统、流程/蒸馏/评估；发现的 5 项问题均已修正并由原 reviewer 复核关闭。修正涉及 DPO/NLL mask 的披露边界、partial rollout 的完整组条件、R1 蒸馏数据与初始化、K3/M4 OPD 分母区别和一处过时术语引用。没有新增必须扩成专节的算法缺口。

原有 33 项数值检查、新增 13 项算例核算、1,758 段公式语法检查、11 章 56 道练习的结构和引用检查均通过。英文连续版与重新构建结果一致。详细发现、关闭记录及检查边界见 [本轮复审记录](adoption-review-2026-12-14.md)，数值结果见 [验证记录](adoption-verification-2026-12-14.json)。

在已发布提交 `7a3d74b` 上又进行了定向收尾复核，修正研究内容迁移后的文献定位、算法地图标题及当前审阅入口。两路 reviewer 确认了局部修正，没有发现新的核心算法缺口或实质采用归属错误；课程取舍保持不变。具体记录和后续验证见 [收尾复核](adoption-followup-2026-12-14.md)。

### 验证边界

没有运行真实大模型训练，也没有独立复现厂商的模型性能、稳定性或系统加速宣传。数值核查验证教材有限算例，排版检查验证公式语法，独立 reviewer 检查推导和来源；三者不能互相替代。

旧英文检查程序要求中文公式编号全部保留在同一英文章节。本轮记录明确课程取舍：14 删减并重编号少量非核心变体公式，20 把研究推导迁至 E。检查程序记录这些变化，同时检查章节、练习、引用、链接、重复编号与数学语法；不通过恢复冗长算法目录满足过时的双语镜像要求。
