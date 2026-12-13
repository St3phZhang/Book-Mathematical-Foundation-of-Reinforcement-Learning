# LLM-RL-Supplement 内容覆盖与文献充分性审查

## 一、全书判断

**建议保留第 11—21 章的整体结构，完成一轮有重点的内容补强与中英文同步。现有教材已经建立可靠的数学主干，尚需补齐若干重要研究分支及其教学联系，才能充分兑现“现代大模型从预训练到后训练全链路”的目标。当前没有必要新增必修章节。**

这份判断同时适用于两种语言，但英文版在若干推导、原始文献及评估限制上更完整，不能把两版视为内容完全相同。这里的“覆盖充分”指读者能够解释目标、数据来源、估计器、条件与局限，并能把它们用于分析新方法；引用某篇论文、列出方法名称或写出一条目标函数，都不能单独证明已充分讲授。

### 1.1 已经达到的水平

1. **基础算法链条完整。** 第 11—16 章建立了 token 决策过程、最大似然与策略梯度的区别、偏好奖励、KL 正则、GAE/TRPO/PPO、DPO、RLOO/GRPO及长回答的权重与裁剪问题。正文包含推导、可计算例子和适用条件，多处还主动区分总体恒等式、有限样本估计与工程近似。应保留这些内容，而非为了“更新”重新罗列优化器。
2. **推理与智能体的关键数学接口已经存在。** 第 17 章实质讨论验证器误差、ORM/PRM、后续成功率标签、potential shaping、稀疏奖励与搜索；第 18 章讲清外部环境转移、可见历史、工具返回 mask、跨轮回报；第 19 章讲清行为策略、支持集、轨迹重要性采样、V-trace和异步滞后。将这些项目列为“全书缺失”会误判当前版本。
3. **预训练与蒸馏没有被遗漏。** 第 11 章已有全链路定位，第 20 章已经推导筛选分布、ReST/EM、蒸馏、GKD、RPT与RLP。尤其对共享参数、停止梯度和共同基准抵消的处理较审慎。新增文献应延伸这一主线。
4. **已有边界说明普遍比简单的性能结论可靠。** 教材没有把 PPO 裁剪当作严格信赖域，没有把 GSPO 的几何平均比率当作精确轨迹重要性比率，也没有宣称 RLVR 必然创造新能力或 RLP 已能替代所有最大似然预训练。此次检索未发现足以推翻上述数学主干的新证据。

以上是对固定版本正文的审查判断；逐章证据、章节位置和修改建议见第四部分。

### 1.2 必须优先补强的内容

| 优先事项 | 当前缺口 | 建议落点 | 为什么值得进入教材 |
|---|---|---|---|
| 完成中英文实质同步 | 英文已有的经典来源、部分推导、数据选择偏差及算法边界未全部回填中文 | 涉及 12—21，详见第五部分 | 同一章的两种语言应给读者相同的知识与证据基础 |
| 加入一份贯穿全流程的公开训练案例 | 第 11 章有阶段表，第 20 章有抽象闭环，但缺少把各章连接到真实数据、阶段依赖与消融结果的完整案例 | 11.6 给流程定位；20.7 主讲；19、21 交叉引用 | 能解释 SFT、DPO、RLVR为何可以接续、每阶段数据如何生成、如何辨别增益来源 |
| 补生成式验证器与验证计算 | 第 12 章主要围绕标量奖励和 AI 比较，第 17 章没有实质展开“验证器也进行生成与推理” | 12 主讲反馈模型，17 讲使用接口，21 讲评测 | 代表作 GenRM 已给出区别于判别式打分的训练与推理机制；应学会辨别生成能力与验证可靠性 [GenRM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/214308a2d5e3f83ef9ad2739e1cbc46d-Abstract-Conference.html) |
| 补丰富反馈与在线自蒸馏 | 已有 GKD 与 PRM，缺少把错误信息、执行反馈或同题成功轨迹转成条件化自教师分布的接口 | 17 简介反馈类型；20.4 主讲；18 链接交互场景 | SDPO 提供了可讲授的新信息流：同一模型接收事后反馈，重新评价原轨迹并提供逐 token 监督；这与单一终局分数有实质区别 [SDPO](https://proceedings.mlr.press/v306/hubotter26a.html) |
| 把探索与环境课程讲到可操作层面 | 17.6.3 只有原则，18 的案例偏重固定任务上的更新公式 | 17.6 主讲课程；18 讲交互失败及环境分布 | 更换优化器无法自动为全失败组创造成功信号；RLVE、WebRL/RAGEN可支持机制与失败分析 [RLVE](https://proceedings.mlr.press/v306/zeng26j.html) |
| 补开放回答与奖励模型评测闭环 | 第 21 章数值核验和可验证成功率充分，开放回答的偏好、judge与下游奖励效用缺少相应流程 | 21.7 后新增一节 | RLHF/DPO在本书占有显著篇幅，结尾必须说明怎样评价这些方法；静态奖励准确率、候选选择质量与训练后效果应分开检验 [RewardBench 2](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html) |

另外三项应在相应章节完成短补充：第 17 章把“过程正确性”与“使后续成功率增加的进展”连接起来；第 18 章增加内部多轮自纠错与外部工具交互的对照；第 19 章增加一张现代训练系统的数据流图。这些内容可以利用现有数学基础，不需要再铺一套独立理论。

### 1.3 篇幅与章节边界

现有分配的主要问题是**优化器细节与反馈、数据、评估机制之间的相对失衡**。第 14 章逐一展开 IPO/KTO/ORPO/SimPO，第 16 章逐一展开 Dr. GRPO/DAPO/GSPO/CISPO/SAPO；这些分析本身有价值，但学生在阅读大量局部损失变化之后，仍缺少完整训练案例、环境课程和开放回答评测。

建议保留第 14 章 DPO 主推导，以 IPO 展示不同偏好假设，其余变体收成比较表和选读；第 16 章保留长度/难度权重、组过滤和裁剪粒度三条主线，以少数方法承载，较新的平滑门控细节放入选读。腾出的教学注意力应给第 17、20、21 章。这里提出的是内容取舍，无需机械删减已有有用推导。

**暂不新增第 22 章。** 新内容都能进入现有的“反馈—优化—交互—系统—训练链路—评估”结构。若将来第 20 章扩展得过长，可把“自训练与蒸馏”和“RL进入预训练”分成两章；当前宜先把完整案例与反馈接口补齐，再依据实际篇幅决定。

## 二、审查基线与方法

- **检索截止：2026-12-14，Australia/Sydney。** 仅纳入本次执行时已经公开、可取得的一手资料。日期用于说明检索边界，不表示当天结束前所有新上传资料都已收录。
- **工作仓库基线：** [`main` / `32fb42656104a6d4f125723cf67e7af7c9f4bb3c`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/32fb42656104a6d4f125723cf67e7af7c9f4bb3c)，提交说明为 `English edition round 3: close independent reviews and finalize the source audit`。审查对象为 `cn/chapters/` 与 `en/chapters/` 的 22 个章节文件，另核对目录和相关附录。后文文件链接固定到这一提交，不随 `main` 变化。
- **原书：** [原仓库](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)，对照概览、第 9 章策略梯度和第 10 章 Actor-Critic 的知识组织。原书的教学重点是先明确问题和目标，再推导梯度/估计器，用小型算例连接算法；补充教材的深度要求据此确定。没有要求重新讲授原书已有的全部 MDP、TD或策略梯度基础。
- **独立研究先于对照。** 三路 subagents 先分别建立基础与偏好学习、推理RL、智能体/系统/评估的领域基线，再读取分配章节；主 agent 独立检查训练全链路与预训练/蒸馏，并负责全书边界。旧审阅记录未作为最初缺口清单。
- **分工：** 基础方向逐章读取中英文 11—14；推理方向读取 15—17；智能体/系统方向读取 18、19、21；主 agent 读取 20、原书代表章节及跨章接口。主要缺口经过跨方向质疑和正文复核，尤其检查“是否其实已在另一语言、另一章或附录中讲过”。
- **证据要求：** 优先正式会议论文、原始论文和作者技术报告。综述及检索结果用于发现线索；不以博客摘要或二次解读支撑算法结论。版本差异保留为版本问题。没有复现真实大模型训练，故不将论文的实验排名升级为跨任务的普遍结论。

### 2.1 缺口分类

| 标记 | 含义 | 判断方式 |
|---|---|---|
| 缺关键文献 | 对教学目标重要的原始工作没有进入相应章节或全书 | 同时说明缺的是历史源头、代表机制还是实证依据；仅缺一个名字不自动构成必须修改 |
| 引用但讲解不足 | 文献已有，但正文未讲清该章需要的关键贡献、条件或局限 | 明确指出已有内容与仍缺的知识，不要求复述整篇论文 |
| 论述缺可靠依据 | 有经验性或历史性判断，来源不足、版本错误或来源无法支持该强度 | 纯数学推导可由正文证明支撑；不能把“没有引文”一概视为问题 |
| 双语不同步 | 一种语言已解决，另一种语言仍缺正文或证据 | 指明语言；不升级成“全书都没有” |

**必须补充**指兑现当前教材目标所需的内容或证据修复；**可选拓展**指可以改善深度、但暂时省略也不破坏主线的内容。研究重要性与新近程度分开评估：经典工作可能必须保留，最新工作也可能只适合一段有条件的介绍。正式发表提高可追溯性，并不等同于其所有经验结论已经成为共识。

## 三、独立研究脉络与时效性判断

### 3.1 从问题出发的覆盖矩阵

| 研究问题 | 应掌握的主干 | 当前章节及状态 | 修订重点 |
|---|---|---|---|
| 为什么语言建模需要序列决策目标？ | MLE/SFT、模型采样、终止、序列奖励、分布移位 | 11：充分 | 加强真实训练流程的连接，不扩成 Transformer 教科书 |
| 无法直接写出任务奖励时怎么办？ | 人类比较、BT模型、奖励学习、KL控制、AI反馈 | 12—13：基础充分 | 补早期RLHF源头与生成式验证机制；同步中文证据 |
| 如何稳定更新大策略？ | GAE、信赖域、裁剪、基线、有限样本及函数近似 | 13、15—16：充分且细致 | 保留假设，控制算法变体篇幅 |
| 离线比较能否直接优化策略？ | DPO重参数化、数据覆盖、噪声、在线/离线区别 | 14：充分 | 增加受控比较证据，避免把优化器效果与数据条件混在一起 |
| 验证正确性怎样变成学习信号？ | outcome/process、验证误差、可达性、shaping | 17：基础充分 | 补进展信号、生成式验证与丰富反馈入口 |
| 没有成功样本时如何继续学习？ | 探索、任务难度、课程、环境生成、反馈信息 | 15—17：局部覆盖 | 17给出一种完整课程机制；18连接交互失败 |
| 怎样利用额外推理计算？ | 候选选择、树搜索、验证器、预算分配 | 17、21：概念与部分算法充分 | 把预算适应机制从文献转成正文；区分搜索效果与权重学习 |
| 如何训练多轮工具与自纠错行为？ | 历史/POMDP、行动与观测、回报与信用分配 | 18：数学充分 | 加环境课程及内部自纠错案例；避免用框架名替代机制 |
| 大规模异步采样改变什么？ | 行为分布、支持集、离策略修正、系统数据流 | 19：理论充分 | 补一张从采样、评分到更新和权重发布的数据流图 |
| RL、自训练、蒸馏与预训练如何组合？ | 接受分布、迭代学习、学生前缀、预测奖励 | 20：推导充分，连接不足 | 补SDPO接口与一个端到端公开案例；补预训练分支比较 |
| 怎样证明学到了所需能力？ | 估计器正确性、偏好/成功率、泛化、成本、独立评测 | 21：数学核验充分，开放任务不足 | 增加RLHF/RM评测流程及多轮可靠性指标 |

该矩阵决定了审查范围。多模态/VLA、通用模型架构、分布式预训练内核、完整离线RL理论、博弈式偏好与个性化偏好可以列为拓展方向；它们当前不构成必须新增整章的理由。若书名或目标未来扩成所有基础模型训练，则应重新评估这些边界。

### 3.2 近期研究对已有结论的影响

| 研究线索与已核来源 | 重要性 | 时效性与证据状态 | 对当前教材的实际影响 |
|---|---|---|---|
| [GenRM，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/214308a2d5e3f83ef9ad2739e1cbc46d-Abstract-Conference.html) | 高：补足反馈模型的一种结构性选择 | 已正式发表，任务范围仍有限 | 应补生成式验证机制；不能声称推理式judge天然可靠 |
| [SDPO，ICML 2026](https://proceedings.mlr.press/v306/hubotter26a.html) | 高：把丰富反馈与在线蒸馏连起来 | 正式发表；性能依赖反馈质量及模型条件化能力 | 应补机制接口；已有GKD推导可复用，不需要单独方法章 |
| [RLVE，ICML 2026](https://proceedings.mlr.press/v306/zeng26j.html) | 高：课程与环境供给是优化器之外的关键变量 | 正式发表；证据来自其环境套件与模型设置 | 用一个可调难度环境案例补17.6；不能把特定环境扩展收益写成通用定律 |
| [RewardBench 2，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html) | 高：连接RM静态评估与实际用途 | 正式发表；报告下游相关性而非必然保证 | 增加“奖励预测—候选选择—策略训练”三层评估 |
| [Olmo 3，v2，2026-04-14](https://arxiv.org/html/2512.13961v2)；[Tülu 3，v5](https://arxiv.org/abs/2411.15124v5) | 高：透明配方可作为跨章实例 | 官方技术报告；两者并非全行业统一流水线 | 主讲一份即可，优先Olmo 3；用阶段消融说明相邻目标可以互补 |
| [PretrainZero，ICML 2026](https://proceedings.mlr.press/v306/xing26c.html) | 中高：从固定后续预测扩展到主动选择/构造文本任务 | 正式发表，但仍从已有base模型启动 | 补一张与RPT/RLP对比的机制表，限制初始化与“自监督”的含义 |
| [TRIP，2026-12-03 v1](https://arxiv.org/html/2612.05253v1) | 潜在重要：直接研究文本压缩/数据效率 | 很新；未以正式发表记录作为本报告依据 | 适合20章研究注记。其交替训练与RLP移植实验提醒读者区分预测损失、下游推理与计算成本；不足以宣布RLP普遍无效 |

“最新”必须包括版本核查，但不应机械追新。当前第 20 章引用的 RPT v1、Quiet-STaR v2、RLP v2仍是本次核到的相应 arXiv 最新版本；其主要限制已经写入正文。第 17 章的能力边界讨论宜更新 Yue 等论文的正式版本，并与 ProRL 等不同设置的证据对读。两个方向都需要把“理论支持集”“有限预算下可找到的轨迹”“不同数据/初始化下的经验增益”分开，不能用新论文把一个绝对判断换成相反的绝对判断。

### 3.3 近期结果尚未改变的基础结论

- 偏好数据和奖励模型都有建模与分布覆盖假设；KL约束不能单独保证真实质量或安全。
- 局部比率、裁剪和归一化均可能改变估计量；新的工程方法并不消除其条件。
- 采样到的正确答案、验证器判断正确、可证明正确与模型推理过程正确，是不同证据。
- 在某套任务上提高 pass@1、扩大有限预算覆盖率、实现分布外泛化，不能互相替代。
- 从已有base或reasoning模型继续训练，不构成随机初始化预训练的替代证明。

这些结论大多已在教材中得到正确处理。修订应保留其边界，同时加入更具体的实验对照和来源。

## 四、逐章审查

各章以中英文分章正文为准。下表的“已讲授”描述的是实际内容；“必须”是本报告对当前教学目标的判断，具体选用的代表论文可以替换为同等可靠、能承担相同教学作用的工作。

### 第 11 章：从语言建模到序列决策

**判断：基础覆盖充分，承担了合适的入门职责；需要加强与后文完整训练案例的连接。** [中文正文][CN11] · [英文正文][EN11]。

| 关键成果与文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [Williams，REINFORCE，1992](https://doi.org/10.1007/BF00992696)及原书策略梯度 | 11.2—11.5从网格回答概率到token轨迹，处理EOS/截断、有限时域、整段bandit与逐token MDP，再推导score-function梯度 | 足以接续原书；原创小例不需要逐个另找引用 |
| [InstructGPT](https://arxiv.org/abs/2203.02155)、[Llama 3](https://arxiv.org/abs/2407.21783v3)、[DeepSeek-R1 v2](https://arxiv.org/abs/2501.12948v2) | 11.4讲MLE/SFT、teacher forcing及mask；11.6给训练阶段/机制表、数据依赖，并区分R1-Zero、冷启动R1与迭代后训练 | 文献作为导览已发挥作用，不要求本章讲完各技术报告 |
| RL进入文本训练的研究支线 | 11.4的二值匹配奖励反例与11.6的RPT/RLP定位，为第20章铺垫 | 不能报告为“没有预训练”或“RL只被放在后训练” |
| 实现接口 | 11.7说明采样、log probability、stop-gradient与长度聚合 | 已讲到可实现损失，深度合适 |

**缺口分类。** 本章未发现影响主干的“已有论述无可靠依据”问题。全书层面缺的是有文档依据的真实流程案例：现有导览不能替代数据、检查点、奖励和阶段消融的逐项还原。应在20.7主讲一份Olmo 3或Tülu 3案例，11.6只给定位与交叉引用；这是“缺案例及关键来源”，并非本章没有全链路概念。

**必须补充：** 给11.6的机制表增加一个具体流程入口，明确表格描述的是可组合机制，实际模型的阶段顺序和数据依赖由案例决定。重要性高，需求不依赖某一新模型名称。

**可选拓展：** 可用一句历史定位连接第12章的早期RLHF。Transformer架构、分词器和全面预训练数据工程不应成为本章新增主体；RPT/RLP的推导继续留在第20章。

### 第 12 章：偏好奖励与KL正则

**判断：标量偏好奖励与KL控制讲解充分；需要补基础谱系、生成式验证接口，并同步中文版的来源。** [中文正文][CN12] · [英文正文][EN12]。

| 关键成果与文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [Bradley–Terry，1952](https://doi.org/10.1093/biomet/39.3-4.324)；InstructGPT/DPO | 12.2从log-odds推到似然与梯度，含8/10比较、全胜样本无有限最优、平移不可辨识、断连比较图、尺度/温度与循环偏好 | 核心问题已讲透；BT原文仅英文已补 |
| [Geist等，正则化MDP，ICML 2019](https://proceedings.mlr.press/v97/geist19a.html) | 12.4—12.6给支持集、KL最优策略、全局证明、token链式分解、参数相关奖励导数与soft Bellman | 数学充分；一般正则化MDP的直接出处在英文更完整 |
| [Constitutional AI](https://arxiv.org/abs/2212.08073)；[RLAIF vs. RLHF](https://arxiv.org/abs/2309.00267) | 12.7区分监督critique/revision、AI比较、奖励模型加RL，以及直接AI评分 | 已有实质讲解，不能列“RLAIF遗漏” |
| [Gao等，ICML 2023](https://proceedings.mlr.press/v202/gao23h.html)；[Zheng等，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) | 已讨论代理奖励和judge偏差；英文加入直接经验来源及限制，中文尚未同步 | 中文属于已有论述但原始依据不足 |

**缺关键文献：RLHF基础谱系。** 第11—14章两版未引用[Christiano等《Deep Reinforcement Learning from Human Preferences》（2017）](https://arxiv.org/abs/1706.03741)与[Stiennon等《Learning to summarize from human feedback》（2020）](https://arxiv.org/abs/2009.01325)。建议用两至三段说明一般RL中的轨迹比较怎样发展到语言摘要的奖励模型和策略训练，并区分原始任务、比较数据与独立人工评估。现有InstructGPT已支持主要数学，无需重复推导多套算法。这是经典来源与任务脉络的补充，重要性高、时效依赖低。[Ziegler等，2019](https://arxiv.org/abs/1909.08593)可作为历史过渡选读。

**缺机制：生成式验证器。** “AI可以给比较”已被覆盖，仍需说明评价器本身如何通过生成式训练与推理给出判断。建议以[GenRM（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/214308a2d5e3f83ef9ad2739e1cbc46d-Abstract-Conference.html)作短节：比较标量head与验证token的条件概率；说明验证推理和聚合的作用；计算验证成本并保留误判可能。其固定生成器/候选选择结果不能自动证明它在任意在线RL中更可靠。正文需要一条概率表达、一张机制表和一个失败例，不必复述完整实验。

**已有论述但依据不足：** 中文12.4的代理奖励误差、12.7的位置/长度偏差，应同步英文的Gao、Zheng及其结论范围；中文BT与soft Bellman出处同步英文BT、Geist。不要把Gao的特定gold/proxy实验写成所有真实偏好的定量规律。上述同步属于必须修复。

**引用但讲解不足：** 现有Constitutional AI、RLAIF和DPO来源已完成各自角色；不应因篇幅短而一概判不足。真正不足是尚未覆盖的生成式验证与第21章评测连接。

**可选拓展：** [Nash Learning from Human Feedback，ICML 2024](https://proceedings.mlr.press/v235/munos24a.html)可接续已有循环偏好反例，展示两两偏好模型与博弈式优化的出口；[DeepSeek-GRM](https://arxiv.org/abs/2504.02495)可作为生成式奖励的后续阅读。当前不必展开完整博弈算法或多种GRM变体。

### 第 13 章：从GAE、TRPO到PPO-RLHF

**判断：关键文献与正文都充分，不需要为了时效性增加新算法。** [中文正文][CN13] · [英文正文][EN13]。

| 关键文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [GAE](https://arxiv.org/abs/1506.02438) | 13.2—13.3给reward-to-go、动作无关基线、多步几何混合、递推、误差分解、lambda端点以及EOS/截断bootstrap | 达到必要数学深度 |
| [TRPO，ICML 2015](https://proceedings.mlr.press/v37/schulman15.html) | 13.4—13.5解释旧策略、访问分布近似、token/轨迹比率、局部梯度一致、二阶约束和Fisher | 关键假设和近似清楚 |
| [PPO](https://arxiv.org/abs/1707.06347) | 13.6—13.7按优势符号分析裁剪、说明min的作用，并给完整数值例 | 没有把裁剪误当硬投影或全局真实回报下界 |
| [InstructGPT](https://arxiv.org/abs/2203.02155) | 13.8说明policy/old/reference/RM/critic、冻结与stop-gradient、价值目标、PPO-ptx和训练循环 | 已将原理接到RLHF，角色数与驻留模型数也有区分 |

**缺口分类。** 未发现必须补入的核心论文；未发现这些来源“只引用、不讲贡献”的情况；现有数学也不需要靠增加文献数量补救。

**必须的双语同步：** 英文13.4补了有限时域performance-difference恒等式及telescoping解释，中文相同节号没有这段。建议回填为选读或短推导，帮助读者连接“真实改进”与“旧访问分布下的代理”。这属于一致性改进，优先级低于缺少关键机制，不能据此称中文版现有PPO解释错误。

**可选拓展：** 通过第20章的真实案例回引一次rollout、评分、优势计算和更新流程。无critic方法与组相对方法由第15章承接；本章无需再加入更多PPO后继名称。经典推导应继续保留。

### 第 14 章：直接偏好优化

**判断：主要方法及数学边界已充分讲授；方法选择的受控实证还可以加强，变体篇幅可适度收束。** [中文正文][CN14] · [英文正文][EN14]。

| 关键文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [DPO，NeurIPS 2023](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) | 14.2—14.4推导奖励重参数化、分区函数抵消、支持/可实现/比较假设、梯度、beta与mask；给出相对比提高而chosen绝对概率下降的反例 | 充分，不能补成“DPO无需假设” |
| [IPO，AISTATS 2024](https://proceedings.mlr.press/v238/gheshlaghi-azar24a.html) | 14.5讲行为分布获胜率、有限目标间隔与配对分布条件 | 已超过只列平方损失的深度 |
| [KTO，ICML 2024](https://proceedings.mlr.press/v235/ethayarajh24a.html) | 14.6讲非配对反馈、参考点、类别权重与近似 | 足以说明适用数据与目标差异 |
| [ORPO，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.626/)；[SimPO，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) | 14.7讲几何平均分数、监督项、odds与软间隔 | 没有把“没有参考模型”当作完整算法定义 |
| [OAIF](https://arxiv.org/html/2402.04792v2)；[Self-Rewarding，ICML 2024](https://proceedings.mlr.press/v235/yuan24d.html) | 14.8讲在线收集、比较器、参考更新、采样梯度与实际detached更新、评价漂移 | 在线偏好学习已实质覆盖 |
| [Tang等，2024](https://arxiv.org/html/2405.08448v1) | 14.4末已用于支持分类拟合与生成质量分开评价 | 当前窄结论有依据，实验逻辑尚可讲得更充分 |

**缺关键实证：** 建议加入[Ivison等《Unpacking DPO and PPO》（NeurIPS 2024）](https://arxiv.org/abs/2406.09279)，在14.8—14.9分别考察偏好数据、学习算法、奖励模型和策略训练提示的影响，并结合Tang的在线/离线对照解释采样分布。选一个对照说明固定了什么、改变了什么及其结论范围即可，无需复制排名。这是支持“如何选择方法”的必要证据补强，重要性中高，时效性稳定。

**已有引用但讲解不足：** Tang已经被引用，不能报为缺文献。可增加online/offline及复用在线生成数据的对照结构，说明相同损失下采样分布仍可能改变结果。若补[Tülu 3 §8.2](https://arxiv.org/html/2411.15124v5)中online DPO未进入最终配方的负结果，应限制到该实验，不得归纳为在线普遍无效。现有章节没有声称DPO普遍替代PPO，本次也未发现需要反向改写的可靠依据。

**必须的修改程度：** 半页至一页受控比较案例，配一张“固定什么、改变什么、能推出什么”的表。可以把KTO/ORPO/SimPO部分实现细节放入选读置换篇幅，保留反馈形式、核心目标与局限；DPO/IPO主推导不应削弱。

**可选拓展：** 继续添加DPO近邻变体的收益较低。书目可更新正式发表信息与正式题名，但这类维护的优先级低于教学连接。若要讨论非传递偏好或个性化，交由12章的建模拓展统一处理。

### 第 15 章：REINFORCE、RLOO与GRPO

**判断：核心估计器、基线与KL处理已经充分；主要工作是同步中文的经典来源。** [中文正文][CN15] · [英文正文][EN15]。

| 关键文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [Williams，1992](https://doi.org/10.1007/BF00992696)；[Greensmith等，JMLR 2004](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf) | 15.2—15.3推导响应级策略梯度、reward-to-go、最优标量基线，并给精确例子 | 原理充分；两项经典来源仅英文已补 |
| [Kool等，多样本基线，2019](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/)；[Ahmadian等，ACL 2024](https://aclanthology.org/2024.acl-long.662/) | 15.4给RLOO、条件独立、停止梯度、组均值的有限样本因子及完整手算 | 已充分，Kool的历史来源应同步中文 |
| [ReMax，ICML 2024](https://proceedings.mlr.press/v235/li24cd.html) | 15.3.1给同题贪心回答基线，说明冻结基线及额外生成成本 | 达到教学需要 |
| [DeepSeekMath v3](https://arxiv.org/html/2402.03300v3)；[DeepSeek-R1 v2](https://arxiv.org/abs/2501.12948v2) | 15.5给GRPO组标准化、裁剪、长度平均、KL和流程；R1承担推理RL应用定位 | 文献与正文均有实质覆盖，R1已用2026年版本 |
| [REINFORCE++ v2](https://arxiv.org/html/2501.03262v2) | 15.7区分基本版与baseline变体，说明终局奖励、KL收益和全批有效token标准化 | 深度足够，无需另加同类方法章 |

**缺关键文献：** 中文缺Williams、Kool、Greensmith三项经典出处；英文已经有，不能据此判“全书缺少策略梯度基础”。应同步来源和适用范围，尤其把早期多样本基线与2024年的LLM应用区分。

**已有引用但讲解不足：** 在本章明确教学目标内，未发现必须大幅扩写的主要项。15.4.1已解释组均值引入的 $(K-1)/K$ 因子；15.5.1已说明随机标准差会改变任务权重；15.5.2已区分KL样本值与其求导路径。这些内容应保留。

**已有论述但依据不足：** 主要数学已经直接证明；经典方差来源的中文缺失影响可追溯性，不使原有推导失效。

**必须补充：** 完成上述双语同步，给Ahmadian、ReMax等补正式发表入口，同时保留公式核对所用版本。重要性中等、时效依赖低，属于小幅修订。

**可选拓展：** [Mroueh，ICML 2026](https://proceedings.mlr.press/v306/mroueh26a.html)可为二元奖励下GRPO的对比解释提供理论选读；必须保留其理想化目标与动力学条件，不能扩张成有限批、裁剪、神经参数化实现的普遍收敛保证。该内容优先级低于第17章的机制缺口。

### 第 16 章：长回答的目标与稳定优化

**判断：代表算法、推导及局限都已充分，继续增加算法名单的收益有限；中文两处边界需要同步英文。** [中文正文][CN16] · [英文正文][EN16]。

| 关键文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [Dr. GRPO v2](https://arxiv.org/html/2503.20783v2) | 16.2—16.3比较三种平均、随机分母与归一化，保留有限组和常数尺度条件 | 已讲清目标为何改变 |
| [DAPO v1](https://arxiv.org/html/2503.14476v1) | 16.4解释四项机制、混合组筛选、条件采样、采样成本与长度奖励 | 已说明被丢弃梯度严格为零时可能仅差比例，表述审慎 |
| [GSPO v1](https://arxiv.org/html/2507.18071v1) | 16.5推导序列几何比率、梯度、正负优势裁剪，并给数值例 | 明确它不是精确序列重要性比率，也未修正前缀分布 |
| [MiniMax-M1 / CISPO v1](https://arxiv.org/html/2506.13585v1) | 16.6.1讲裁剪并冻结权重，再乘log probability | 已区分PPO平坦区与CISPO的梯度机制 |
| [SAPO v1](https://arxiv.org/html/2511.20347v1)，[最新v2](https://arxiv.org/html/2511.20347v2) | 16.6.2给平滑门控、完整导数与局部近似 | 充分；英文已纠正所引v1式(7)漏掉的优势因子，v2也已修复，教材两版实际公式本来正确 |

**缺关键文献、引用但讲解不足：** 在本章范围内，没有发现必须补入的新优化器主线。仅有新版本或新名称，不足以证明当前知识过时。对具体稳定性和性能结论，应继续保留模型、数据、奖励、批次和系统条件。

**已完成的版本核查：** 下列比较针对本章实际使用的目标、导数和条件，不等同于复现论文性能。

| 方法 | 截止日核到的版本 | 对教材结论的影响 |
|---|---|---|
| Dr. GRPO | v2，2025-10-06；已有[COLM 2025正式入口](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html) | 教材已引v2；去除两项归一化的机制及教材保留的条件仍成立 |
| DAPO | [v2，2025-05-20](https://arxiv.org/html/2503.14476v2)；[NeurIPS 2025正式版](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html) | §3的四项机制与相关公式未改变教材解释；建议更新书目版本与发表信息 |
| GSPO | [v2，2025-07-28](https://arxiv.org/html/2507.18071v2) | 仍为长度归一化序列比率和回答级裁剪，未变成精确序列IS；保留16.5.3限制 |
| CISPO／MiniMax-M1 | 仍为v1，2025-06-16 | 裁剪并停止梯度的权重乘优势与log probability，现有解释成立 |
| SAPO | v2，2025-12-01 | 修复v1式(7)的优势漏项；核心目标、门控及小步长/低离散条件未变。更新出处，不改教材已正确的公式 |

**必须修正的双语边界：**

1. **奖励缩放的精确条件。** 中文16.4把正确/错误奖励从 $+1/-1$ 改为 $1/0$ 后，表述为标准化优势不变；英文已限定忽略稳定项，且附加奖励也应相应变换。若分母为 $\sigma+\epsilon$ 且固定 $\epsilon$，精确缩放不变性不成立。同步条件即可，无需新方法。
2. **有限重采样预算耗尽时的行为。** 中文算法16.1已有预算，但未明确空缓冲、零有效token或部分批次的更新规则；英文已说明跳过更新/真实分母等处理。必须同步，避免算法在没有有效组时仍要求更新。

这两项属于“已有论述缺少条件”和“算法边界不同步”，并非缺参考文献。重要性高，修改量很小。

**可选拓展与篇幅取舍：** 以同一组轨迹比较归一化、样本权重、裁剪后的更新方向，比继续增添优化器名称更有价值。CISPO/SAPO保持选读即可。若需要压缩，应减少同类变体的主文篇幅，保留第15章的有限样本与KL分析。

### 第 17 章：可验证奖励、过程监督与探索

**判断：奖励与验证的数学基础扎实；探索课程、过程进展和推理预算分配需要集中补强。** [中文正文][CN17] · [英文正文][EN17]。

| 当前关键文献 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [DeepSeek-R1 v2](https://arxiv.org/abs/2501.12948v2)；[Gao等](https://proceedings.mlr.press/v202/gao23h.html) | 17.1—17.2区分准确性/格式奖励，给校验误差改变梯度的例子，并限定proxy/gold实验意义 | 充分，未将格式合规等同正确性 |
| [Lightman等，Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | 17.3.2说明过程反馈及固定生成器上的候选选择 | 已明确该实验没有用RL更新生成器，不能误报此点 |
| [Math-Shepherd，ACL 2024](https://aclanthology.org/2024.acl-long.510/) | 17.3—17.4讲自动软/硬标签、补全策略依赖、排序和PPO用途 | 已区分未来成功率与局部逻辑正确性；中文可同步正式发表入口 |
| [Ng、Harada、Russell，1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) | 17.5有势函数望远镜求和、有限时域终端边界与手算 | 充分，应保留严格条件 |
| [Silver等，2017](https://doi.org/10.1038/nature24270)；[Chen等，2021](https://arxiv.org/abs/2107.03374) | 17.7给PUCT四阶段和数值例；17.8区分候选中存在正确答案与最终选中 | 主体已讲，pass@k估计留给21章合理 |
| [Yue等，现引v4，最新v5](https://arxiv.org/abs/2504.13837v5) | 17.8已反对从有限采样推出“RL永远不能产生新能力” | 结论审慎；证据对照应补充，不能把现有论述定为绝对否定RL |

#### 必须补充的三个方法模块

**17-M1：可计算的过程进展。** 17.3.2已经口头区分逻辑正确、是否有助任务和后续成功机会；17.4正式推导的是特定补全策略的 $q^\mu$。缺少[Rewarding Progress / PAV（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/98711dea460bdefe0e651ca23ec98ba2-Abstract-Conference.html)所代表的过程优势机制。建议加短节，写出 $A^\mu(s,a)=Q^\mu(s,a)-V^\mu(s)$，以两条路径比较“成功率高但当前动作退步”和“起点困难但当前动作进步”。说明标签依赖哪个补全策略，以及较强解题者未必在所有状态上更能区分好坏步骤。理论与目标可核对[原文§3.1—3.4](https://arxiv.org/html/2410.08146v1)。

这里同时存在“缺关键文献”和“已有概念但未形成方法”。重要性高、时效性中等：它直接连接原书优势函数与LLM过程监督。与17.5交叉说明：严格边界下的势函数奖励整形，与使用旧访问分布、学习近似优势的PAV训练目标不能自动共享同一个最优策略不变保证。无需复制全部理论和实验。

**17-M2：一个完整的任务/环境课程闭环。** 17.6.3目前只有两段原则，已正确指出动态采样不能解决长期全零；尚未给任务生成器、难度状态、更新规则或代表来源。以[RLVE（ICML 2026）](https://proceedings.mlr.press/v306/zeng26j.html)为例，补程序化题目生成、程序校验、难度窗口与反馈更新。给8—12行伪代码和一个可调排序长度/逻辑难度的例子，记录训练分布变化、题目生成成本，并保留固定目标分布评估。该工作依赖工程化可验证环境，不能由此推出所有任务都能自动获得可靠奖励。

现有原则有数学动机，但缺具体方法与代表性实证来源，主要属于覆盖深度不足，不应判成原文已经作出了无依据的强实验断言。重要性高、时效性高，入选理由是它回答优化器无法独自解决的信号供给问题。其他课程/任务生成论文可以选读，无须全部纳入。

**17-M3：预算约束下的测试时计算。** 17.7已经实讲BoN与PUCT，仍缺并行候选、串行修订和中间验证之间的预算分配。[Snell等（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html)**已经在第21章引用**，这里应归为“引用但方法讲解不足”。建议增加一张计算分配表和一个小预算例：分别记录生成token、验证调用和串行延迟；解释最优配置与题目难度、模型及验证器有关，且应在验证集估计。不能使用测试题正确答案选择部署时策略，也不能把少数实验外推为推理计算总能替代预训练。

同时用一段和一个公式补[self-consistency（ICLR 2023）](https://arxiv.org/abs/2203.11171v4)：按最终答案聚合多个候选，区分多数投票、learned-verifier BoN与oracle pass@k，提示答案等价判定及相关错误。当前两版均未讲这一基本对照；无需扩展成提示工程专题。重要性高、时效性中等。

#### 必要的小幅文献及证据补强

- **验证/过程监督的基础来源。** 两版缺[Cobbe等，2021](https://arxiv.org/abs/2110.14168v2)与[Uesato等，2022](https://arxiv.org/html/2211.14275v1)。现有ORM/PRM机制已教，补一段和两项出处即可：前者代表训练验证器并选择数学候选，后者比较过程/结果反馈及标签效率与过程质量的差异。Uesato的特定数据集结果可说明“过程监督并非无条件更好”，不宜推广成普遍优劣。
- **能力边界的条件对照。** 将Yue核对到v5及正式发表记录，并与[ProRL](https://arxiv.org/html/2505.24864v1)并列，列出初始模型、训练任务/预算、解码预算和测量对象。ProRL从已有推理蒸馏模型启动；其有限预算覆盖改善不能证明从随机初始化无条件创造能力。反过来，短训练下大 $k$ 覆盖收缩也不是不可能性定理。保留17.8当前的谨慎结论，以两段和一个条件表加强证据即可。
- **丰富反馈接口。** 以[SDPO](https://proceedings.mlr.press/v306/hubotter26a.html)说明运行错误文本、同题成功轨迹等信息可以进入条件化教师；本章只画反馈流向并链接20.4，蒸馏目标与求导由第20章负责。生成式验证器的训练由第12章负责，17章只说明其作为选择器/反馈器的用途，避免三处重复推导。

#### 三类缺口与取舍

| 类型 | 本章具体项 | 所需深度 |
|---|---|---|
| 缺关键文献 | Cobbe、Uesato；PAV；RLVE；self-consistency；ProRL；跨章SDPO | 历史出处仅一段，机制代表短节，争议证据条件表，按作用分配篇幅 |
| 引用但讲解不足 | Snell在21已引，17缺预算机制；Yue已有审慎总结，缺不同设置的对照 | 把引用变成可计算例子或受控比较，不追加空书目 |
| 论述缺可靠依据的核查 | 未发现需要撤回的重大无依据结论；17.6.3已有原则，但缺具体方法与实证来源 | 补原始研究和流程；不把原有一般建议判错，也不把特定课程收益升级为普遍定律 |

**可选拓展：** [Qwen PRM经验研究](https://arxiv.org/abs/2501.07301v2)可给“MC成功率与步骤正确性不同”增加实证案例；[CoT-Pass@K](https://arxiv.org/html/2506.14245v1)可放第21章指标选读，讨论答案碰巧正确与过程有效性。后者的自动评判仍有可靠性条件。新近novelty bonus、activation steering或局部前缀重生成可进阅读表，当前无需再建算法目录。

### 第 18 章：多轮工具智能体强化学习

**判断：交互建模与信用分配的数学充分；环境课程、训练失败和内部多轮自纠错的案例不足。** [中文正文][CN18] · [英文正文][EN18]。

| 关键文献/原理 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| [Search-R1](https://arxiv.org/html/2503.09516v4) | 18.1、18.3、18.9通过轨迹分解解释检索结果的loss mask、结果奖励和多轮信息流 | 核心机制已教，不属于仅列文献 |
| [Agent Lightning](https://arxiv.org/abs/2508.03680v1) | 18.2、18.8、18.9讨论调用级行动、状态/观测与选择性训练 | 达到本章需要的建模深度，未讲完框架API不构成缺口 |
| POMDP与半Markov/options基础 | 18.2讲历史与可观测性，18.4讲跨轮梯度与持续时间折扣；英文另有belief-state选读推导及Kaelbling/Sutton等原始文献 | 英文充分，中文应同步出处与选读框 |
| 轮级优势及实际接口 | 18.5完整计算何时值得查询，18.6推到轮级GAE；18.8讨论截断、上下文摘要、共享角色和组基线 | 不应报告为缺turn-level credit或上下文管理 |
| 两种2026年agentic SAPO | 18.9各有一行，明确选读与缩写冲突 | 该深度与选读定位一致，无需因“已引用”强制详讲 |

**缺关键文献与机制案例：** 两版没有[WebRL（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c66e1fcc9691aae706250638f36f681b-Abstract-Conference.html)、[RAGEN](https://arxiv.org/abs/2504.20073v2)和[SCoRe（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html)的具体讲授。它们分别有助于解释交互任务供给/课程、训练退化诊断和内部revision的多轮学习。重点是新增这三种教学功能，无需将它们扩成三套完整工程实现。

**已有引用但连接不足：** Search-R1与Agent Lightning已完成建模角色；18.9仍可把“方法名称”改为“如何把环境、反馈、轨迹单位、终止规则填进18.7算法”的对照。现有18.8对共享参数生成摘要时需要联合策略梯度的提醒已正确，不需要重新声称这部分缺失。

**已有论述的出处问题：** 中文POMDP及半Markov说明应补英文已有来源。这里属于经典出处同步；现有概率推导有明确条件，没有发现需要新论文才能修复的核心错误。

**必须补充：**

1. **环境与任务课程案例。** 接第17章的可调难度机制，在本章说明初始状态、障碍分布、工具可靠性、预算和环境重置如何决定可学习轨迹。选WebRL的失败任务生成与可行性/难度筛选为实际例，RAGEN仅提供有限环境中的失败诊断。保留固定测试分布，区分任务更多、环境更多、同题轨迹更多；不把某个课程规则升级为通用最优。
2. **内部多轮自纠错案例。** 用SCoRe说明首答进入下一轮条件，即使没有每轮外部工具结果，也能定义多轮策略。讲清训练时有奖励监督、测试时可无外部纠错提示；解释其两阶段约束与改进奖励针对什么退化行为。不要把“自生成数据”写成“完全无外部监督”，也不要把其奖励设计直接归为第17章保最优的potential shaping定理。
3. **同步中文基础来源。** belief-state与持续时间折扣的深度以英文现有内容为准，无需增加一般POMDP求解算法。

这些修改重要性高；核心教学需求比具体框架版本更稳定。第20章负责丰富反馈如何变成蒸馏分布，本章负责反馈何时产生、行为如何影响后续状态，避免重复。

**可选拓展：** [Agent Lightning v1.0（2026-08预印本）](https://arxiv.org/abs/2608.17528)可展示harness与trainer分离的新接口；[Context Folding（ICML 2026）](https://proceedings.mlr.press/v306/sun26x.html)可为已有可训练摘要原则提供实例。多智能体博弈、持续学习、全套网页/编码环境基准均无需立即新开章节。

### 第 19 章：行为策略、异步采样与训练系统

**判断：离策略数学与系统风险讲得充分；主要任务是把抽象规则映射到一个现代训练数据流。** [中文正文][CN19] · [英文正文][EN19]。

| 关键文献/原理 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| PPO与实际采样分布 | 19.2区分四种策略，讨论温度/top-p及支持集；19.3—19.5区分全轨迹比率、局部目标与裁剪 | 已充分，不能把“真实行为概率”列为遗漏 |
| [IMPALA/V-trace，ICML 2018](https://proceedings.mlr.press/v80/espeholt18a.html) | 19.6—19.8推导TD残差、递推、两种截断、固定点、actor系数和数值例 | 深度较高，明确理论条件，不需重写 |
| [PipelineRL](https://arxiv.org/abs/2509.19128) | 19.1、19.8—19.10讲in-flight权重更新、旧KV cache和新鲜度/吞吐关系；明确它不等于V-trace实现 | 已实质讲授，不能称其只有书目 |
| 后端与队列 | 19.9已讲精度、cache、行为概率、队列筛选、packing和分布式分母；19.10强调time-to-quality | 本章没有遗漏这些系统边界，缺的是完整实例映射 |
| [HybridFlow，EuroSys 2025](https://doi.org/10.1145/3689031.3696075)；[AReaL，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html) | 两版均未引用 | 是值得选择的代表实例；不应把“必须讲全所有框架”设为合格门槛 |

**缺关键实例：** 需要展示采样、验证或奖励评分、策略更新、样本队列和权重发布之间的依赖，并注明参考模型和critic在什么目标下才出现。OlmoRL采用组回报优势并去掉KL项，应按实际组件作图；PPO-RLHF中的reference/critic可作为旁注对照。全书既然选Olmo 3，可使用其[§4.4.1—4.4.3](https://arxiv.org/html/2512.13961v2)中的目标、异步训练、continuous batching、active sampling和in-flight更新，再把每一步对应到本章的策略版本与概率记录。也可以选Tülu 3的§5.4.2/§6.3；只需一份，避免与第20章重复讲配方。

**引用但讲解不足：** 当前IMPALA和PipelineRL已充分支持其局部教学目标。本次建议解决“完整数据流缺实例”，不能改写成“现有来源都没有进入正文”。

**已有论述的证据维护：** 中文RLax链接仍指向可变`main`，英文已固定commit，应统一到可核查版本。本次已对照PipelineRL [v1（2025-09-23）](https://arxiv.org/html/2509.19128v1)与[v2（2025-09-26）](https://arxiv.org/html/2509.19128v2)的§2、§4及§5.1：v2保留异步生成、in-flight更新、截断重要性加权REINFORCE及旧KV cache对照的主要结论；它改写§5.1，显式给出混合行为策略，并调整首段更新时间与实验设置。因此当前19.8—19.10的主要论述仍成立。建议书目采用v2并同步作者信息；缓存差异仍是所测模型与设置中的经验结果。

**必须补充：** 一至两页的数据流案例和一张表，列“生成该数据的组件、策略/模型版本、需要保存的概率、可复用缓存、优化目标”。通过一个队列过长或in-flight更新的情境，让学生解释真实行为分布如何重建。重要性中高，现有数学可以直接承担解释。

**优先选读：** [AReaL §5.2](https://arxiv.org/html/2505.24298v3)区分行为策略与近端更新中心：一种比率处理样本来源，另一种围绕近端策略裁剪。可作为19.2/19.5的半页延伸。仍需说明这是局部代理设计，不是任意陈旧轨迹上的完整无偏保证；其论文主要评测单轮数学/代码，不能自动外推到全部多轮智能体。

**其他可选：** HybridFlow的数据流与训练/生成重分片可加深系统设计；[Missing Old Logits（2026-09 v3）](https://arxiv.org/abs/2605.12070v3)可作为“后端差异与策略滞后有不同记录需求”的更新注记。完整框架目录、单一speedup排行榜或每种异步优化器均不必进入主文。近期研究细化了系统假设，未推翻现有支持集、IS和V-trace基础。

### 第 20 章：预训练、自训练、强化学习与蒸馏的衔接

**判断：核心推导充分；最需要补充的是在线自蒸馏的反馈接口、可复现的全流程案例，以及预训练研究的比较视角。** [中文正文][CN20] · [英文正文][EN20]。

#### 关键文献与实际讲授

| 文献及其教学作用 | 正文覆盖 | 充分性判断 |
|---|---|---|
| [STaR，NeurIPS 2022](https://arxiv.org/abs/2203.14465v2)；[ReST-EM，TMLR 2024](https://arxiv.org/html/2312.06585v4) | 两版20.2—20.3推导接受分布、任务重加权和条件EM；说明rationalization使用答案、每轮初始化及平均log成功率与平均成功率不同 | 已充分，不应再次要求补这些区别 |
| [ReST原始论文](https://arxiv.org/abs/2308.08998v2)；[Sequence-Level Knowledge Distillation，EMNLP 2016](https://aclanthology.org/D16-1139/) | 英文分别在20.3、20.4补出处，并区分教师分布目标与beam mode近似；中文缺两项原始来源 | 主要为中文来源及解释同步，非全书机制缺失 |
| [Hinton等，2015](https://arxiv.org/abs/1503.02531)；[GKD，ICLR 2024](https://arxiv.org/html/2306.13649v3)；[DeepSeek-R1 v2](https://arxiv.org/html/2501.12948v2) | 20.4讲整段与token蒸馏、KL方向、学生访问前缀、固定前缀局部导数；R1用于区分教师RL与学生SFT | 教学主干充分；英文另补词表条件、token/sequence KL关系及GKD数据混合 |
| [RPT v1](https://arxiv.org/html/2506.08007v1)；[Quiet-STaR v2](https://arxiv.org/html/2403.09629v2)；[RLP v2 / ICLR 2026](https://arxiv.org/html/2510.01265v2) | 20.5—20.6讲字节边界匹配、预测增益、冻结评分器、共享参数总导数、组基准抵消；限制初始化与外推范围 | 已达到必要数学深度。英文更清楚地区分Quiet-STaR的NLL支路与RLP明确算法中的无NTP支路 |
| [SDPO，ICML 2026](https://proceedings.mlr.press/v306/hubotter26a.html) | 两版未引用，GKD之后没有反馈条件化自教师 | 缺关键文献，也缺可复用的新信息流，应补短节 |
| [Olmo 3 v2](https://arxiv.org/html/2512.13961v2)／[Tülu 3 v5](https://arxiv.org/html/2411.15124v5) | 未成为正文案例；20.7只有教材自行组织的抽象闭环 | 缺一份把全书方法连接到真实训练依赖与消融的案例，选一份主讲即可 |

#### 缺口与修改建议

**缺关键文献与机制：丰富反馈驱动的在线自蒸馏。** 现有GKD解释学生前缀上的教师监督，PRM在第17章提供标量过程信号；二者还不能让读者独立还原“同一个模型在看到运行错误后，重新评价自己原先的失败轨迹”。建议20.4后增加一个短节，以[SDPO §2及附录A.1](https://arxiv.org/html/2601.20802v2)说明：先按无反馈策略采样；获得反馈；在本次更新中停止经由反馈条件化教师分布的梯度；在原学生前缀上做逐token分布匹配。只需一个导航失败/执行错误例子、目标式和一次局部梯度解释。区分反馈观测与原动作，明确停止梯度及固定前缀的约定；自教师可以随训练更新。原论文实验显示其在较弱模型上可能不及GRPO，并在局限部分指出无信息或误导性反馈可能使方法失效；不能把该损失直接称为真实环境回报的无偏梯度。

**已有引用或概念，但全流程讲解不足。** 11.6和20.7都能定位阶段，仍缺一个学生可以逐步还原的数据流程。建议主讲[Olmo 3 §2、§4.2—4.5](https://arxiv.org/html/2512.13961v2)：前期数据和模型如何进入SFT；偏好对来自哪里；DPO后为何还进行RL；不同域的奖励如何组织；用哪些对照辨别阶段贡献。尤其用§4.5的同一批chosen回答继续SFT与DPO、SFT→RL与DPO→RL的对照讲互补性。Table 22只有单次运行，且RL题目按各自起点模型分别离线过滤，因此不应把总差异全归给初始化，也不能推出普遍最优阶段顺序。Tülu 3保留为对读材料，不要求把两份配方都完整复述。

**已有论述的依据与语言差异。** 中文关于ReST的历史定位、sequence KD的目标应补英文已有原始出处；Quiet-STaR的额外NLL与负奖励处理也应同步。RLP原文引言与§2.4/Algorithm 1对是否混合标准似然训练的表述不一致，英文已经明确标记这一来源限制；中文应同样说明。正文现有的共同基准抵消、共享参数导数及Jensen边界是独立数学分析，已经自证，不应为了增加引文而归给论文并未证明的强结论。

#### 必须补充与可选拓展

- **必须：** 完成上述自蒸馏接口、一个完整公开训练案例以及双语同步。重要性高；前两项分别代表新的反馈机制和成熟的跨阶段分析需求，不能只补书目。
- **必须的比较层次：** 给现有20.5—20.6增加“任务如何产生、谁生成动作、谁评分、优化哪些参数、从什么模型启动、评价什么”六项对照。以RPT/Quiet-STaR/RLP为现有主干，并用[PretrainZero（ICML 2026）](https://proceedings.mlr.press/v306/xing26c.html)补主动选择/构造文本任务的一种代表。该工作仍从已训练base模型开始；“无需额外人工答案”也不表示没有来自原文本的监督信息。无需展开其所有工程细节。
- **可选且新近：** 增加一段[TRIP（2026-12-03 v1）](https://arxiv.org/html/2612.05253v1)研究注记：预热能使用thought的预测器，再交替进行预测器CPT与thinker RL。其§6.2承认额外测试计算且下游迁移仍待研究，附录D的RLP移植改变模型、数据和训练设置。可以用它提示“奖励上涨、文本压缩改善、下游能力改善”需要分别测量，不能据此宣告RLP被全面证伪。
- **可选：** MiniLLM、不同KL蒸馏目标、2026年更多自蒸馏变体，以及[Self-Improving Training & Thinking v5](https://arxiv.org/abs/2601.21343v5)。它们可以扩充阅读视野，当前无需逐一推导。普通预训练的架构、分词和通用scaling law只保留必要背景。

**建议的完成标准：** 学生能针对一个训练阶段写出采样分布、反馈可见范围、损失和求导路径；能用公开案例解释前后阶段的关系；能判断某篇“RL预训练”论文证明的是哪种初始化、哪种任务及哪一种指标的改进。现有20.2—20.6的大部分推导应继续保留。

### 第 21 章：实验与评估

**判断：数学核验与可验证任务评估充分，开放回答的偏好/RM评测和多轮可靠性尚未形成完整教学流程。** [中文正文][CN21] · [英文正文][EN21]。

| 关键文献或证据 | 正文实际覆盖 | 充分性判断 |
|---|---|---|
| 配套有限策略实验与数值产物 | 21.2—21.6说明KL最优解与总体DPO、基线梯度、终止/截断及离策略核验，并明确不能推出真实LLM性能排名 | 有真实代码与结果支撑，边界清楚；本次审查无需用重跑小实验替代内容审查 |
| [Chen等，2021](https://arxiv.org/abs/2107.03374) | 21.7.1推导组合pass@k估计器，讨论iid、跨题异质性与选择器区别 | 已充分 |
| [Snell等，ICLR 2025](https://arxiv.org/abs/2408.03314) | 21.7.2说明预算控制，英文限制来源适用范围 | 本章用途合适；搜索预算分配的算法内容应补在17.7 |
| [Efron，1979](https://doi.org/10.1214/aos/1176344552)；[Agarwal等，NeurIPS 2021](https://arxiv.org/abs/2108.13264v4)；[Cawley–Talbot，JMLR 2010](https://www.jmlr.org/papers/v11/cawley10a.html) | 英文21.7.3引用并讨论bootstrap、运行随机性、模型选择偏差；中文已有部分统计说明但缺直接来源和明确三类数据职责 | 重要双语同步项，英文不能再报缺失 |
| [MT-Bench / LLM-as-a-Judge](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) | 英文12章已有引用，两版12章已有judge偏差与独立复核原则；21章没有相应开放回答实验 | 已有概念/引用，但跨章操作化不足 |
| [Length-Controlled AlpacaEval，COLM 2024](https://proceedings.colm.cc/paper_files/paper/2024/hash/bb364b98b8c1fa805b020dd79482b293-Abstract-Conference.html)；[RewardBench 2，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html) | 未实质进入正文 | 可分别支持输出长度混杂和RM下游用途评估，选择必要案例即可 |
| [τ-bench](https://arxiv.org/abs/2406.12045) | 未讲pass^k这一重复可靠性视角 | 适合连接18章，无需讲遍所有基准 |

**缺关键文献与实验对象：** 第21章以真假可判定任务、有限候选和数学一致性为主，没有充分回答“PPO/DPO是否改善开放回答”“奖励模型静态得分是否意味着策略优化后仍可靠”。需要引入奖励模型评测与开放回答比较的代表资料；重点在实验对象和协议，不能以新增一串benchmark名称代替。

**已有引用但讲解不足：** 12章的judge偏差和14章的偏好准确率/生成质量区别已经存在。21章应把这些原则落实为可计算流程，不能写成全书未讨论judge bias。Snell也已引用，应在17章补机制、21章保留评测边界。

**已有论述的依据不足：** 中文21.7.3的bootstrap/seed说明应补英文已有来源；英文21.7.3关于训练、验证、最终测试及选择偏差的内容需要同步。只防止测试题进入梯度不足以保证最终测试独立，基于测试分数选择提示、预算或检查点同样会消耗其独立性。

**必须补充：**

1. **开放回答与奖励模型的独立评测小节。** 固定留出提示、比较基线与推理协议；盲化并交换展示顺序；定义胜/负/平局计分；检验长度敏感性；对部分样本进行独立人工或不同来源复核；报告区间。区分RM的pairwise accuracy、生成策略的偏好胜率、任务正确性及安全/约束指标。再连接RM用于best-of-N和用于RL后的效果，说明三层指标不能互相代替。RewardBench 2可承担这一案例，长度控制本身也有统计假设。
2. **多轮可靠性小框。** 接18章报告最终环境状态、约束遵守、工具成本、超时/失败类型和重复成功。用单题iid例区分至少一次成功的`1-(1-p)^k`与每次都成功的`p^k`；真实环境相关性、重置条件和用户模拟误差仍需单独说明。τ-bench提供pass^k的直接来源。
3. **双语同步与跨章实验。** 将英文的模型选择偏差和统计来源回填中文；给第20章全流程案例配置阶段消融，避免只报告最终一个分数。可以在现有网格中加入一个错误奖励/选择器，要求同时报告优化分数和独立目标结果，无需另写大型训练平台。

这些内容重要性高，主要依据是稳定的评测需求；RewardBench 2虽较新，其价值在于连接已有概念。

**可选拓展：** [Reward Hacking Benchmark（ICML 2026）](https://proceedings.mlr.press/v306/thaman26a.html)可以提供多步工具中代理分数与独立结果脱离的案例。应限制到被测系统，不把不同后训练模型之间的相关性写成“RL必然导致利用评测漏洞”的因果结论。无需追踪每个新模型的benchmark排名。

## 五、中英文版本与附录的一致性

**两版当前有可识别的内容差异，应先同步会改变读者理解的条件，再同步来源与选读。** 英文版最近补入的内容不能重复列成全书缺口；中文现有推导也不能仅因缺几项经典引文而被判为无效。

| 位置 | 已核差异 | 优先处理 |
|---|---|---|
| 12：BT、正则化MDP、奖励过度优化与judge偏差 | EN有Bradley–Terry、Geist、Gao、Zheng及更具体证据说明；CN不全 | 必须同步来源及经验结论范围 |
| 13.4：真实改进与代理目标 | EN增加有限时域performance-difference及望远镜推导；CN缺对应段落 | 同步为短推导/选读；不把中文原解释判错 |
| 15：基线与历史来源 | EN有Williams、Kool、Greensmith；两版都有核心数学 | 必须同步出处及早期工作与LLM应用的区分 |
| 16.4与算法16.1 | EN有奖励缩放的稳定项条件、空批/部分批规则；CN不全 | 优先同步，涉及等式适用条件及算法定义 |
| 17：正式版本 | EN的Math-Shepherd书目给ACL正式版；CN主要给预印本 | 同步发表信息；新增模块同时写入两版 |
| 18.2：部分可观测性 | EN有belief-state选读及POMDP/options来源；CN不全 | 同步基础来源与相应解释，不另开POMDP专题 |
| 19：实现版本可追溯性 | CN的RLax链接可随main变化，EN已固定commit | 同步固定版本；方法论文保留公式核对版本 |
| 20.3—20.6：自训练与蒸馏条件 | EN补ReST、sequence KD原始来源，词表/token—sequence KL条件、GKD混合、Quiet-STaR的NLL支路、RLP来源内部表述差异；CN不全 | 优先同步会改变目标或求导解释的内容，再补书目 |
| 21.7.3：统计与数据选择 | EN有Efron、Agarwal、Cawley–Talbot，以及训练/验证/最终测试和选择偏差说明；CN有部分统计内容但不完整 | 必须同步，避免把“测试集未反传”当作独立评估的充分条件 |
| 附录与阅读入口 | EN有A/B以及来源导读C、验证与复现D；CN主要有A/B，但`cn/research/source-index.md`和`validation.md`已有相关材料 | 将读者所需来源分层、版本与复现边界互相链接并同步；不能声称中文没有来源/复现资料 |

附录应承担三种任务：解释记号和算法关系；给出原始来源及核对版本；说明有限策略实验能验证什么。它不应承接正文尚未讲授的全部重要机制。把SDPO、课程或开放回答评测仅加入书目/附录，仍不能完成本次建议。

## 六、具体修订顺序与完成标准

以下为对教材的建议，**本次提交仅包含审查报告，尚未执行正文修订**。页数只表示相对教学工作量，不构成固定排版要求。不同建议可共享同一例子和表格，避免简单累加篇幅。

### 6.1 必须完成的修订

| 顺序 | 修改单元 | 落点与建议深度 | 完成后读者应能做什么 |
|---|---|---|---|
| 1 | 双语条件与来源同步 | 先16、20、21的条件，再12、13、15、17—19的来源/解释；按第五部分逐项同步 | 两种语言给出相同适用条件与证据，不因语言选择而得到不同目标函数或评估规则 |
| 2 | 反馈模型与经典RLHF谱系 | 12章增加2—3段历史和一个生成式验证短节；17、21交叉引用 | 区分比较标签、标量奖励、生成式判断、验证成本与可靠性 |
| 3 | 探索与过程信号 | 17章三个短模块：过程优势、可调难度课程、预算分配；补少量经典出处及条件表 | 面对全零组、误导过程标签或有限推理预算，能提出明确机制并说明代价 |
| 4 | 丰富反馈在线自蒸馏 | 20.4后增加一个例子、一个目标式和求导说明；17、18只说明接口 | 写出反馈何时可见、谁充当教师、哪些分布停止梯度，区分该局部更新与真实回报梯度 |
| 5 | 一个公开的完整训练案例 | 20.7主讲，11.6定位，19数据流，21阶段评估；一份报告足够 | 追踪数据、检查点、奖励与评估依赖，识别消融中的未控制因素 |
| 6 | 多轮训练的具体机制 | 18章用环境课程/失败诊断和内部自纠错两个案例；各保留一个关键机制 | 区分外部观测与内部revision，解释首轮行为如何影响后续分布及训练退化 |
| 7 | 开放回答、RM与多轮可靠性评测 | 21章一个主节和一个小框 | 分开计算偏好胜率、RM预测、下游优化收益、重复成功与成本，知道哪些结果不能互推 |
| 8 | 受控比较与预训练分支定位 | 14章半页至一页受控比较；20章一张六维机制表；17/21更新能力边界条件对照 | 区分算法、数据和训练预算的影响；判断“RL预训练/扩展能力”具体证明了什么 |

其中第2—8项的**教学功能是必须的，选用哪一篇代表论文可以调整**。例如完整流程选Olmo 3或Tülu 3均可；课程选RLVE并不意味着教材必须逐项复现其环境套件。经典出处修补通常一段足够，已有充分推导的算法也无需重复讲述。

### 6.2 章节边界的具体约束

| 问题 | 主要讲授章节 | 相邻章只保留的接口 |
|---|---|---|
| 如何训练与解释奖励/验证模型？ | 12 | 17使用分数或验证结果；21评价可靠性 |
| 如何把奖励形成策略梯度与稳定目标？ | 13—16 | 17提供信号；19说明采样分布与系统条件 |
| 如何获得有效任务、过程进展并分配搜索计算？ | 17 | 18给交互环境实例；20说明筛选结果怎样回流训练 |
| 行动怎样改变后续观测，跨轮如何分配回报？ | 18 | 19保存轨迹与策略版本；21测最终状态与重复可靠性 |
| 采样、评分、更新、发布怎样组成真实训练流？ | 19 | 20引用一份完整配方，不重复IS/V-trace推导 |
| 自训练、蒸馏、预训练和后训练怎样衔接？ | 20 | 11给入口；21给阶段比较和证据边界 |
| 怎样判断数学、能力、偏好与系统收益？ | 21 | 前面各章链接相应评估对象，不各自另建评测综述 |

按这一分工，第17和20章会有所扩充，但不需要新增必修章节。若将来需要展开所有环境生成方法、持续在线学习或多智能体训练，再重新评估章数；本轮不宜先拆章再寻找内容填充。

### 6.3 可选拓展与暂缓事项

- **优先选读：** AReaL的行为/近端策略比率分离、Qwen PRM经验、Nash偏好建模、Context Folding。它们可以加深已建立的机制，均无需打断主线。
- **更新注记：** TRIP、更多自蒸馏/测试时训练结果、2026年新稳定优化器。说明版本、初始化、反馈与评价条件即可；尚未形成稳定共识的结论不写成教材定律。
- **范围外或待扩展：** 全面多模态/VLA、个性化与群体偏好、完整离线RL体系、通用分布式预训练、所有agent benchmark。当前“LLM训练中的RL”目标需要必要联系，不要求逐方向另开章。
- **不采用引用数量指标。** 多一篇来源只有在补历史归属、方法机制、条件或经验依据时才有价值。实现细节、论文排行榜和相似损失变体不能替代反馈、数据与评价的完整说明。

## 七、交叉复核、争议处理与审查限制

### 7.1 主要缺口的独立复核结果

| 初始候选缺口 | 交叉核查结果 | 报告采用的判断 |
|---|---|---|
| 全书没有训练全链路 | 11.6已有阶段导览，20.7已有抽象闭环；基础、系统方向与主审均确认缺真实配方映射 | 改为“缺一个有文档和阶段证据的完整案例” |
| 过程反馈不够 | 推理方向确认已有MC标签、shaping；基础方向与主审另确认生成式验证未实讲 | 分别补PAV进展、GenRM验证机制，保留已有PRM数学 |
| 丰富反馈/自蒸馏缺失 | 基础、推理方向和主审均确认GKD已讲但SDPO式反馈条件化接口缺失，并核对目标与限制 | 20章主讲一节，17/18提供接口；不宣称取代RLVR |
| 测试时计算缺引用 | 推理方向查到Snell在21章已引用，17已有BoN/PUCT | 改为“预算分配机制讲解不足”，非缺文献 |
| 全书没有judge偏差与奖励评测 | 基础方向确认12/14已有概念，系统评估方向确认21缺开放回答操作流程 | 补实验协议，避免重复概念或误报全书遗漏 |
| 系统内容只停留旧算法 | 系统方向确认已有PipelineRL、精度/cache、队列和分母；主审复核19章 | 只补完整数据流实例，AReaL降为优先选读 |
| 旧版本意味着方法论述已过时 | 复审对照DAPO、GSPO、SAPO和PipelineRL新旧版；确认SAPO新版本已修复旧式漏项，教材公式本来正确 | 具体记录版本影响，区分书目维护、原文修复与教材结论变化 |
| RL能力结论已经被新研究推翻 | 17现有论述已保留条件；新旧结果的初始化、训练量和测量不同 | 更新证据表，不把争议改写为相反的绝对命题 |
| 中文没有来源与复现说明 | EN有附录C/D，CN在research目录已有相关内容 | 补读者入口与实质同步，不要求无必要的目录复制 |

这些调整体现的是正文证据对缺口判断的约束。独立检索提供候选问题，最终是否进入“必须补充”由教学目标、实际覆盖与原始证据共同决定。

### 7.2 证据与结论的边界

1. 本报告对内容覆盖的判断固定到开头的仓库提交。后续正文更新应重新对照对应小节，不能把本报告当成永久缺口清单。
2. 检索以公开的一手资料为界；“未纳入”不表示工作不重要，也不表示没有其他相当代表作。这里优先选择能补清晰教学功能的来源。
3. 数学推导和适用条件依据正文及原始方法核对；论文中的大模型实验没有独立复现。报告不据此给优化器、框架或模型排统一名次。
4. 正式发表、最新版本与结论成熟度分开记录。尤其对极新的预印本，具体实验现象与普遍结论之间保留距离；对成熟经典，也不因年代早而降低必要性。
5. 本轮优先解决主干覆盖、文献与内容匹配和双语差异。没有逐句执行语言润色、全部代码复跑或全量排版审计，也未把这些工作作为内容充分性的替代指标。

[CN11]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/11-language-model-as-policy.md
[CN12]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/12-reward-and-kl.md
[CN13]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/13-ppo-rlhf.md
[CN14]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/14-direct-preference-optimization.md
[CN15]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/15-reinforce-rloo-grpo.md
[CN16]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/16-stable-reasoning-optimization.md
[CN17]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/17-verifiable-rewards-and-exploration.md
[CN18]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/18-multiturn-agent-rl.md
[CN19]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/19-offpolicy-and-systems.md
[CN20]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/20-pretraining-distillation.md
[CN21]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/cn/chapters/21-experiments-and-evaluation.md
[EN11]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/11-language-model-as-policy.md
[EN12]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/12-reward-and-kl.md
[EN13]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/13-ppo-rlhf.md
[EN14]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/14-direct-preference-optimization.md
[EN15]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/15-reinforce-rloo-grpo.md
[EN16]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/16-stable-reasoning-optimization.md
[EN17]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/17-verifiable-rewards-and-exploration.md
[EN18]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/18-multiturn-agent-rl.md
[EN19]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/19-offpolicy-and-systems.md
[EN20]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/20-pretraining-distillation.md
[EN21]: https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/32fb42656104a6d4f125723cf67e7af7c9f4bb3c/LLM-RL-Supplement/en/chapters/21-experiments-and-evaluation.md
