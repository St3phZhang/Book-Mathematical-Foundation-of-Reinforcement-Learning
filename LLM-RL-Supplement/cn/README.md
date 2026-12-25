# 大模型训练中的强化学习：数学原理与算法

《Mathematical Foundations of Reinforcement Learning》的独立中文补充教材，第 11—23 章。

**适合谁。** 学过原书前十章，或者已经熟悉 MDP、Bellman 方程、时序差分学习、策略梯度、基线、actor-critic 和重要性采样的读者。没有训练过大模型也没关系。

**学什么。** 语言模型逐个生成 token，每一步都在按概率做选择，所以可以看成一个策略。那么奖励从哪里来？优势怎样估计？数据来自旧策略时怎样更新？多轮调用工具时，功劳又该算给哪一步？本教材围绕这些问题，推导训练大模型时最常用的几种更新方法，包括 PPO、DPO、RLOO、GRPO 及其后续变体，再讲可验证奖励、工具智能体、异步训练、蒸馏和评估。每章从一个问题讲起，先写清要优化什么、梯度怎样估计，再给出手算例子、小结、问答和带解答的习题，多数章还附有算法。

**讲到哪里为止。** 本教材以文本语言模型为对象，讲主流训练流程的核心机制。带安全约束的 RL 放在第 12.9 节。偏好出现循环时怎样求均衡，见选读的附录 F.3；多数投票奖励和让模型自己出题，见选读的附录 G。题目带图像的情形，只在第 17.7 节末尾的一段选读里提到。扩散语言模型、机器人控制和多模态训练的细节没有展开。

**从哪里开始。** 直接读[第 11 章](chapters/11-language-model-as-policy.md)即可。想先复习，可以重读原书第 9—10 章。如果只关心某个方向，可以按下面的[阅读路线](#三条阅读路线)选读。

[连续阅读版](BOOK.md) · [English edition](../en/README.md)

本教材为独立编写，经 AI 协助完成，不是原作者撰写或审定的章节。

## 目录

| 章 | 标题 | 这一章回答的问题 |
|---|---|---|
| 11 | [从语言建模到序列决策](chapters/11-language-model-as-policy.md) | token 概率怎样构成一个策略？最大似然与策略梯度有什么区别？ |
| 12 | [从偏好到奖励与 KL 正则化](chapters/12-reward-and-kl.md) | 怎样从两两比较中学出奖励？加上对参考分布的 KL 正则后，最优策略是什么？有用、诚实与安全不能兼顾时，奖励模型会出错时，不同的人想法不一样时，奖励又该怎样写？ |
| 13 | [从优势估计到 PPO 与 RLHF](chapters/13-ppo-rlhf.md) | 怎样为每个 token 估计优势，怎样重复使用同一批轨迹，又不让策略走得太远？回答很长时，价值模型还靠得住吗？ |
| 14 | [训练流程中的直接偏好优化](chapters/14-direct-preference-optimization.md) | 能否跳过奖励模型，直接用偏好数据更新策略？这样做依赖哪些假设？ |
| 15 | [从 REINFORCE 到 RLOO 与 GRPO](chapters/15-reinforce-rloo-grpo.md) | 独立基线、组内中心化、标准化和裁剪，各自会怎样改变梯度估计？同时有好几个奖励时怎样归一化？奖励取决于同组的其他回答时，更新提高的是什么？ |
| 16 | [长回答的目标与稳定性](chapters/16-stable-reasoning-optimization.md) | 回答长短不一时，加权、筛选、裁剪和概率比的定义怎样影响更新？怎样让同一个模型按要求多想或少想？ |
| 17 | [可验证奖励、过程监督与搜索](chapters/17-verifiable-rewards-and-search.md) | 验证器、过程标签、奖励塑形和搜索各能提供什么信息？只知道整条回答的对错时，怎样得到每个 token 的奖励？没有标准答案时，怎样把 rubric（评分细则）变成奖励？ |
| 18 | [探索、熵与 reward hacking](chapters/18-exploration-entropy-and-reward-hacking.md) | 采不到成功的回答怎么办？策略的熵为什么会一路下降？训练中怎样发现并限制 reward hacking（常译作奖励黑客或奖励作弊）？ |
| 19 | [多轮工具智能体的强化学习](chapters/19-multiturn-agent-rl.md) | 历史、工具返回的观测、成本和跨轮的信用分配，怎样写进策略梯度？对手就是自己时，训练会朝哪个方向走？上下文装不下时，怎样训练模型写摘要和记忆？工具结果里夹带恶意指令又怎么办？ |
| 20 | [行为策略、异步采样与训练系统](chapters/20-offpolicy-and-systems.md) | 数据来自哪个策略？重要性采样和 V-trace 能修正哪些差异？能不能把专家的轨迹，或者自己以前的成功轨迹混进来？MoE 的路由变了怎么办？采样与训练怎样分配机器，数据会因此变旧多少？ |
| 21 | [预训练、自训练、强化学习与蒸馏](chapters/21-pretraining-distillation.md) | 在真实的训练流程里，筛选、强化学习和教师蒸馏怎样前后衔接？没有更强的教师时，模型能教自己吗？多个领域按什么次序训练？RL 是让模型学会了新解法，还是把旧解法用得更熟？上线以后，怎样从用户的反馈中继续学习？ |
| 22 | [用有限算例核对公式](chapters/22-finite-experiments.md) | 公式和梯度估计能不能用小例子独立验证？两种方法终点相同，路径也相同吗？ |
| 23 | [评估真实的语言模型](chapters/23-evaluation.md) | 成功率、偏好胜率和奖励模型分别该怎样评估？怎样知道分数上涨是因为训练中的奖励？预算给定时，怎样公平地比较两种方法，又怎样预测更大预算下的结果？一直训练下去，能走到最优吗？ |

### 附录

- [A. 统一符号与术语](appendices/notation-and-glossary.md)：符号对照、奖励下标、掩码、贯穿算例在各章的变化，以及中英术语对照。
- [B. 训练方法一览与代码阅读指南](appendices/algorithm-map.md)：各算法的目标、估计方法与假设，以及读代码的顺序。
- [C. 来源指南](appendices/source-guide.md)：哪些是论文的结论，哪些是教材自己的推导；各章依据哪些文献。
- [D. 验证与复现](appendices/validation-and-reproducibility.md)：怎样运行实验、检查正文和重新生成连续版。
- [E. 从普通文本构造强化学习目标（选读）](appendices/rl-pretraining-research.md)：RPT、Quiet-STaR 与 RLP 的目标和推导。
- [F. DPO 之外的偏好目标（选读）](appendices/dpo-variants.md)：IPO、KTO、ORPO 和 SimPO 与 DPO 有什么不同，以及偏好出现循环时怎样求均衡。
- [G. 没有标准答案时的学习信号（选读）](appendices/label-free-rewards.md)：多数投票奖励和自己出题，以及它们什么时候会把策略推错。

## 三条阅读路线

1. **完整学习：** 先学完原书第 1—10 章，再依次读第 11—23 章。
2. **偏好学习与 RLHF：** 复习原书第 9—10 章，然后读第 11—14、20、23 章。想进一步比较各种偏好损失，再读附录 F。
3. **推理与工具智能体：** 读第 11—13、15—23 章，遇到直接用偏好数据训练的损失时，回头看第 14 章。

每章开头都写明了初读先看哪几节。正文中标有“选读”的段落和附录 E、F、G 可以先跳过，基本不影响后面的章节。只有第 22.5.2 节会用到第 20 章选读的 V-trace，读到时再回头看即可。

## 贯穿算例：从一道应用题到工具调用

全书从同一道题讲起：“小明有 3 支笔，又买了 4 支，一共有几支？先列式，再写答案。”为了手算方便，把 `3+4` 和 `=7` 各算一个 token，`EOS` 表示回答结束。验证器看最后的答案，等于 7 才算对。

![三条回答的 token 与验证结果](../examples/figures/answer-tokens-cn.svg)

一开始，模型只在三条完整的回答中选一条：`3+4 =7 EOS`、`4+3 =7 EOS`，以及只列了算式就停下的 `3+4 EOS`，所有期望都能手算。后面再一步步展开：先把回答拆成逐个 token 的决策，再加入用户对写法的偏好和不同的长度，最后换成写代码的任务，模型不知道环境里装的是哪个版本的库，可以调用工具去查。这样，概率分解、偏好损失、组内基线、工具成本和 off-policy（异策略）修正，都能在这些小任务里用具体数字比较。

三条回答按对错给的奖励是 $`(1,1,0)`$。有些章节改用偏好分数 $`(2,1,0)`$，好区分两条都答对的回答，这时优化的目标也变了。每次改动都会在当章说明，并汇总在[附录 A.5](appendices/notation-and-glossary.md)。

## 运行实验

在仓库根目录执行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_policy.py --check --plot --output /tmp/llm-rl-results
```

程序只依赖 NumPy，画图时再加上 Matplotlib，不需要 GPU，也不用下载模型。它用精确枚举和有限差分核对正文公式，并在三条候选回答上比较 KL 正则策略优化与 DPO。

仓库里存有一份运行结果：[数值报告](../examples/results/report.json)、[训练数据](../examples/results/training.csv)和[收敛图](../examples/results/convergence.svg)。怎样看这些结果，见[第 22 章](chapters/22-finite-experiments.md)；一共检查了哪些内容，见[附录 D](appendices/validation-and-reproducibility.md)。

## 生成连续阅读版

[BOOK.md](BOOK.md) 由分章文件和附录合并而成。修改正文后，在仓库根目录重新生成：

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language cn \
  --output /tmp/llm-rl-supplement-cn.md \
  --revision main
```

`--revision` 决定代码和图片链接指向哪个版本，可以把 `main` 换成某个提交的 SHA。

## 范围与引用

本教材讲的是训练目标、梯度估计和训练流程背后的数学。模型架构、分词器和分布式系统，只有影响到这些问题时才提。

各章末尾列出所依据的论文和官方报告，并尽量注明版本。论文的实验结论，只对它所用的模型、任务和预算成立。贯穿算例，以及注明“为讲解而自拟”的推导，都是本教材自己做的。详见[附录 C](appendices/source-guide.md)。
