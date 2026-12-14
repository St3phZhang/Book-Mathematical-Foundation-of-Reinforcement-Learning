# 附录 D：验证与复现说明

本教材的实验是小规模数学实验。有限回答空间使期望能够精确计算，也使梯度能够通过独立的有限差分核验。这种设置让假设可见，计算可复现。

## D.1 运行实验

在仓库根目录执行：

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

脚本使用 NumPy；只有 `--plot` 需要 Matplotlib。程序不下载模型，也不访问推理服务。输出为 `report.json`、`training.csv`，启用绘图时还会生成 `convergence.svg`。

英文版编写时于 2026-12-13 重新运行了共享程序，**33 项数值检查全部通过**，最大绝对差异约为 $`1.08\times10^{-10}`$。[已记录的数值报告](../../examples/results/report.json)列出各项结果，[第 21 章](../chapters/21-experiments-and-evaluation.md)解释其含义。

按实际采用情况修订时，于 2026-12-14 再次运行相同的 33 项检查，并独立计算了修订章节中的 13 项新增算例，均通过。[修订验证记录](../../review/adoption-verification-2026-12-14.json)包含这些检查，其中包括局部 OPD 梯度与有限差分的比较；[独立复审记录](../../review/adoption-review-2026-12-14.md)区分了数值验证、来源核查和编辑审阅。

| 数学问题 | 独立数值比较 |
|---|---|
| 三个候选回答的概率和结束规则是否符合算例定义？ | 用固定 token 概率因子重建三个回答概率；分别检查未完成路线和 STOP 后仍有文本的情况。 |
| KL 正则目标与 DPO 的梯度是否正确？ | 比较解析表达式与中心有限差分。 |
| 闭式策略权重是否解出了正则化目标？ | 在解析最优解处检查驻点条件。 |
| 组基线包含当前样本时会发生什么？ | 对多个组大小枚举全部候选组合。 |
| 终止和采集截断如何影响 GAE？ | 分别使用不同的后继价值条件。 |
| PPO 裁剪是否依赖优势符号？ | 分别计算正优势和负优势情形。 |
| 共同奖励偏移是否会在组中心化后保留？ | 比较偏移前后的中心化系数。 |
| 查询工具的解析梯度是否与期望效用一致？ | 比较查询期望效用的有限差分与解析梯度。 |
| 给出的基线方差是否符合直接计算？ | 对四个指定基线枚举二阶矩，其中包含解析求得的最优基线。 |
| 随机长度分母能否改变平均更新方向？ | 先对每个可能的 batch 归一化，再取期望。 |
| 局部比率是否修正前缀分布？ | 比较局部换测度与完整轨迹换测度。 |
| 两种基于接受率的目标是否以相同方式加权任务？ | 比较平均对数接受率与成功率的算术平均。 |
| 有限样本 pass@k 估计器是否无偏？ | 枚举成功次数的二项分布。 |

这些检查支持有限算例中使用的表达式，不能代替数学论证所需的假设。

## D.2 一个完整优化算例

程序还分别运行 3,000 步精确 KL 正则策略优化和 3,000 步总体 DPO。参考分布为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，KL 系数为 1。两种过程都接近解析最优解

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

偏好概率是完整比较图上精确的 Bradley–Terry 总体概率，策略可以表示三个候选上各概率均严格为正的任意分布。这些假设是结果一致的关键条件。该结果不表示两者具有相同优化轨迹、有限数据行为或大模型性能。

参见[训练记录](../../examples/results/training.csv)和[收敛图](../../examples/results/convergence.svg)。中英文使用相同的代码与数值输出。

## D.3 检查 Markdown 版本

在仓库根目录执行既有结构检查：

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
```

该程序检查第 11—21 章是否齐全、习题和算法编号是否保留（允许已明确记录的课程变更）、编号引用是否闭合，以及本地链接是否有效。2026-12-14 的英文采用情况修订将第 14 章较长的变体列表替换后，停用了四个公式编号和一个算法编号，并将第 20 章的十个研究公式移到附录 E。检查器记录了这些历史变更，不要求英文继续镜像较早的中文版。它还检查选读块是否闭合、公式编号是否重复，以及英文正文是否意外出现中文。

当前英文基线有 **56 道习题**：第 11 章四道，第 14 章七道，其余各章五道；较早中文源稿为 55 道。本次中文同步采用相同的 56 道习题和解题要点。编号检查只能确认条目存在，题目及解答本身需要独立审阅。

早期公式语法检查使用 KaTeX 0.16.22，双语教学修订使用 KaTeX 0.19.1；每次运行均记录版本。解析可以发现错误命令或分隔符，不能证明定理正确。同样，文件链接检查无法保证在线来源始终可用，也不能保证每种 Markdown 阅读器以相同方式显示 Mermaid 图和选读块。

第二轮教学修订在 GitHub 实页检查中发现，一些公式虽然通过 KaTeX，却未在发布页面正常显示：GitHub 拒绝了 `operatorname` 宏，部分行内表达式也受到 Markdown 解析干扰。修订改用等价的受支持记号，并用 GitHub 文档规定的分隔符保护受影响的行内公式。检查器能够识别这些分隔符，也会标记已观察到的不兼容宏。后续实页检查还发现，美元符号围起的展示公式存在编号位置错误和 TeX 转义丢失。维护中的正文因此采用 [GitHub 数学围栏](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)，并显式显示公式编号。含数学的选读讨论直接展开，因为 GitHub 实页渲染器会将 HTML 折叠元素中的数学围栏显示为源代码。公式编号清单仍受检查，格式转换前后的展示公式也经过逐项比较。[教学审阅报告](../../review/pedagogy-review-2026-12-14.md)区分了数学编译与真实页面检查；任何单项检查都不能证明对所有渲染器的兼容性。

安装 KaTeX 后，可以重复语法检查：

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

中文规范源文件和表格列数可用以下命令检查：

```bash
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
```

最后一个脚本独立计算新增的前缀 KL、自举偏差、重要性加权 KL 求导、有限候选筛选、接受数据梯度、EM 界和首次更新算例，其有限差分与枚举补充了已有的 33 项检查。[教学审阅记录](../../review/pedagogy-review-2026-12-14.md)记录各轮的实际结果与边界。较早中文的式 (14.19) 曾对应英文式 (14.13)，旧完整性检查器记录了这一映射；本次同步后，中文正文直接采用英文编号，不再使用这组旧编号差异。

后续独立复审增加了一个仅依赖标准库的脚本，核验另外八组有限算例：

```bash
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
```

它枚举或计算性能差异恒等式、DPO 系数算例、IPO 交叉项恒等式、双样本标准化梯度、截断下的奖励塑形、数据依赖基线反例、V-trace 截断上限和重分词蒸馏。[各轮复审记录](../../review/independent-recheck-2026-12-14/README.md)将这些数值检查与全章审查、匿名比较分别记录。

本次中文同步另用下面的程序，对照英文检查章节及附录清单、展示公式、编号、习题、文献来源、表格形状和中文导航：

```bash
python3 LLM-RL-Supplement/scripts/check_chinese_sync.py
```

[同步报告](../../review/chinese-sync-2026-12-14/README.md)记录本次实际检查及独立翻译复核；[英文历史审阅](../../en/review/README.md)保留此前发布版本的记录。所有数量均对应各自指定版本，不能自动套用于未来修改。

## D.4 重建连续阅读版

分章文件与附录是维护源。重建完整中文 Markdown：

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language cn \
  --output /tmp/llm-rl-supplement-cn.md \
  --revision main
```

英文版使用 `--language en`。为兼容既有命令，默认语言仍为 `cn`。如果缺少第 11—21 章中的任意一章，脚本会拒绝构建。重写链接时，数学表达式与代码块均受保护。

## D.5 尚未复现的内容

本教材没有运行全规模语言模型预训练、RLHF、推理 RL 或工具智能体训练。所引论文的性能主张依据一手报告核对，没有在相同硬件和数据上复现。第 21 章的选做实验项目属于建议练习，不是已经完成的结果。

独立审阅覆盖数学、教学、英语、内容范围和来源支持。本次同步另行核对中文表达与内容一致性。这些工作均为 AI 辅助编辑审阅，不等于外部同行评审，也不代表原书作者认可。

[中文目录](../README.md) · [来源指南](source-guide.md)
