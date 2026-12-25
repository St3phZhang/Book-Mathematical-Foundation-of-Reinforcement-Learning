# 附录 D：验证与复现

正文里的推导，读者能不能自己核对一遍？可以。贯穿算例只有三条候选回答，期望可以逐项枚举，梯度也可以用有限差分另算一遍再比较。下面先说怎样运行这些计算，再说改了正文以后怎样检查、怎样重新生成。所有命令都在仓库根目录执行。

## D.1 运行实验

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

程序只依赖 NumPy，加 `--plot` 时还需要 Matplotlib。它不下载模型，也不联网。输出目录里会有 `report.json`、`training.csv` 和收敛图 `convergence.svg`。

`--check` 运行 33 项数值检查。[仓库中保存的结果](../../examples/results/report.json)全部通过，最大绝对误差约为 $`1.08\times10^{-10}`$，来自有限差分。各项检查如下。

| 要核对的问题 | 做法 | 相关章 | 项数 |
|---|---|---|---:|
| 三条回答的概率、奖励和结束规则是否与算例一致？ | 由 token 概率相乘得到回答概率；另外检查路线没走完，以及 `STOP` 之后还有文本的情形 | 11 | 4 |
| KL 正则目标与 DPO 的梯度是否正确？ | 将解析梯度与中心差分比较 | 12、14 | 2 |
| 在闭式最优策略处，两个目标的梯度是否都为零？ | 在该策略处计算两种梯度 | 12、14 | 2 |
| 组内基线含有当前样本时会怎样？ | 组大小取 2、3、4，枚举全部样本组合，与 RLOO 比较 | 15 | 6 |
| 真正终止与采集截断对 GAE 有何影响？ | 分别取后继价值为零和不为零 | 13 | 2 |
| PPO 裁剪在优势为正、为负时有何不同？ | 分别计算两种情形 | 13 | 2 |
| 给整组奖励加上同一个常数，中心化后还有影响吗？ | 取两个不同的常数，比较中心化后的系数 | 15 | 2 |
| 工具算例的期望回报与解析梯度是否正确？ | 直接计算两轮交互的期望回报，再与有限差分比较 | 19 | 2 |
| 不同基线下的梯度方差是否正确？ | 对四个基线枚举二阶矩，其中一个是解析求出的最优基线 | 15 | 4 |
| 分母随回答长度变化时，平均更新方向会变吗？ | 先对每个可能的批次归一化，再取期望 | 16 | 2 |
| 只修正当前动作的概率比，能否修正前缀分布？ | 比较局部修正与整条轨迹修正 | 20 | 2 |
| 平均对数接受率上升时，平均成功率会不会下降？ | 用两个任务的接受率直接计算 | 21 | 2 |
| pass@k 的估计是否无偏？ | 按二项分布枚举成功次数 | 23 | 1 |

## D.2 一个完整的优化算例

程序还从同一个参考策略出发，分别做 3,000 步精确的 KL 正则策略优化和 3,000 步总体 DPO。参考分布为 $`(0.5,0.25,0.25)`$，奖励为 $`(2,1,0)`$，KL 系数为 1。两者都收敛到由公式算出的最优解

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

为什么两种方法会得到同一个答案？因为这里的条件很理想：偏好概率恰好等于 Bradley–Terry 模型的总体概率，每两条回答都有比较，只要三个概率都为正，任何分布策略都能表示。偏好数据一少，或者策略的表达能力不够，两者通常就得不到同样的结果。即使在这个算例里，它们也只是终点相同，走的路并不一样，可以对照[训练记录](../../examples/results/training.csv)和[收敛图](../../examples/results/convergence.svg)。推导与讨论见[第 22 章](../chapters/22-finite-experiments.md)。

## D.3 检查正文

改了正文以后，可以用下面几组命令检查。结果都会打印到终端；发现问题时，退出状态不为零。

**结构与链接。** 第一个脚本检查英文版的章节、编号、引用和本地链接；第二个对照中英两版的小节、展示公式、编号、习题、文献与表格；第三个检查表格每一行的列数。

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
python3 LLM-RL-Supplement/scripts/check_chinese_sync.py
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
```

**公式语法。** 需要 Node.js 和 KaTeX。脚本逐个编译公式，并标出 GitHub 不支持的写法。

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
node LLM-RL-Supplement/scripts/check_math.cjs --language en \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

编译通过只说明公式显示得出来，内容对不对，还得靠推导和算例来核对。

**各章算例。** 除 D.1 的 33 项检查外，还有三个只用标准库的脚本，用来核对各章的小算例。

```bash
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
python3 LLM-RL-Supplement/scripts/check_chapter_examples.py
```

第一个计算前缀 KL、价值自举的偏差、重要性加权 KL 的导数、从有限条候选中筛选的结果、只用被接受的数据时的梯度、EM 下界，以及 RL 与 DPO 的第一步更新。第二个计算两个策略的性能之差（性能差异恒等式）、DPO 中 $`\beta`$ 的作用、IPO 的交叉项、双样本标准化梯度、截断时的奖励塑形、用同一批数据拟合基线的反例、V-trace 截断和重新分词后的蒸馏。第三个依次运行 [`scripts/chapter_examples/`](../../scripts/chapter_examples/) 里的脚本，核对第 12—23 章和附录 F、G 中定理、算例与习题的数字；每个脚本开头写明它覆盖哪些内容。

## D.4 重新生成插图与连续阅读版

正文插图都由一个脚本画出，共 25 组：13 组是各章开头的全书结构图，标出本章的位置；另外 12 组配合推导和算例。中英文两个版本会一起生成。运行脚本需要 Matplotlib 和 Noto Sans CJK SC 字体。

```bash
python3 LLM-RL-Supplement/examples/figures/make_figures.py
```

连续阅读版由分章文件和附录合并而成，链接会自动改成文档内的跳转。

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language cn \
  --output /tmp/llm-rl-supplement-cn.md \
  --revision main
```

英文版使用 `--language en`。`--revision` 指定代码和图片链接所指的版本。要改正文，请改分章文件，不要直接改合并后的文件。

## D.5 没有复现的内容

本教材只跑了上面这些小规模计算，没有训练真实的语言模型。正文引用的模型性能，都是原论文或官方报告给出的数字，我们没有在相同的硬件和数据上重做。第 23 章的课程项目是留给读者的练习，也没有现成的结果。

编写与核对过程的记录，保存在[仓库的一个固定版本](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/1fe13736df0d3858ccce77b954c44172607cdf63/LLM-RL-Supplement)中。

[中文目录](../README.md) · [来源指南](source-guide.md)
